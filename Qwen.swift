import Foundation

let macQwen = "Qwen3.5-4B · Mac only"
func configureBackend(){
    let env=ProcessInfo.processInfo.environment["RELAY_METAL"]
    let enabled=env.map{$0=="1"} ?? UserDefaults.standard.bool(forKey:"metal")
    relay_enable_metal(enabled ? 1:0)
}
func backendName()->String {String(cString:relay_backend())}
let q4Filename = "qwen3.5-4b-q4i.bin"
typealias ChatUpdate = @Sendable (_ status:String,_ response:String?) -> Void
func installedQwen(hui:Bool=false) -> String? {
    let base=Bundle.main.bundleURL.deletingLastPathComponent()
    let cwd=URL(fileURLWithPath:FileManager.default.currentDirectoryPath)
    let home=FileManager.default.homeDirectoryForCurrentUser
    let locations=[standardModelFolder,cwd.appendingPathComponent("models"),base.deletingLastPathComponent().appendingPathComponent("models"),base.appendingPathComponent("models"),home.appendingPathComponent("Downloads")]
    for dir in locations {
        let path=(hui ? dir.appendingPathComponent("huihui"):dir).appendingPathComponent(q4Filename).path
        if let attrs=try? FileManager.default.attributesOfItem(atPath:path), attrs[.size] as? Int == q4Size {return path}
    }
    return nil
}

let contextSize = 8192
func replyBudget(_ prompt:Int,_ requested:Int)throws->Int {
    guard (1...contextSize).contains(prompt) else {throw Failure("Context full. Clear history or shorten the message.")}
    guard requested>0 else {throw Failure("Expected a positive reply limit")}
    // Processing the last prompt token already predicts the first reply token.
    return min(requested,contextSize-prompt+1)
}

// Single-device control path. All 32 layers use the exact same file as the PS4 transport.
func localQwen(_ file:String,_ messages:[[String:String]],_ requested:Int,update:ChatUpdate?=nil)throws->(String,String){
    guard gate.try() else {throw Failure("Worker busy")}
    defer {gate.unlock()}
    guard let bpe=GarlicBPE.shared else {throw Failure("Missing tokenizer")}
    let input=try bpe.template(messages)
    let count=try replyBudget(input.count,requested)
    configureBackend()
    guard reference_open(file,UInt32(input.count+count-1))==0 else {throw Failure("Choose the complete Garlic 4B Q4i file.")}
    defer {prefix_close()}
    var sampler=try Sampling(),looped=false
    var scores=[Float](repeating:0,count:248320),ids=[Int]()
    let start=ProcessInfo.processInfo.systemUptime
    var first=start
    for pos in 0..<(input.count+count-1) {
        if Task.isCancelled {throw Failure("Stopped")}
        let token=UInt32(pos<input.count ? input[pos] : ids.last!)
        if pos<input.count-1 {
            update?("Mac · Reading prompt \(pos+1) / \(input.count)",nil)
            guard reference_step(token,nil)==0 else {throw Failure("Invalid activation")}
            continue
        }
        var next=Int(reference_step(token,&scores))
        guard next>=0 && next<248320 else {throw Failure("Invalid local logits")}
        if sampler.temp>0 {next=try sampler.pick(Sampling.candidates(scores),ids)}
        if ids.isEmpty {first=ProcessInfo.processInfo.systemUptime}
        if next==248046 || next==248044 {break}
        ids.append(next)
        if Sampling.loop(ids){looped=true;break}
        update?("Mac · \(ids.count) generated",bpe.decode(ids))
    }
    let rate=Double(max(0,ids.count-1))/max(1e-6,ProcessInfo.processInfo.systemUptime-first)
    let samplingLabel=looped ? " · loop stopped":(sampler.temp>0 ? " · sampling":" · greedy")
    return (bpe.decode(ids),backendName()+samplingLabel+" · "+String(ids.count)+"/"+String(count)+" tokens"+(ids.count==count ? " · limit reached":"")+String(format:" · %.0f ms TTFT · %.2f tok/s",1000*(first-start),rate))
}

func chatCLI(_ args:[String])throws {
    guard args.count>=5,let count=Int(args[4]),count>0,count<=8192 else {throw Failure("--chat mac|PS4_IP FILE COUNT [message]")}
    let path=args[3],ip=args[2]
    let one=args.count>5
    let bracketed = !one && isatty(STDIN_FILENO)==1 && isatty(STDOUT_FILENO)==1
    defer {if bracketed {print("\u{1b}[?2004l",terminator:"");fflush(stdout)}}
    var messages=[[String:String]]()
    repeat {
        let prompt:String
        if one {prompt=args.dropFirst(5).joined(separator:" ")}
        else {
            if bracketed {print("\u{1b}[?2004h",terminator:"")}
            print("\nYou › ",terminator:"");fflush(stdout)
            guard let line=readLine(),line != "/quit" else {break}
            if line=="/clear" {messages=[];continue}
            let start="\u{1b}[200~",end="\u{1b}[201~"
            if line=="/paste" {
                print("Paste your message, then type /send on its own line. /cancel discards it.")
                fflush(stdout)
                var lines=[String](),send=false
                while let part=readLine(){
                    let clean=part.replacingOccurrences(of:start,with:"").replacingOccurrences(of:end,with:"")
                    if part=="/send" {send=true;break}
                    if part=="/cancel" {break}
                    lines.append(clean)
                }
                if !send {continue}
                prompt=lines.joined(separator:"\n")
            } else {
                var text=line
                while text.components(separatedBy:start).count > text.components(separatedBy:end).count {
                    guard let more=readLine() else {return}
                    text+="\n"+more
                }
                prompt=text.replacingOccurrences(of:start,with:"").replacingOccurrences(of:end,with:"")
            }
            if prompt.trimmingCharacters(in:.whitespacesAndNewlines).isEmpty {continue}
            if bracketed {print("\u{1b}[?2004l",terminator:"");fflush(stdout)}
        }
        let turn=messages+[["role":"user","content":prompt]]
        if !one {
            do {
                guard let bpe=GarlicBPE.shared else {throw Failure("Missing tokenizer")}
                let budget=try replyBudget(bpe.template(turn).count,count)
                print("Up to \(budget) reply tokens")
            } catch {print(error.localizedDescription+" Use /clear to reset.");continue}
        }
        messages=turn
        let stream=TerminalReply()
        let show:ChatUpdate={label,reply in
            if !one,let reply=reply {stream.show(reply)}
            if reply==nil && (label.contains("%") || label.contains("weights") || label.contains("connected") || label.contains("Decoding")){
                print(label);fflush(stdout)
            }
        }
        let cut=Int(ProcessInfo.processInfo.environment["RELAY_CUT"] ?? "3") ?? 3
        guard (1...31).contains(cut) else {throw Failure("Expected 1–31 Mac layers")}
        let r=try ip=="mac" ? localQwen(path,messages,count,update:show) : gpuChat(ip,path,cut,messages,count,update:show)
        if one {print("Qwen › "+r.0+"\n"+r.1)} else {stream.show(r.0,final:true);print("\n"+r.1)}
        messages.append(["role":"assistant","content":r.0])
        fflush(stdout)
    } while !one
}

// Called synchronously by the single generation loop. Delay incomplete UTF-8 tails.
private final class TerminalReply: @unchecked Sendable {
    private var printed=0
    private var started=false
    func show(_ text:String,final:Bool=false){
        if !final && text.hasSuffix("�"){return}
        if !started {print("Qwen › ",terminator:"");started=true}
        let bytes=text.utf8
        if bytes.count>printed {
            print(String(decoding:bytes.dropFirst(printed),as:UTF8.self),terminator:"")
            printed=bytes.count
        }
        fflush(stdout)
    }
}
