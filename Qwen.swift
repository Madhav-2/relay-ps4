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

// Single-device control path. All 32 layers use the exact same file as the PS4 transport.
func localQwen(_ file:String,_ messages:[[String:String]],_ count:Int,update:ChatUpdate?=nil)throws->(String,String){
    guard gate.try() else {throw Failure("Worker busy")}
    defer {gate.unlock()}
    guard let bpe=GarlicBPE.shared else {throw Failure("Missing tokenizer")}
    let input=try bpe.template(messages)
    guard (1...8192).contains(count),input.count+count<=8193 else {throw Failure("Clear history to free context")}
    configureBackend()
    guard reference_open(file,UInt32(input.count+count-1))==0 else {throw Failure("Choose the complete Garlic 4B Q4i file.")}
    defer {prefix_close()}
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
        let next=Int(reference_step(token,&scores))
        guard next>=0 && next<248320 else {throw Failure("Invalid local logits")}
        if ids.isEmpty {first=ProcessInfo.processInfo.systemUptime}
        if next==248046 || next==248044 {break}
        ids.append(next)
        update?("Mac · \(ids.count) generated",bpe.decode(ids))
    }
    let rate=Double(max(0,ids.count-1))/max(1e-6,ProcessInfo.processInfo.systemUptime-first)
    return (bpe.decode(ids),backendName()+String(format:" · %.0f ms TTFT · %.2f tok/s",1000*(first-start),rate))
}

func chatCLI(_ args:[String])throws {
    guard args.count>=5,let count=Int(args[4]),count>0,count<=8192 else {throw Failure("--chat mac|PS4_IP FILE COUNT [message]")}
    let path=args[3],ip=args[2]
    let one=args.count>5
    var messages=[[String:String]]()
    repeat {
        let prompt:String
        if one {prompt=args.dropFirst(5).joined(separator:" ")}
        else {
            print("\nYou › ",terminator:"");fflush(stdout)
            guard let line=readLine(),line != "/quit" else {break}
            if line=="/clear" {messages=[];continue}
            if line.isEmpty {continue}
            prompt=line
        }
        messages.append(["role":"user","content":prompt])
        let show:ChatUpdate={label,reply in
            if reply==nil && (label.contains("%") || label.contains("weights") || label.contains("connected")){
                print(label);fflush(stdout)
            }
        }
        let cut=Int(ProcessInfo.processInfo.environment["RELAY_CUT"] ?? "3") ?? 3
        guard (1...31).contains(cut) else {throw Failure("Expected 1–31 Mac layers")}
        let r=try ip=="mac" ? localQwen(path,messages,count,update:show) : gpuChat(ip,path,cut,messages,count,update:show)
        print("Qwen › "+r.0+"\n"+r.1)
        messages.append(["role":"assistant","content":r.0])
        fflush(stdout)
    } while !one
}
