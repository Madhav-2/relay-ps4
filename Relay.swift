import SwiftUI
@main struct Relay:App {
    init(){
        signal(SIGPIPE,SIG_IGN)
        if CommandLine.arguments.dropFirst().first=="--chat" {
            do {try chatCLI(CommandLine.arguments);exit(0)}
            catch {print(error.localizedDescription);exit(1)}
        }
        if CommandLine.arguments.count==3 && CommandLine.arguments[1]=="--probe" {
            do {try probeGPU(CommandLine.arguments[2]);exit(0)}
            catch {print(error.localizedDescription);exit(1)}
        }
        if CommandLine.arguments.contains("--gpu"){
            let a=CommandLine.arguments
            guard a.count==6,let cut=Int(a[4]) else {print("--gpu IP weights.bin cut new-trace.f32");exit(1)}
            do {print(try gpuRun(a[2],a[3],cut,[1,5,2,9],5,a[5]));exit(0)}
            catch {print(error.localizedDescription);exit(1)}
        }
        if CommandLine.arguments.contains("--serve"){
            let fd=apiSocket()
            guard fd>=0 else {print("Loopback unavailable");exit(1)}
            serve(fd);exit(0)
        }
        if CommandLine.arguments.contains("--test"){
            do {
                try Sampling.test()
                let body = #"{"model":"relay-host","messages":[{"role":"user","content":"1 5 2 9"}]}"#
                let raw="POST /v1/chat/completions HTTP/1.1\r\nHost: 127.0.0.1:9433\r\nContent-Length: \(body.utf8.count)\r\n\r\n"+body
                let reply=try handle(-1,"",Data(raw.utf8))
                guard let choices=reply["choices"] as? [Object],let message=choices.first?["message"] as? [String:String],message["content"]=="14 13 5 4 3 1 5 4 3 1 5 15 3" else {exit(1)}
                guard try replyBudget(1,8192)==8192,try replyBudget(98,8192)==8095,
                      try replyBudget(8192,8192)==1,try replyBudget(98,16)==16,
                      (try? replyBudget(8193,8192))==nil else {exit(5)}
                print("Reply budget tests passed")
                let sample="Hello Relay · नमस्ते · こんにちは"
                guard let bpe=GarlicBPE.shared,bpe.decode(try bpe.encode(sample))==sample else {exit(3)}
                print("Garlic tokenizer passed",try bpe.template([["role":"user","content":"Hi"]]))
                guard balancedCut(extended:false,physical:17179869184)==3,
                      (4...31).contains(balancedCut(extended:true,physical:17179869184)) else {exit(4)}
                guard prefix_test()==0 else {exit(2)}
                print("Offline HTTP and q4i / recurrent unit tests passed")
                print(try runSplit(CommandLine.arguments.dropFirst(2).first ?? "",[1,5,2,9],13,verify:true));exit(0)}
            catch {print(error.localizedDescription);exit(1)}
        }
    }
    var body:some Scene {Window("Relay",id:"relay") {Dashboard()}.windowStyle(.hiddenTitleBar)}
}
struct Dashboard:View {
    @AppStorage("target") var host=""
    @State var address=""; @State var model="Fixture"; @State var download="qwen2.5:0.5b"; @State var input="1 5 2 9"; @State var stats="Ready"; @State var api="Starting"; @State var found=""
    @State var models=[String](); @State var history=[[String:String]]()
    @State var busy=false
    @State var partial=""
    @State var confirmDownload=false
    @State var active:Task<(String,String),Error>?
    @AppStorage("q4File") var q4File=""
    @AppStorage("cut") var cut=3
    @AppStorage("extended") var extended=false
    @AppStorage("metal") var metal=false
    @AppStorage("gpuAPI") var gpuAPI=false
    let mint=Color(red:0.35,green:0.92,blue:0.77)
    func refresh() async {
        if let list=try? await request("api/tags")["models"] as? [Object] {models=list.compactMap{$0["name"] as? String}}
    }
    @State var askHui=false
    func setupModel(hui:Bool=false){
        busy=true
        stats="Checking model and resuming saved ranges…"
        Task {
            defer {busy=false}
            do {
                let notify: @Sendable (String)->Void={label in DispatchQueue.main.async {if busy {stats=label}}}
                let f=try await Task.detached {try prepareCheckpoint(hui:hui,notify)}.value
                q4File=f
                history=[]
                stats=hui ? "Huihui ready · restart original PS4 app before switching weights":"Qwen3.5-4B ready"
            } catch {stats=error.localizedDescription}
        }
    }
    func generate(_ check:Bool){
        let text=check ? "1 5 2 9" : input,ip=host
        busy=true;input="";stats="Running…"
        history.append(["role":"user","content":text])
        Task {
            defer {busy=false;partial="";active=nil}
            do {
                let answer:String
                if model==gpuName || model==macQwen {
                    let file=q4File,partition=cut,messages=history
                    let local=model==macQwen
                    let callback:ChatUpdate={ label,chunk in
                        DispatchQueue.main.async {
                            guard busy else {return}
                            stats=label
                            if let chunk=chunk {partial=chunk}
                        }
                    }
                    let job=Task.detached {
                        if local {return try localQwen(file,messages,contextSize,update:callback)}
                        return try gpuChat(ip,file,partition,messages,contextSize,update:callback)
                    }
                    active=job
                    let r=try await job.value
                    answer=r.0;stats=r.1
                } else if model=="Fixture" {
                    let r=try await Task.detached {try runSplit(ip,try parse(text),13,verify:check)}.value
                    answer=r.0;stats=r.1
                } else {
                    let r=try await request("api/chat",["model":model,"messages":history,"stream":false])
                    answer=(r["message"] as? Object)?["content"] as? String ?? "Empty response"
                    stats=String(format:"Mac only   ·   %.1f tok/s", (r["eval_count"] as? Double ?? 0)*1e9/max(1,r["eval_duration"] as? Double ?? 1))
                }
                history.append(["role":"assistant","content":answer])
            } catch {stats=error.localizedDescription;input=text;history.removeLast()}
        }
    }
    var body:some View {
        HStack(spacing:0){
            ScrollView{VStack(alignment:.leading,spacing:13){
                Label("Relay",systemImage:"point.3.connected.trianglepath.dotted").font(.largeTitle.bold()).foregroundStyle(mint)
                Text("WORKER").font(.caption.bold())
                TextField("Private PS4 IPv4",text:$address)
                if !found.isEmpty {Button("Use discovered "+found){address=found}}
                HStack{
                    Button("PS4"){if !address.isEmpty {host=address;if !q4File.isEmpty {model=gpuName}}}.disabled(address.isEmpty)
                    Button("Mac only"){host="";if model==gpuName {model=macQwen}}
                }
                Text(host.isEmpty ? "Mac child process" : "Target  "+host).foregroundStyle(mint)
                Divider()
                Text("MODEL").font(.caption.bold())
                Picker("",selection:$model){
                    Text(gpuName).tag(gpuName)
                    Text(macQwen).tag(macQwen)
                    Text("Attention fixture").tag("Fixture")
                    ForEach(models,id:\.self){Text("Local · "+$0).tag($0)}
                }.labelsHidden().onChange(of:model){ history=[];input=model=="Fixture" ? "1 5 2 9":"";stats="Ready"}
                if model==gpuName || model==macQwen {
                    Menu("Checkpoint"){
                        Button("Standard Qwen3.5-4B"){if installedQwen() != nil {setupModel()} else {confirmDownload=true}}
                        Button("Huihui 4B · Abliterated"){if installedQwen(hui:true) != nil {setupModel(hui:true)} else {askHui=true}}
                    }.disabled(busy)
                            .alert("Download and convert Qwen3.5?",isPresented:$confirmDownload){
                                Button("Download"){setupModel()}
                                Button("Cancel",role:.cancel){}
                            } message:{Text("Downloads 8.41 GB from Hugging Face and keeps 2.37 GB. Requires Python 3 and Apple Command Line Tools.")}
                    .alert("Get Huihui 4B?",isPresented:$askHui){
                        Button("Download"){setupModel(hui:true)}
                        Button("Cancel",role:.cancel){}
                    } message:{Text("About 8.4 GB download and 2.37 GB disk. Keeps your standard model. Restart the original PS4 app when switching.")}
                    Toggle("Metal · experimental",isOn:$metal)
                    Button(q4File.isEmpty ? "Choose Garlic q4i file":"Change weights"){
                        let panel=NSOpenPanel()
                        panel.allowsMultipleSelection=false
                        if panel.runModal() == .OK,let url=panel.url {q4File=url.path}
                    }
                    if q4File.isEmpty {
                        Button("Get Qwen3.5-4B…"){confirmDownload=true}
                    } else {
                        Text(q4File.contains("/huihui/") ? "Huihui · Abliterated":URL(fileURLWithPath:q4File).lastPathComponent).lineLimit(1)
                    }
                    if model==gpuName {
                        Toggle("Cache edition on PS4",isOn:$extended).onChange(of:extended){if !extended {cut=min(cut,3)}}
                        Button("Balance memory"){cut=balancedCut(extended:extended);stats="Memory estimate · restart Relay GPU before changing the split."}
                        Stepper("Mac layers  "+String(cut),value:$cut,in:1...(extended ? 31:3))
                    }
                } else {
                Text("Ollama  /  Mac only").foregroundStyle(.secondary)
                TextField("Model tag",text:$download)
                Button("Download"){
                    busy=true;stats="Downloading via local Ollama…"
                    Task {
                        do {_=try await request("api/pull",["model":download,"stream":false]);await refresh();stats="Downloaded"}
                        catch {stats=error.localizedDescription}
                        busy=false
                    }
                }
                }
                Spacer()
                Toggle("GPU chat API",isOn:$gpuAPI).toggleStyle(.switch)
                Text(gpuAPI ? "Garlic chat API":"Fixture API").bold()
                Text(api).font(.caption.monospaced())
            }.padding(22).frame(width:258)}.frame(width:258).background(.white.opacity(0.045)).disabled(busy)
            VStack(alignment:.leading,spacing:18){
                HStack{
                    Text(model=="Fixture" ? "Layer test":model).font(.title.bold())
                    Spacer()
                    if active != nil {Button("Stop"){active?.cancel()}}
                    Button("Clear"){history=[]}.disabled(busy)
                    if model=="Fixture"{Button("Verify logits"){generate(true)}.disabled(busy)}
                }
                if model==macQwen {
                    HStack {
                        card("MAC · ALL 32 LAYERS","2.37 GB","Shared Q4i checkpoint")
                        card("BACKEND",metal ? "Metal + CPU":"CPU","Local generation")
                    }
                }
                if model=="Fixture"{
                    HStack{
                        card("MAC   /   L0","1.5 KiB","Embedding + attention")
                        Image(systemName:"arrow.right").foregroundStyle(mint)
                        card(host.isEmpty ? "CHILD   /   L1":"PS4   /   L1","1.5 KiB","Attention + output")
                    }
                    Text("3 KiB total weights   ·   2 KiB KV per side at 32 positions").foregroundStyle(.secondary)
                }
                if model==gpuName {
                    HStack {
                        card("MAC · "+String(cut)+" LAYERS",String(format:"%.0f MB",Double(357580800+shardBytes(cut))/1e6),metal ? "Metal + CPU":"CPU prefix")
                        card("PS4 GPU · "+String(32-cut)+" LAYERS",String(format:"%.0f MB",Double(q4Size-shardBytes(cut))/1e6),"Weights incl. shared head")
                    }
                    Text("Restart the PS4 app before changing the layer split. The first upload can take several minutes.").foregroundStyle(.secondary)
                }
                Divider()
                ScrollViewReader {proxy in
                    ScrollView{
                        if history.isEmpty {
                            Text(model==macQwen ? "Local reference · all 32 layers run on this Mac." : model==gpuName ? "Ask Qwen3.5 a question. The Mac replays chat history on each turn." : model=="Fixture" ? "Send up to 20 IDs from 0 to 15. Each run starts a fresh sequence and returns 13 IDs.":"Local conversation via Ollama").foregroundStyle(.secondary).padding()
                        }
                        ForEach(history.indices,id:\.self){i in
                            let user=history[i]["role"]=="user"
                            Text(history[i]["content"] ?? "").textSelection(.enabled).padding(14).background(user ? mint.opacity(0.15):Color.white.opacity(0.07),in:RoundedRectangle(cornerRadius:16)).frame(maxWidth:.infinity,alignment:user ? .trailing:.leading).id(i)
                        }
                        if !partial.isEmpty {Text(partial).textSelection(.enabled).padding(14).frame(maxWidth:.infinity,alignment:.leading).id(-1)}
                    }.onChange(of:partial){if !partial.isEmpty {proxy.scrollTo(-1,anchor:.bottom)}}.onChange(of:history.count){if !history.isEmpty {proxy.scrollTo(history.count-1)}}
                }
                Text(stats).font(.callout.monospaced()).foregroundStyle(mint).textSelection(.enabled)
                HStack{
                    TextField(model=="Fixture" ? "Token IDs":"Message",text:$input).textFieldStyle(.plain).onSubmit{if !busy && !input.isEmpty {generate(false)}}
                    Button("Send"){generate(false)}.buttonStyle(.borderedProminent).disabled(busy || input.isEmpty)
                }.padding(12).background(.white.opacity(0.08),in:RoundedRectangle(cornerRadius:14))
            }.padding(30)
        }.frame(minWidth:900,minHeight:710).background(Color(red:0.045,green:0.07,blue:0.11)).preferredColorScheme(.dark).tint(mint)
        .task {
            address=host.isEmpty ? "192.168.1.20":host
            if let path=installedQwen() ?? installedQwen(hui:true){
                if !FileManager.default.fileExists(atPath:q4File){q4File=path}
                model=host.isEmpty ? macQwen : gpuName
                input=""
            }
            let fd=apiSocket()
            api=fd<0 ? "Unavailable":"127.0.0.1:9433/v1"
            if fd>=0 {DispatchQueue.global().async {serve(fd)}}
            await refresh()
            while !Task.isCancelled {
                let result=await Task.detached {()->String in
                    var buf=[CChar](repeating:0,count:16)
                    return discover(&buf)==1 ? String(cString:buf):""
                }.value
                if !result.isEmpty {found=result}
                try? await Task.sleep(nanoseconds:1_000_000_000)
            }
        }
    }
    func shardBytes(_ cut:Int)->Int {251431936*(cut/4)+63650816*(cut%4)}
    func card(_ label:String,_ amount:String,_ detail:String)->some View{
        VStack(alignment:.leading,spacing:6){
            Text(label).font(.caption.bold()).foregroundStyle(mint)
            Text(amount).font(.title2.monospacedDigit().bold())
            Text(detail).foregroundStyle(.secondary)
        }.padding(18).frame(maxWidth:.infinity,alignment:.leading).background(.white.opacity(0.055),in:RoundedRectangle(cornerRadius:16))
    }
}
