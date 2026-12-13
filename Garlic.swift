import Foundation
import CryptoKit

let gpuName="Qwen3.5-4B · Garlic GPU"
let q4Size=2369046528
// Accessed only under gate. Avoid rereading the entire file on every turn.
private var lastShard:(String,Data)?
private func stamp(_ source:FileHandle,_ cut:Int)throws->String {
    var s=stat()
    guard fstat(source.fileDescriptor,&s)==0 else {throw Failure("Cannot stat model file")}
    return "\(s.st_dev):\(s.st_ino):\(s.st_size):\(s.st_mtimespec.tv_sec):\(s.st_mtimespec.tv_nsec):\(s.st_ctimespec.tv_sec):\(s.st_ctimespec.tv_nsec):\(cut)"
}
func gpuRun(_ ip:String,_ file:String,_ cut:Int,_ prompt:[Int],_ count:Int,_ trace:String?=nil,update:ChatUpdate?=nil)throws->(String,String){
    guard gate.try() else {throw Failure("Worker busy")}
    defer {gate.unlock()}
    guard !ip.isEmpty else {throw Failure("Select your PS4 first")}
    guard (0...31).contains(cut),!prompt.isEmpty,prompt.allSatisfy({(0..<248320).contains($0)}),
          (1...8192).contains(count),prompt.count+count<=8193 else {throw Failure("Invalid token IDs or context")}
    let source=try FileHandle(forReadingFrom:URL(fileURLWithPath:file))
    defer {try? source.close()}
    guard try source.seekToEnd()==q4Size else {throw Failure("Expected 2,369,046,528-byte Garlic q4i file")}
    configureBackend()
    if cut>0 {
        guard prefix_open_ctx(file,UInt32(cut),UInt32(prompt.count+count-1))==0 else {throw Failure("Prefix mapping failed")}
    }
    defer {prefix_close()}
    let moved=251431936*(cut/4)+63650816*(cut%4)
    let split=357591040+moved
    let stateBytes=(cut-cut/4)*2195456+(cut/4)*(prompt.count+count-1)*3088
    let ranges=[0..<357591040,split..<q4Size]
    func blocks(_ visit:(Data)throws->Void)throws{
        for range in ranges {
            try source.seek(toOffset:UInt64(range.lowerBound))
            var left=range.count
            while left>0 {
                guard let data=try source.read(upToCount:min(1048576,left)), !data.isEmpty else {throw Failure("Short weight read")}
                try visit(data);left-=data.count
            }
        }
    }
    update?("Checking weights…",nil)
    let identity=try stamp(source,cut)
    let digest:Data
    if let last=lastShard, last.0==identity {digest=last.1}
    else {
        var hash=SHA256()
        try blocks{hash.update(data:$0)}
        guard try stamp(source,cut)==identity else {throw Failure("File changed while reading")}
        digest=Data(hash.finalize())
        lastShard=(identity,digest)
    }
    let fd=try openGPU(ip)
    let socket=FileHandle(fileDescriptor:fd,closeOnDealloc:true)
    defer {try? socket.close()}
    func read(_ n:Int)throws->Data{
        var d=Data()
        while d.count<n {
            guard let b=try socket.read(upToCount:n-d.count),!b.isEmpty else {throw Failure("PS4 disconnected. Check the cache edition setting and keep the matching console app open.")}
            d.append(b)
        }
        return d
    }
    func send(_ a:[UInt32])throws{try socket.write(contentsOf:a.withUnsafeBytes{Data($0)})}
    let hello=try read(16).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
    let modern=hello[0]==0x33594c52
    guard (modern || hello[0]==0x32594c52),hello.dropFirst().elementsEqual([2560,248320,8192]) else {throw Failure("Launch Relay GPU on PS4")}
    let env=ProcessInfo.processInfo.environment
    var sampler=try Sampling(),looped=false
    let sample=trace==nil && sampler.temp>0 && modern
    let full=trace==nil && sampler.temp>0 && !modern && env["RELAY_FULL_SCORES"]=="1"
    let requested=env["RELAY_FAST"].map{$0=="1"} ?? UserDefaults.standard.bool(forKey:"extended")
    let fast=sample || (!full && trace==nil && requested && cut>0)
    let skipped=fast ? prompt.count-1:0
    var mode:UInt32=(trace != nil || full) ? 1:(fast ? UInt32(prompt.count+1):0)
    if sample {mode |= 0x80000000}
    let label=sample ? "sampling · 64 candidates":(full ? "sampling · full scores":(modern || sampler.temp==0 ? "greedy":"legacy greedy · loop guard only"))
    update?("Decoding · "+label,nil)
    try send([UInt32(cut),mode])
    try socket.write(contentsOf:digest)
    update?("Checking PS4 memory and cache…",nil)
    var cacheLimit=timeval(tv_sec:180,tv_usec:0)
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&cacheLimit,socklen_t(MemoryLayout<timeval>.size))
    let ack=try read(32).withUnsafeBytes{Array($0.bindMemory(to:UInt64.self))}
    guard (ack[0]==1 || ack[0]==2),ack[1]==q4Size-moved else {throw Failure("Restart console app to change partition or model. Check GPU initialization.")}
    if ack[0]==1 {
        var sent=0, milestone=0
        try blocks { data in
            if Task.isCancelled {throw Failure("Stopped")}
            try socket.write(contentsOf:data)
            sent+=data.count
            let pct=sent*100/Int(ack[1])
            if pct>=milestone {
                update?("PS4 · Upload \(pct)%",nil)
                milestone=pct+1
            }
        }
    } else {update?("PS4 connected · Reusing weights",nil)}
    guard try read(4)==Data("RADY".utf8) else {throw Failure("GPU weight load failed")}
    var decodeLimit=timeval(tv_sec:20,tv_usec:0)
    setsockopt(fd,SOL_SOCKET,SO_RCVTIMEO,&decodeLimit,socklen_t(MemoryLayout<timeval>.size))
    var log:FileHandle?
    if let trace=trace {
        let url=URL(fileURLWithPath:trace)
        try Data().write(to:url,options:.withoutOverwriting)
        log=try FileHandle(forWritingTo:url)
    }
    defer {try? log?.close()}
    let start=ProcessInfo.processInfo.systemUptime
    var first=start,ids=[Int](),x=[Float](repeating:0,count:2560),steps=0
    for pos in 0..<(prompt.count+count-1){
        if Task.isCancelled {throw Failure("Stopped")}
        if pos<prompt.count {update?("PS4 · Reading prompt \(pos+1) / \(prompt.count)",nil)}
        let id=UInt32(pos<prompt.count ? prompt[pos]:ids.last!)
        if cut==0 {try send([UInt32(pos),id])}
        else {
            guard prefix_run(id,&x)==0 else {throw Failure("Invalid activation")}
            var frame=withUnsafeBytes(of:UInt32(pos)){Data($0)}
            x.withUnsafeBytes{frame.append(contentsOf:$0)}
            try socket.write(contentsOf:frame)
        }
        if pos<skipped {
            if (pos+1)%8==0 {
                let ack=try read(4).withUnsafeBytes{$0.loadUnaligned(as:UInt32.self)}
                guard ack==UInt32(pos) else {throw Failure("Prompt position mismatch")}
            }
            steps+=1
            continue
        }
        let next:Int
        if sample {
            let pairs=try read(512).withUnsafeBytes{Array($0.bindMemory(to:UInt32.self))}
            next=try sampler.pick(pairs,ids)
        }else if full {
            let data=try read(248320*4)
            if pos<prompt.count-1 {next=0}
            else {
                let scores=data.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
                next=try sampler.pick(Sampling.candidates(scores),ids)
            }
        }else if let log=log {
            let bytes=try read(248320*4)
            try log.write(contentsOf:bytes)
            let scores=bytes.withUnsafeBytes{Array($0.bindMemory(to:Float.self))}
            guard scores.allSatisfy({$0.isFinite}) else {throw Failure("Nonfinite logits")}
            next=scores.firstIndex(of:scores.max()!)!
        }else {next=Int(try read(4).withUnsafeBytes{$0.loadUnaligned(as:UInt32.self)})}
        guard next<248320 else {throw Failure("Invalid worker token")}
        steps+=1
        if pos==prompt.count-1 {first=ProcessInfo.processInfo.systemUptime}
        if pos>=prompt.count-1 {
            ids.append(next)
            if trace==nil && (next==248046 || next==248044){break}
            if trace==nil && Sampling.loop(ids){looped=true;break}
            if let update=update {update("Mac + PS4 · \(ids.count) generated",GarlicBPE.shared?.decode(ids))}
        }
    }
    let rate=Double(ids.count-1)/max(0.000001,ProcessInfo.processInfo.systemUptime-first)
    let speed=(cut>0 ? backendName()+" · ":"")+String(format:"%.1f ms TTFT · %.2f tok/s",1000*(first-start),rate)
    let upload=ack[0]==1 ? Int(ack[1]):0
    let memory="Mac [0,\(cut)) weights \(cut==0 ? 0:357580800+moved) B + state \(stateBytes) B · PS4 [\(cut),32) weights \(ack[1]) B, GPU \(ack[2])/\(ack[3]) B"
    let replyBytes=sample ? 512:((trace != nil || full) ? 993280:4)
    let received=52+(steps-skipped)*replyBytes+(skipped/8)*4
    let traffic="↑ \(40+upload+steps*(cut==0 ? 8:10244)) B ↓ \(received) B"
    return (ids.map(String.init).joined(separator:" "),speed+" · "+label+(looped ? " · loop stopped":"")+"\n"+memory+"\n"+traffic)
}

final class GarlicBPE {
    private var t=Tokenizer()
    private let bytes:NSData
    static let shared=try? GarlicBPE()
    private init() throws {
        let data=try Data(contentsOf:resources.appendingPathComponent("tokenizer.bin"))
        guard SHA256.hash(data:data).map({String(format:"%02x",$0)}).joined()=="e6bea74cc5bd47274e5913dce70b147d8bf945a1be92064ed3eed7abe23e3715" else {throw Failure("Tokenizer checksum failed")}
        bytes=data as NSData
        guard tok_load(&t,bytes.bytes.assumingMemoryBound(to:UInt8.self),bytes.length)==0 else {throw Failure("Tokenizer load failed")}
    }
    func encode(_ s:String)throws->[Int] {
        guard !s.utf8.contains(0),s.utf8.count<=65536 else {throw Failure("Invalid text or prompt too long")}
        var ids=[UInt32](repeating:0,count:8193)
        var tok=t
        let n=tok_encode(&tok,s,&ids,8193)
        guard n<=8192 else {throw Failure("Context exceeded")}
        return ids.prefix(Int(n)).map(Int.init)
    }
    func decode(_ ids:[Int])->String {
        var data=Data(),tok=t
        for id in ids {
            var p:UnsafePointer<UInt8>?
            let n=tok_piece(&tok,UInt32(id),&p)
            if n>0,let p=p {data.append(p,count:Int(n))}
        }
        return String(decoding:data,as:UTF8.self)
    }
    func template(_ history:[[String:String]])throws->[Int]{
        var ids=[Int]()
        for message in history {
            guard let role=message["role"],["system","assistant","user"].contains(role),let s=message["content"] else {throw Failure("Expected text chat messages")}
            ids += [248045]
            ids += try encode(role+"\n")
            if role=="assistant" {ids += [248068]+(try encode("\n\n"))+[248069]+(try encode("\n\n"))}
            ids += try encode(s)
            ids += [248046]
            ids += try encode("\n")
            guard ids.count<8192 else {throw Failure("Clear history to free context")}
        }
        ids += [248045]
        ids += try encode("assistant\n")
        ids += [248068]+(try encode("\n\n"))+[248069]+(try encode("\n\n"))
        return ids
    }
}
func gpuChat(_ ip:String,_ file:String,_ cut:Int,_ history:[[String:String]],_ count:Int,update:ChatUpdate?=nil,finish:((String)->Void)?=nil)throws->(String,String){
    guard let bpe=GarlicBPE.shared else {throw Failure("Garlic tokenizer missing or damaged")}
    guard !file.isEmpty else {throw Failure("Choose Garlic's qwen3.5-4b-q4i.bin first")}
    let prompt=try bpe.template(history)
    let budget=try replyBudget(prompt.count,count)
    let result=try gpuRun(ip,file,cut,prompt,budget,update:update)
    var ids=try parse(result.0)
    let stopped=ids.last==248046 || ids.last==248044
    if stopped {ids.removeLast()}
    let ended=stopped || ids.count<budget
    finish?(ended ? "stop":"length")
    let status=" · \(ids.count)/\(budget) tokens"+(ended ? "":" · limit reached")
    return (bpe.decode(ids),result.1.replacingOccurrences(of:" tok/s",with:" tok/s"+status))
}

func openGPU(_ address:String)throws->Int32 {
    let ip=address.trimmingCharacters(in:.whitespacesAndNewlines)
    let fd=connectPeer(ip)
    if fd>=0 {return fd}
    let code=errno
    let hint:String
    switch code {
    case EINVAL: hint="Use the private IPv4 shown on the PS4."
    case EACCES,EPERM: hint="Check Local Network access for Terminal or Relay in System Settings > Privacy & Security."
    case ECONNREFUSED: hint="Check the IP and open Relay GPU on the PS4. Keep it in the foreground."
    case ETIMEDOUT,EHOSTUNREACH,ENETUNREACH,EHOSTDOWN: hint="Check both addresses, Local Network access and whether the router allows devices to reach one another."
    default:hint="Check the PS4 screen and network."
    }
    throw Failure("TCP \(ip):9431 failed (\(code)) — \(String(cString:strerror(code))). \(hint)")
}
func probeGPU(_ ip:String)throws {
    let fd=try openGPU(ip)
    defer {close(fd)}
    print("TCP connected. Checking the PS4 worker header…")
    var buf=[UInt32](repeating:0,count:4)
    let n=buf.withUnsafeMutableBytes{recv(fd,$0.baseAddress,16,MSG_WAITALL)}
    if n<0 {throw Failure("Header read failed: "+String(cString:strerror(errno)))}
    guard n==16 else {throw Failure("Worker closed after \(n) header bytes. Check the paired Mac IP and restart Relay GPU.")}
    guard buf==[0x32594c52,2560,248320,8192] || buf==[0x33594c52,2560,248320,8192] else {throw Failure("Unexpected header. Launch Relay GPU, not Relay Fixture.")}
    print("PASS — Relay GPU responded. No weights sent.")
}
