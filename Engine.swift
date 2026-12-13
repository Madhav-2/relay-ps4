import Foundation
struct Failure: LocalizedError {
    let errorDescription:String?
    init(_ message:String){errorDescription=message}
}
let resources = Bundle.main.resourceURL!
let gate = NSLock()
func runSplit(_ host:String, _ prompt:[Int], _ count:Int, verify:Bool=false) throws -> (String,String) {
    guard gate.try() else {throw Failure("Worker busy")}
    defer {gate.unlock()}
    guard !prompt.isEmpty, prompt.allSatisfy({(0..<16).contains($0)}), count>0, count<=32, prompt.count+count<=33 else {throw Failure("Enter IDs 0–15. Maximum 32 forward passes.")}
    let weights=try Data(contentsOf:resources.appendingPathComponent("prefix.bin"))
    guard weights.count==1536 else {throw Failure("Invalid prefix")}
    let golden = verify ? try JSONDecoder().decode([[Double]].self,from:Data(contentsOf:resources.appendingPathComponent("golden.json"))) : []
    let proc=Process(), input=Pipe(), output=Pipe()
    let reader:FileHandle, writer:FileHandle
    if host.isEmpty {
        proc.executableURL=resources.appendingPathComponent("worker")
        proc.standardInput=input; proc.standardOutput=output
        try proc.run()
        reader=output.fileHandleForReading; writer=input.fileHandleForWriting
    } else {
        let fd=connectPeer(host)
        guard fd>=0 else {throw Failure("Check PS4 address and paired Mac IP")}
        reader=FileHandle(fileDescriptor:fd,closeOnDealloc:true);writer=reader
    }
    defer {try? writer.close(); if host.isEmpty {proc.waitUntilExit()}}
    func readExact(_ size:Int)throws -> Data {
        var data=Data()
        while data.count<size {
            guard let chunk=try reader.read(upToCount:size-data.count), !chunk.isEmpty else {throw Failure("Worker disconnected")}
            data.append(chunk)
        }
        return data
    }
    guard try readExact(16)==[UInt32(0x314c4c53),1,1536,2048].withUnsafeBytes({Data($0)}) else {throw Failure("Wrong worker version")}
    var k=[[Float]](),v=[[Float]](),ids=[Int](),peak=0.0
    func mat(_ offset:Int,_ x:[Float])->[Float] {
        weights.withUnsafeBytes { bytes in
            let w=bytes.bindMemory(to:Float.self)
            return (0..<8).map { i in
                var s:Float=0
                for j in 0..<8 {s += w[offset+i*8+j]*x[j]}
                return s
            }
        }
    }
    let start=ProcessInfo.processInfo.systemUptime
    var first=start
    let steps=prompt.count+count-1
    for pos in 0..<steps {
        let token=pos<prompt.count ? prompt[pos] : ids.last!
        let x=weights.withUnsafeBytes { Array($0.bindMemory(to:Float.self)[token*8..<token*8+8]) }
        let q=mat(128,x)
        k.append(mat(192,x));v.append(mat(256,x))
        let scores=k.map { zip(q,$0).map(*).reduce(0,+)/sqrtf(8) }
        let high=scores.max()!
        let prob=scores.map {expf($0-high)}
        let total=prob.reduce(0,+)
        var mix=[Float](repeating:0,count:8)
        for i in 0...pos {for j in 0..<8 {mix[j]+=prob[i]*v[i][j]}}
        let residual=zip(x,mat(320,mix.map{$0/total})).map(+)
        var frame=withUnsafeBytes(of:UInt32(pos)){Data($0)}
        residual.withUnsafeBytes{frame.append(contentsOf:$0)}
        try writer.write(contentsOf:frame)
        let logits=try readExact(64).withUnsafeBytes {Array($0.bindMemory(to:Float.self))}
        guard logits.allSatisfy({$0.isFinite}) else {throw Failure("Invalid logits")}
        let id=logits.firstIndex(of:logits.max()!)!
        if verify {
            let ref=golden[pos]
            for i in 0..<16 {peak=max(peak,abs(Double(logits[i])-ref[i]))}
            guard peak<=1e-5,id==ref.firstIndex(of:ref.max()!) else {throw Failure("Mismatch at position \(pos)")}
        }
        if pos==prompt.count-1 {first=ProcessInfo.processInfo.systemUptime}
        if pos>=prompt.count-1 {ids.append(id)}
    }
    let duration=ProcessInfo.processInfo.systemUptime-first
    let stats=String(format:"%.2f ms TTFT   ·   %.1f tok/s   ·   ↑ %d B   ↓ %d B",1000*(first-start),Double(count-1)/duration,36*steps,16+64*steps)
    return (ids.map(String.init).joined(separator:" "),stats+(verify ? String(format:"   ·   max Δ %.2g",peak) : ""))
}
