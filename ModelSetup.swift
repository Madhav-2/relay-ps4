import Foundation

let standardModelFolder=FileManager.default.homeDirectoryForCurrentUser
    .appendingPathComponent("Library/Application Support/Relay/models",isDirectory:true)

// Offline inference stays separate from this explicit, user-initiated download.
func prepareCheckpoint(hui:Bool=false,_ progress:@escaping @Sendable (String)->Void)throws->String {
    if let existing=installedQwen(hui:hui){return existing}
    let folder=hui ? standardModelFolder.appendingPathComponent("huihui"):standardModelFolder
    let converter=resources.appendingPathComponent(hui ? "converter/huihui.py":"converter/convert.py")
    guard FileManager.default.fileExists(atPath:converter.path) else {throw Failure("Model converter missing. Rebuild Relay.")}
    try FileManager.default.createDirectory(at:folder,withIntermediateDirectories:true)
    let process=Process(),pipe=Pipe()
    process.executableURL=URL(fileURLWithPath:"/usr/bin/env")
    process.arguments=["python3","-B","-u",converter.path,folder.path]
    var env=ProcessInfo.processInfo.environment
    env["PATH"]="/opt/homebrew/bin:/usr/local/bin:/Library/Frameworks/Python.framework/Versions/Current/bin:/usr/bin:/bin"
    process.environment=env
    process.standardOutput=pipe
    process.standardError=pipe
    try process.run()
    var tail=""
    while true {
        let data=pipe.fileHandleForReading.availableData
        if data.isEmpty {break}
        let lines=String(decoding:data,as:UTF8.self).split(separator:"\n")
        if let last=lines.last {
            tail=String(last.suffix(220))
            if last.contains("converted"){progress("Qwen3.5 · "+tail)}
        }
    }
    process.waitUntilExit()
    guard process.terminationStatus==0,let result=installedQwen(hui:hui) else {
        throw Failure("Download paused. Retry to resume. "+tail)
    }
    return result
}

// Balance the fraction of the configured model budgets consumed on either device.
// No speed claims. Console reservations reflect the allocation logic in port.py.
func balancedCut(extended:Bool,physical:UInt64=ProcessInfo.processInfo.physicalMemory)->Int {
    let mac=Double(physical)/3, console=Double(2560*1024*1024)
    var best=Double.infinity,chosen=3
    for cut in 1...(extended ? 31:3) {
        let weights=357580800+(cut/4)*251431936+(cut%4)*63650816
        let state=(cut-cut/4)*2195456+(cut/4)*8192*3088
        let macUse=Double(weights+state+64*1024*1024)/mac
        let gpuUse=Double(max(960,2560-64*cut)*1024*1024)/console
        let cost=max(macUse,gpuUse)
        if cost<best {chosen=cut;best=cost}
    }
    return chosen
}
