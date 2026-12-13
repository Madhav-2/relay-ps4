import Foundation
typealias Object=[String:Any]
func request(_ path:String,_ body:Object?=nil) async throws ->Object {
    var r=URLRequest(url:URL(string:"http://127.0.0.1:11434/"+path)!)
    r.timeoutInterval=1800
    if let body=body {
        r.httpMethod="POST";r.httpBody=try JSONSerialization.data(withJSONObject:body)
        r.setValue("application/json",forHTTPHeaderField:"Content-Type")
    }
    let (d,_)=try await URLSession.shared.data(for:r)
    guard let json=try JSONSerialization.jsonObject(with:d) as? Object else {throw Failure("Check Ollama")}
    if let e=json["error"] as? String {throw Failure(e)}
    return json
}
func handle(_ fd:Int32,_ ip:String,_ initial:Data=Data())throws ->Object {
    var bytes=initial
    let marker=Data("\r\n\r\n".utf8)
    func more()throws {
        var b=[UInt8](repeating:0,count:4096)
        let n=recv(fd,&b,b.count,0)
        guard n>0,bytes.count+n<=65536 else {throw Failure("Invalid request")}
        bytes.append(contentsOf:b.prefix(n))
    }
    while bytes.range(of:marker)==nil {try more()}
    let end=bytes.range(of:marker)!.upperBound
    let lines=String(decoding:bytes.prefix(end),as:UTF8.self).lowercased().components(separatedBy:"\r\n")
    guard lines.contains("host: 127.0.0.1:9433") || lines.contains("host: localhost:9433"), !lines.contains(where:{$0.hasPrefix("origin:")}) else {throw Failure("Local clients only")}
    let gpu=UserDefaults.standard.bool(forKey:"gpuAPI") && fd>=0
    let name=gpu ? "relay-qwen35-4b" : ip.isEmpty ? "relay-host" : "relay-split"
    if lines[0].hasPrefix("get /v1/models "){return ["object":"list","data":[["id":name,"object":"model","owned_by":"relay","created":0] as Object]]}
    guard lines[0].hasPrefix("post /v1/chat/completions "),
          let l=lines.first(where:{$0.hasPrefix("content-length:")}),
          let size=Int(l.dropFirst(15).trimmingCharacters(in:.whitespaces)),(1...60000).contains(size) else {throw Failure("Expected chat completion")}
    while bytes.count<end+size {try more()}
    guard let body=try JSONSerialization.jsonObject(with:bytes[end..<end+size]) as? Object,
          body["model"] as? String==name,body["stream"] as? Bool != true,
          let messages=body["messages"] as? [Object],let content=messages.last?["content"] as? String else {throw Failure("Use \(name) with stream false")}
    var reason="length"
    let result:(String,String)
    if gpu {
        guard let chat=messages as? [[String:String]] else {throw Failure("Text messages only")}
        let defaults=UserDefaults.standard
        let cut=defaults.integer(forKey:"cut")
        result=try gpuChat(ip,defaults.string(forKey:"q4File") ?? "",cut==0 ? 3:cut,chat,body["max_tokens"] as? Int ?? contextSize,finish:{reason=$0})
    }else {result=try runSplit(ip,try parse(content),body["max_tokens"] as? Int ?? 13)}
    return ["id":"chatcmpl-"+UUID().uuidString,"created":Int(Date().timeIntervalSince1970),"object":"chat.completion","model":name,"choices":[["index":0,"message":["role":"assistant","content":result.0],"finish_reason":reason] as Object]]
}
func parse(_ text:String)throws->[Int]{
    try text.split(whereSeparator:{$0.isWhitespace}).map{guard let id=Int($0) else {throw Failure("Fixture accepts numeric IDs only")};return id}
}
func serve(_ server:Int32){
    while true {
        let fd=nextClient(server)
        if fd<0 {return}
        defer {close(fd)}
        var status="200 OK",obj:Object
        do {obj=try handle(fd,UserDefaults.standard.string(forKey:"target") ?? "")}
        catch {status="400 Bad Request";obj=["error":["message":error.localizedDescription,"type":"invalid_request_error"]]}
        guard let data=try? JSONSerialization.data(withJSONObject:obj) else {continue}
        var reply=Data("HTTP/1.1 \(status)\r\nContent-Type: application/json\r\nContent-Length: \(data.count)\r\nConnection: close\r\n\r\n".utf8)
        reply.append(data)
        while !reply.isEmpty {
            let n=reply.withUnsafeBytes{send(fd,$0.baseAddress,$0.count,0)}
            if n<=0 {break}
            reply.removeFirst(n)
        }
    }
}
