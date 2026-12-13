import Foundation

struct Sampling {
    let temp:Double, p:Double, k:Int, penalty:Double, frequency:Double
    var rng:UInt64
    init(_ env:[String:String]=ProcessInfo.processInfo.environment)throws {
        func value(_ key:String,_ fallback:Double,_ range:ClosedRange<Double>)throws->Double{
            guard let v=Double(env["RELAY_"+key] ?? String(fallback)),v.isFinite,range.contains(v) else {throw Failure("Invalid RELAY_"+key)}
            return v
        }
        temp=try value("TEMP",0.8,0...2)
        p=try value("TOP_P",0.9,0.001...1)
        let size=try value("TOP_K",40,1...64)
        guard size.rounded()==size else {throw Failure("Expected integer top K")}
        k=Int(size)
        penalty=try value("REPEAT",1.12,1...2)
        frequency=try value("FREQ",0.15,0...2)
        if let seed=env["RELAY_SEED"] {
            guard let n=UInt64(seed) else {throw Failure("Invalid seed")}
            rng=n
        } else {rng=UInt64.random(in:0...UInt64.max)}
    }
    mutating func uniform()->Double {
        rng &+= 0x9e3779b97f4a7c15
        var z=rng
        z=(z ^ (z>>30)) &* 0xbf58476d1ce4e5b9
        z=(z ^ (z>>27)) &* 0x94d049bb133111eb
        return Double((z ^ (z>>31))>>11)/9007199254740992
    }
    static func candidates(_ scores:[Float])throws->[UInt32] {
        var pairs=[UInt32](repeating:0,count:128)
        guard relay_candidates(scores,UInt32(scores.count),&pairs)==1 else {throw Failure("Invalid scores")}
        return pairs
    }
    // A third identical consecutive 12–96 token block is a last-resort stop.
    static func loop(_ ids:[Int])->Bool {
        guard ids.count>=36 else {return false}
        for n in 12...min(96,ids.count/3) {
            let end=ids.count
            if ids[end-1] != ids[end-n-1] {continue}
            if ids[(end-2*n)..<end].elementsEqual(ids[(end-3*n)..<(end-n)]) {return true}
        }
        return false
    }
    mutating func pick(_ pairs:[UInt32],_ ids:[Int])throws->Int {
        guard pairs.count==128 else {throw Failure("Incomplete candidates")}
        var seen=Set<Int>(),freq=[Int:Int](),blocked=Set<Int>()
        for t in ids.suffix(256){freq[t,default:0]+=1}
        // Avoid completing an identical 12-token phrase within the last 512 tokens.
        if ids.count>=12 {
            for j in max(11,ids.count-512)..<ids.count where ids[j-1]==ids.last {
                if ids[(j-11)..<j].elementsEqual(ids.suffix(11)){blocked.insert(ids[j])}
            }
        }
        var choices=[(id:Int,s:Double)]()
        for i in stride(from:0,to:128,by:2){
            let id=Int(pairs[i])
            var s=Double(Float(bitPattern:pairs[i+1]))
            guard id<248320,s.isFinite,seen.insert(id).inserted else {throw Failure("Invalid candidate")}
            if id != 248046 && id != 248044 {
                if blocked.contains(id){continue}
                if let n=freq[id] {s=(s>0 ? s/penalty:s*penalty)-frequency*Double(n)}
            }
            choices.append((id,s))
        }
        if temp==0 || choices.isEmpty {return Int(pairs[0])}
        choices.sort{$0.s==$1.s ? $0.id<$1.id : $0.s>$1.s}
        let weights=choices.prefix(k).map{exp(($0.s-choices[0].s)/temp)}
        let cutoff=p*weights.reduce(0,+)
        var sum=0.0,last=0
        for i in weights.indices {sum+=weights[i];last=i;if sum>=cutoff {break}}
        var ticket=uniform()*sum
        for i in 0...last {ticket-=weights[i];if ticket<0{return choices[i].id}}
        return choices[last].id
    }
    static func test()throws{
        var a=try Sampling(["RELAY_SEED":"42"]),b=a
        var scores=(0..<256).map{Float($0%70)}
        let pairs=try candidates(scores)
        let ref=scores.indices.sorted{scores[$0]==scores[$1] ? $0<$1:scores[$0]>scores[$1]}
        for i in 0..<64 {guard Int(pairs[2*i])==ref[i],Float(bitPattern:pairs[2*i+1])==scores[ref[i]] else {throw Failure("Top candidates")}}
        let seq=Array(0..<11)+[69]+Array(0..<11)
        for _ in 0..<32 {
            let x=try a.pick(pairs,seq),y=try b.pick(pairs,seq)
            guard x==y,x != 69 else {throw Failure("Sampling replay")}
        }
        scores[1] = .nan
        guard (try? candidates(scores))==nil,loop(Array(repeating:Array(0..<13),count:3).flatMap{$0}),!loop(Array(0..<100)) else {throw Failure("Sampling checks")}
        print("Candidate ranking, seed, phrase block and loop tests passed")
    }
}
