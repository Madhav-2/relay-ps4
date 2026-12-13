"""Offline fixture preparation and independent scalar reference."""
import array
import json
import math
import random
import struct
from pathlib import Path

D, V, CTX = 8, 16, 32
PROMPT = [1, 5, 2, 9]
STEPS = 16
ROOT = Path(__file__).resolve().parent

def mat(w, x):
    return [sum(a*b for a,b in zip(w[i:i+D], x)) for i in range(0,len(w),D)]

def block(weights, x, cache):
    q,k,v = [mat(w,x) for w in weights[:3]]
    cache.append((k,v))
    score = [sum(a*b for a,b in zip(q,key))/math.sqrt(D) for key,_ in cache]
    prob = [math.exp(s-max(score)) for s in score]
    mix = [sum(p*v[i] for p,(_,v) in zip(prob,cache))/sum(prob) for i in range(D)]
    return [a+b for a,b in zip(x,mat(weights[3],mix))]

def setup():
    rng=random.Random(106)
    def weights(n):
        return list(array.array('f',(rng.uniform(-0.45,0.45) for _ in range(n))))
    emb=weights(V*D)
    layers=[[weights(D*D) for _ in range(4)] for _ in range(2)]
    head=weights(V*D)
    (ROOT/'prefix.bin').write_bytes(struct.pack('<384f',*(emb+sum(layers[0],[]))))
    with (ROOT/'suffix.h').open('w') as out:
        for name,data in zip(('wq','wk','wv','wo','head'),layers[1]+[head]):
            out.write('static const float '+name+'[] = {\n')
            for i in range(0,len(data),D):
                out.write(', '.join(float(x).hex()+'f' for x in data[i:i+D])+',\n')
            out.write('};\n')
    caches=[[],[]]
    golden=[]
    token=PROMPT[0]
    for pos in range(STEPS):
        x=emb[token*D:(token+1)*D]
        for w,c in zip(layers,caches):
            x=block(w,x,c)
        logits=mat(head,x)
        golden.append(logits)
        token=PROMPT[pos+1] if pos+1<len(PROMPT) else logits.index(max(logits))
    (ROOT/'golden.json').write_text(json.dumps(golden))
if __name__=='__main__':
    setup()
