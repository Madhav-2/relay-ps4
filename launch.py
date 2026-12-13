"""Coordinate the fixed benchmark. One worker connection owns one sequence."""
import argparse
import ipaddress
import json
import math
import socket
import struct
import subprocess
import time
from contextlib import ExitStack
from fixture import ROOT, D, PROMPT, STEPS, block

def private(s):
    a=ipaddress.IPv4Address(s)
    if not any(a in ipaddress.IPv4Network(n) for n in ('192.168.0.0/16','10.0.0.0/8','172.16.0.0/12')):
        raise ValueError('Use an RFC1918 private LAN address')
    return str(a)

def receive(stream,n):
    data=stream.read(n)
    if len(data)!=n:
        raise RuntimeError('Worker disconnected during a frame')
    return data

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--ps4',type=private)
    args=parser.parse_args()
    raw=(ROOT/'prefix.bin').read_bytes()
    if len(raw)!=1536: raise ValueError('Prefix shape mismatch')
    floats=memoryview(raw).cast("f")
    emb=floats[:128]
    weights=[floats[i:i+64] for i in range(128,384,64)]
    gold=json.loads((ROOT/'golden.json').read_text())
    with ExitStack() as stack:
        if args.ps4:
            sock=stack.enter_context(socket.create_connection((args.ps4,9431),timeout=15))
            sock.setsockopt(socket.IPPROTO_TCP,socket.TCP_NODELAY,1)
            reader=stack.enter_context(sock.makefile('rb'))
            writer=stack.enter_context(sock.makefile('wb'))
        else:
            worker=stack.enter_context(subprocess.Popen([ROOT/'build/worker'],stdin=subprocess.PIPE,stdout=subprocess.PIPE))
            reader,writer=worker.stdout,worker.stdin
        info=struct.unpack('<4I',receive(reader,16))
        if info!=(0x314c4c53,1,1536,2048): raise RuntimeError(f'Unexpected worker {info}')
        cache=[]
        token=PROMPT[0]
        peak=0
        generated=[]
        times=[]
        start=time.perf_counter()
        for pos in range(STEPS):
            x=block(weights,emb[token*D:(token+1)*D],cache)
            writer.write(struct.pack('<I8f',pos,*x))
            writer.flush()
            logits=struct.unpack('<16f',receive(reader,64))
            times.append(time.perf_counter())
            if not all(math.isfinite(y) for y in logits): raise ValueError('Nonfinite output')
            err=max(abs(y-z) for y,z in zip(logits,gold[pos]))
            peak=max(peak,err)
            token=logits.index(max(logits))
            if err>1e-5 or token!=gold[pos].index(max(gold[pos])):
                raise ValueError(f'position {pos}, error {err}, greedy ID {token}')
            if pos+1<len(PROMPT): token=PROMPT[pos+1]
            else: generated.append(token)
        print(json.dumps(dict(backend='PS4 CPU' if args.ps4 else 'Mac child process', layers={'Mac':[0],'worker':[1]},
            generated=generated, max_abs_logit_error=peak,prefix_parameter_bytes=len(raw),suffix_parameter_bytes=info[2],
            worker_KV_reserved_bytes=info[3],prefix_KV_logical_scalars=2*D*len(cache),
            Mac_sent_bytes=36*STEPS,Mac_received_bytes=16+64*STEPS,worker_sent_bytes=16+64*STEPS,worker_received_bytes=36*STEPS,
            warm_TTFT_ms=1000*(times[len(PROMPT)-1]-start),decode_tokens_per_s=(STEPS-len(PROMPT))/(times[-1]-times[len(PROMPT)-1])),indent=2))
if __name__=='__main__': main()
