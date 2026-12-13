"""Pinned Huihui Qwen3.5-4B conversion using the same Relay layout and quantizer."""
import convert as c
from pathlib import Path
import sys,json,struct,hashlib
rev='5581467dfd52bf338c782006a6cdce05c42594be'
def setup():
    c.SIZE=[0,4972947968,4105672464]
    def read(folder):
        out={}
        for i in (1,2):
            h=(c.root/folder/f'{i}.json').read_bytes()
            if folder=='hui':
                end=max(v['data_offsets'][1] for k,v in json.loads(h).items() if k!='__metadata__')
                assert end+8+len(h)==c.SIZE[i]
                assert c.sha(struct.pack('<Q',len(h))+h)==['','53e094941ce65e329937278325681036d5dc026ff6c9cb5d6ed6dcf3b6f235f4','020e32cb6cfe1e46f6ef0f3bcdf3a1642663a722ffca443898187e96f98a0dab'][i]
            for k,v in json.loads(h).items():
                if k.startswith('model.language_model.'):
                    a,b=v['data_offsets']
                    out[k]=(i,8+len(h)+a,b-a,v['shape'],v['dtype'])
        return out
    a,b=read('headers'),read('hui')
    assert len(a)==426 and a.keys()==b.keys()
    lookup={}
    for k,v in a.items():
        assert v[3]==b[k][3] and b[k][4]=='BF16'
        lookup[v[:2]]=b[k]
    plans=c.layout()
    for plan in plans:
        src=plan[-1]
        src[:]=[lookup[t[:2]] for t in src]
    c.layout=lambda:plans
    c.URL='https://huggingface.co/huihui-ai/Huihui-Qwen3.5-4B-abliterated/resolve/'+rev+'/model-0000{no}-of-00002.safetensors'
if __name__=='__main__':
    setup()
    c.run(Path(sys.argv[1]) if len(sys.argv)>1 else c.root.parent/'models'/'huihui')
