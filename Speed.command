#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
d=$(mktemp -d build/speed.XXXXXX)
model="${RELAY_MODEL:-models/qwen3.5-4b-q4i.bin}"
for mode in SCALAR NEON; do
  clang -O3 -DRELAY_$mode -fblocks garlic/{prefix,speed}.c -o "$d/$mode"
done
for mode in SCALAR NEON NEON SCALAR SCALAR NEON; do
  echo "$mode"
  "$d/$mode" "$model" > "$d/$mode.bin"
done
python3 - "$d" <<'PY'
import sys,array,math,pathlib
def load(name):return array.array('f',(pathlib.Path(sys.argv[1])/(name+'.bin')).read_bytes())
a,b=map(load,['SCALAR','NEON'])
assert len(a)==len(b)==68*2560 and all(map(math.isfinite,a+b))
err=math.sqrt(sum((x-y)**2 for x,y in zip(a,b))/sum(x*x for x in a))
print('Relative RMS error',err)
if err>0.001:raise SystemExit('Residual mismatch')
PY
