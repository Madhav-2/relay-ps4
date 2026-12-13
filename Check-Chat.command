#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
ip="${1:-192.168.1.20}"
export RELAY_TOKENS=16 RELAY_TEMP=0
prompt="Answer with just the name. What is the capital of Australia?"
mkdir -p build
dir=$(mktemp -d "$PWD/build/chat-XXXXXX")
echo "Results: $dir"
./Chat.command mac "$prompt" | tee "$dir/mac.txt"
./Chat.command "$ip" "$prompt" | tee "$dir/split.txt"
python3 - "$dir" <<'PY'
from pathlib import Path
import sys
p=Path(sys.argv[1])
def response(name):
    return (p/name).read_text().rstrip().split('Qwen › ',1)[1].split('\nMac [')[0].rsplit('\n',1)[0].strip()
a=response("mac.txt")
b=response("split.txt")
if not a or not b or a!=b:raise SystemExit("Text differed. Review both logs. No logits comparison was made.")
print("Matching nonempty responses:",a)
PY
