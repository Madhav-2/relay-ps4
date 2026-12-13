#!/bin/bash
set -eu
cd "$(dirname "$0")"
app=build/Relay.app/Contents/MacOS/Relay
if [[ ! -x "$app" ]]; then ./Build-Mac.command; app=build/Relay.app/Contents/MacOS/Relay; fi
ip="${1:-}"
if [[ -z "$ip" ]]; then read -rp "Console private IPv4: " ip; fi
./Check-PS4.command "$ip"
mkdir -p build
run=$(mktemp -d "$PWD/build/traces-XXXXXX")
model="${2:-}"
if [[ -z "$model" ]]; then
    model="$run/synthetic.bin"
    python3 garlic/synthetic.py "$model"
    trap 'rm -f "$run/synthetic.bin"' EXIT
    echo "Sparse synthetic Q4i test, no language capability."
fi
echo "Traces in $run"
echo "Start a fresh Relay GPU session on the console. Each cold upload is over 2 GB."
read -rp "Press Return when ready. "
"$app" --gpu "$ip" "$model" 0 "$run/full.f32"
read -rp "Close and relaunch Relay GPU on the PS4. Press Return when ready. "
"$app" --gpu "$ip" "$model" 3 "$run/split.f32"
python3 garlic/compare.py "$run/full.f32" "$run/split.f32"
