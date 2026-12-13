#!/bin/bash
set -eu
cd "$(dirname "$0")"
ip="${1:-192.168.1.20}"
ref=recovery/full.f32
echo "de2621f3a0d7e8557ebdd7cfb56d64006fc9087b906d340a1c1033ccb98749e3  $ref" | shasum -a 256 -c -
for split in build/traces-0iHgA5/split.f32 build/resume-*/split.f32; do
    if [[ -f "$split" && $(stat -f%z "$split") == 7946240 ]]; then
        echo "Comparing existing split $split"
        python3 garlic/compare.py "$ref" "$split"
        exit 0
    fi
done
echo "Checking Relay GPU before uploading. No full-model pass needed."
./Check-PS4.command "$ip"
run=$(mktemp -d "$PWD/build/resume-XXXXXX")
model="$run/synthetic.bin"
trap 'rm -f "$model"' EXIT
python3 garlic/synthetic.py "$model"
echo "Running split only. Cold upload 2.18 GB. Leave Relay GPU open. Output: $run"
build/Relay.app/Contents/MacOS/Relay --gpu "$ip" "$model" 3 "$run/split.f32"
python3 garlic/compare.py "$ref" "$run/split.f32"
