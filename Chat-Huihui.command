#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
export RELAY_MODEL="$PWD/models/huihui/qwen3.5-4b-q4i.bin"
if [[ ! -f "$RELAY_MODEL" ]]; then
    alt="$HOME/Library/Application Support/Relay/models/huihui/qwen3.5-4b-q4i.bin"
    if [[ -f "$alt" ]]; then export RELAY_MODEL="$alt"; else python3 -u garlic/huihui.py; fi
fi
echo "Huihui Qwen3.5-4B abliterated · Q4i"
if [[ $# -eq 0 ]]; then set -- mac; fi
exec ./Chat.command "$@"
