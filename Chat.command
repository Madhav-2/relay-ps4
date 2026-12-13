#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
app=build/Relay.app/Contents/MacOS/Relay
model="${RELAY_MODEL:-$PWD/models/qwen3.5-4b-q4i.bin}"
if [[ -z "${RELAY_MODEL:-}" && ! -f "$model" ]]; then model="$HOME/Library/Application Support/Relay/models/qwen3.5-4b-q4i.bin"; fi
if [[ ! -f "$model" ]]; then echo "Model missing. Run ./Get-Qwen.command or set RELAY_MODEL to your converted file."; exit 1; fi
[[ -x "$app" ]] || ./Build-Mac.command
host="${1:-192.168.1.20}"
if [[ $# -gt 0 ]]; then shift; fi
if [[ "$host" != mac ]]; then
    echo "PS4 $host • Mac layers ${RELAY_CUT:-3} • Keep Relay GPU open during upload."
    export RELAY_FAST="${RELAY_FAST:-0}"
fi
echo "Use /paste then /send for multiline messages, /clear for a fresh conversation, /quit to finish."
exec "$app" --chat "$host" "$model" "${RELAY_TOKENS:-8192}" "$@"
