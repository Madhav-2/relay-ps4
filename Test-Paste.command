#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
out=$(printf '/paste\nignore\n/cancel\n/paste\nLine one\n\nLine two\n/send\n/clear\n\033[200~Line one\n\nLine two\033[201~\n/quit\n' | RELAY_TEMP=0 RELAY_TOKENS=1 ./Chat.command mac)
[[ $(grep -c 'Up to ' <<< "$out") == 2 && $(grep -c 'Qwen ›' <<< "$out") == 2 ]]
echo 'PASS · one reply per multiline input, cancelled block discarded'
