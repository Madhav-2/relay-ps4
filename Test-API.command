#!/bin/bash
set -eu
cd "$(dirname "$0")"
build/Relay.app/Contents/MacOS/Relay --serve &
pid=$!
trap 'kill "$pid" 2>/dev/null || true' EXIT
sleep 1
kill -0 "$pid"
url=http://127.0.0.1:9433/v1
curl -fsS "$url/models" | grep relay-host
curl -fsS "$url/chat/completions" -H 'Content-Type: application/json' -d '{"model":"relay-host","messages":[{"role":"user","content":"1 5 2 9"}]}' | grep '14 13 5 4 3 1 5 4 3 1 5 15 3'
