#!/bin/bash
set -eu
cd "$(dirname "$0")"
ip="${1:-192.168.1.20}"
app=build/Relay.app/Contents/MacOS/Relay
[[ -x "$app" ]] || ./Build-Mac.command
echo "Check the Mac IP used when building your package."
echo "Current Mac addresses:"
ifconfig | awk '/inet / && $2!="127.0.0.1"{print $2}'
echo "Checking $ip on TCP 9431. Keep Relay GPU open on the PS4."
"$app" --probe "$ip"
