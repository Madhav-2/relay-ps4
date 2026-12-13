#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ ! -x build/Relay.app/Contents/MacOS/Relay ]]; then ./Build-Mac.command; fi
open "$PWD/build/Relay.app" || exec "$PWD/build/Relay.app/Contents/MacOS/Relay"
