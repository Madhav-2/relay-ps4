#!/bin/bash
set -eu
cd "$(dirname "$0")"
python3 - "${1:?Pass the Mac private Ethernet IPv4 address}" <<'PY'
from launch import private
from ipaddress import IPv4Address
from pathlib import Path
import sys
Path('peer.h').write_text(f'#define MAC_PEER {int(IPv4Address(private(sys.argv[1])))}u\n')
PY
docker build --platform linux/amd64 -t local/layerlab-sdk:0.5.4 - < Dockerfile
docker run --rm -e RELAY_SAMPLE="${RELAY_SAMPLE:-0}" -e RELAY_PERSIST="${RELAY_PERSIST:-0}" -e RELAY_GPU="${RELAY_GPU:-0}" --platform linux/amd64 -v "$PWD:/project" -w /project local/layerlab-sdk:0.5.4 python3 package.py
