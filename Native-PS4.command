#!/bin/bash
set -eu
cd "$(dirname "$0")"
export OO_PS4_TOOLCHAIN="${OO_PS4_TOOLCHAIN:-$HOME/OpenOrbis/PS4Toolchain}"
export PS4_CLANG="${PS4_CLANG:-/opt/homebrew/opt/llvm/bin/clang}"
export PS4_LLD="${PS4_LLD:-/opt/homebrew/opt/lld/bin/ld.lld}"
export PS4_FSELF="$OO_PS4_TOOLCHAIN/bin/macos/create-fself-macos"
export PS4_PKGTOOL="$OO_PS4_TOOLCHAIN/bin/macos/PkgTool.Core"
export DOTNET_BUNDLE_EXTRACT_BASE_DIR="$PWD/build/dotnet"
export DOTNET_SYSTEM_GLOBALIZATION_INVARIANT=1
mkdir -p "$DOTNET_BUNDLE_EXTRACT_BASE_DIR"
python3 - "${1:?Pass the Mac private Ethernet IPv4 address}" <<'PY'
from launch import private
from ipaddress import IPv4Address
from pathlib import Path
import sys
Path('peer.h').write_text(f'#define MAC_PEER {int(IPv4Address(private(sys.argv[1])))}u\n')
PY
python3 package.py
