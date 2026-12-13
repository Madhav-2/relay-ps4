#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p build
python3 garlic/benchmark.py "$@" | tee "build/speed-$(date +%Y%m%d-%H%M%S).txt"
