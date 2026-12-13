#!/bin/bash
set -eu
cd "$(dirname "$0")"
if [[ $# -eq 0 ]]; then
    mkdir -p build
    cc -std=c11 -O2 -Wall -Wextra -Werror worker.c -lm -o build/worker
fi
exec python3 launch.py "$@"
