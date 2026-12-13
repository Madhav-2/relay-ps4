#!/bin/bash
set -eu
cd "$(dirname "$0")"
export RELAY_GPU=1 RELAY_PERSIST=1 RELAY_SAMPLE=1
ip="${1:-$(ifconfig | awk '/inet (10\.|192\.168\.|172\.(1[6-9]|2[0-9]|3[01])\.)/ {print $2;exit}')}"
if [ -z "$ip" ]; then read -rp "Mac LAN IPv4: " ip; fi
echo "Pairing with $ip"
if ./Native-PS4.command "$ip"; then
    echo "Validated $PWD/Relay-GPU-Sample.pkg"
else
    echo "Trying Docker Desktop"
    docker info >/dev/null || { echo "Start Docker Desktop and retry."; exit 1; }
    ./Build-PS4.command "$ip"
fi
open -R "$PWD/Relay-GPU-Sample.pkg"
