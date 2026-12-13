#!/bin/bash
set -eu
cd "$(dirname "$0")"
app=build/Relay.app/Contents
mkdir -p "$app"/{Resources,MacOS}
cc -O2 worker.c -o "$app/Resources/worker"
clang++ -O3 -std=c++17 -fobjc-arc -c garlic/metal.mm -o build/metal.o
cc -O3 -DRELAY_METAL -fblocks -c garlic/prefix.c -o build/prefix.o
cc -O2 -c net.c -o build/net.o
cc -O3 -c garlic/tokenizer.c -o build/tokenizer.o
swiftc -O -module-cache-path "$PWD/build/cache" -import-objc-header net.h *.swift build/net.o build/prefix.o build/tokenizer.o build/metal.o -framework Metal -lc++ -o "$app/MacOS/Relay"
cp garlic/tokenizer.bin prefix.bin golden.json "$app/Resources/"
mkdir -p "$app/Resources/converter/headers"
cp garlic/{convert.py,original.idx,quant.c} "$app/Resources/converter/"
cp -R garlic/hui garlic/huihui.py "$app/Resources/converter/"
cp garlic/headers/*.json "$app/Resources/converter/headers/"
cat > "$app/Info.plist" <<'PLIST'
<plist version="1.0"><dict>
<key>CFBundleIdentifier</key><string>local.layerlab.relay</string>
<key>CFBundleExecutable</key><string>Relay</string>
<key>CFBundlePackageType</key><string>APPL</string>
<key>CFBundleName</key><string>Relay</string>
<key>CFBundleVersion</key><string>1</string>
<key>NSLocalNetworkUsageDescription</key><string>Find and connect to your private PS4 layer worker.</string>
</dict></plist>
PLIST
codesign --force --deep -s - build/Relay.app
codesign --verify --deep --strict build/Relay.app
"$app/MacOS/Relay" --test
