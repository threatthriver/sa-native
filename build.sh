#!/bin/zsh
# Builds SA Native.app with only the Apple Command Line Tools (clang + system frameworks).
set -euo pipefail
cd "${0:A:h}"
mkdir -p build/SANative.app/Contents/MacOS
clang++ -std=c++17 -O2 -Wall -fobjc-arc \
  src/main.mm src/world.cpp src/formats.cpp src/collision.cpp src/player.cpp src/atmosphere.cpp src/anim.cpp src/population.cpp src/vehicle.cpp src/paths.cpp src/traffic.cpp src/audio.cpp src/pednav.cpp \
  -framework Cocoa -framework Metal -framework MetalKit -framework QuartzCore \
  -framework ImageIO -framework CoreGraphics -framework AudioToolbox -framework CoreAudio \
  -o build/SANative.app/Contents/MacOS/SANative
cat > build/SANative.app/Contents/Info.plist <<'PLIST'
<?xml version="1.0" encoding="UTF-8"?>
<!DOCTYPE plist PUBLIC "-//Apple//DTD PLIST 1.0//EN" "http://www.apple.com/DTDs/PropertyList-1.0.dtd">
<plist version="1.0"><dict>
  <key>CFBundleExecutable</key><string>SANative</string>
  <key>CFBundleIdentifier</key><string>local.sanative</string>
  <key>CFBundleName</key><string>SA Native</string>
  <key>CFBundlePackageType</key><string>APPL</string>
  <key>CFBundleShortVersionString</key><string>0.1</string>
  <key>LSMinimumSystemVersion</key><string>13.0</string>
  <key>NSHighResolutionCapable</key><true/>
  <key>NSPrincipalClass</key><string>NSApplication</string>
</dict></plist>
PLIST
codesign --force --sign - build/SANative.app >/dev/null 2>&1 || true
echo "built build/SANative.app"
