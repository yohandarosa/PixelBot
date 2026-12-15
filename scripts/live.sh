#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local
case "${1:---blockblast}" in
    --laya|--blockblast) ;;
    --pixelnet)
        if [[ ! -d .local/pixelnet/run/PixelNet.mlpackage ]]; then
            echo "Train and export PixelNet first. See docs/PIXELNET.md." >&2
            exit 1
        fi
        export PYTHONPATH=".local/pixelnet/coreml${PYTHONPATH:+:$PYTHONPATH}"
        ;;
    *) echo "Usage: $0 [--blockblast|--laya|--pixelnet]" >&2; exit 2 ;;
esac
python=".local/laya-env/bin/python"
if [[ ! -x .local/tile-ocr || scripts/TileOCR.swift -nt .local/tile-ocr ]]; then
    swiftc -O scripts/TileOCR.swift -o .local/tile-ocr || rm -f .local/tile-ocr
fi
if [[ ! -x "$python" || ! -d .local/laya-2048 ]]; then
    ./scripts/laya.sh
fi
if ! "$python" -c 'from PIL import Image' 2>/dev/null; then
    uv pip install --python "$python" 'pillow==13.0.0'
fi
if [[ "${1:---blockblast}" == --blockblast ]] && [[ ! -f .local/blockblast/models/ppo_safe/final.zip || ! -d .local/block-libs ]]; then
    ./scripts/blockblast.sh
fi
echo "Building PixelBot…"
xcodebuild -quiet -project PixelBot.xcodeproj -scheme PixelBot \
    -destination 'platform=macOS,arch=arm64' -configuration Debug \
    -derivedDataPath "$PWD/.local/LiveBuild" CODE_SIGN_IDENTITY=- build
source scripts/usb.sh
forward_port 8100
forward_port 9100
export HF_HUB_OFFLINE=1
"$python" -m pilot.live "$PWD/.local/LiveBuild/Build/Products/Debug/PixelBot.app" "${1:---blockblast}"
