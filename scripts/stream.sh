#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local
if [[ "${1:-}" == "--mirror" ]]; then
    exec iproxy -s 127.0.0.1 9100:9100
fi
swiftc -module-cache-path "$PWD/.local/modules" -O -swift-version 6 -parse-as-library App/MJPEG.swift Tools/StreamReport.swift Tools/StreamProbe.swift -o .local/StreamProbe
source scripts/usb.sh
forward_port 9100
if [[ "${1:-}" == "--compare" ]]; then
    forward_port 8100
    .local/laya-env/bin/python -m pilot.stream_benchmark
else
    .local/StreamProbe | tee .local/stream-report.json
fi
