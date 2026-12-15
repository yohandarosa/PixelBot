#!/bin/bash
# Exercise the UI controller and stream decoder without sending device input.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p .local
.local/laya-env/bin/python -m unittest discover -s tests
flags=(-module-cache-path .local/modules -swift-version 6 -parse-as-library)
swiftc "${flags[@]}" App/MJPEG.swift App/LiveAPI.swift App/Run.swift tests/RunCheck.swift -o .local/RunCheck
.local/RunCheck
swiftc "${flags[@]}" App/MJPEG.swift Tools/StreamReport.swift tests/MJPEGCheck.swift -o .local/MJPEGCheck
.local/MJPEGCheck
