#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
case "${1:---all}" in
    --laya|--all) ;;
    *) echo "Usage: $0 [--laya|--all]" >&2; exit 2 ;;
esac
mkdir -p .local
if [[ ! -d .local/wda/.git ]]; then
    git init -q .local/wda
    git -C .local/wda fetch --depth 1 https://github.com/appium/WebDriverAgent.git 30aac069ecf7891fe1673482d3e962b181e714b5
    git -C .local/wda checkout --detach FETCH_HEAD
fi
./scripts/laya.sh
if [[ "${1:---all}" == --all ]]; then
    ./scripts/blockblast.sh
fi
.local/laya-env/bin/python -m unittest discover -s tests
