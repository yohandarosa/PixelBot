#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")/.."
runner=.local/laya-env
revision=39f7c6f02f4caabfbac527354725ad28f5e07d2b
mkdir -p .local
if [[ ! -x "$runner/bin/python" ]]; then
    uv venv --python 3.12 "$runner"
fi
uv pip install --python "$runner/bin/python" 'laya==0.3.22' huggingface_hub torch safetensors Pillow==13.0.0 numpy
if [[ ! -f ".local/laya-2048/.ready-$revision" ]]; then
    "$runner/bin/hf" download linpanda/laya-2048 --revision "$revision" --local-dir .local/laya-2048
    touch ".local/laya-2048/.ready-$revision"
fi
export HF_HUB_OFFLINE=1
exec "$runner/bin/python" -m pilot.laya_probe "$@"
