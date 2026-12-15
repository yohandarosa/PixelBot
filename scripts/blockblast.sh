#!/bin/bash
# Keep third-party code and model weights outside the tracked project.
set -euo pipefail
cd "$(dirname "$0")/.."
revision=b8f710d319d6f2065feb52ccaeca97d90bcbf9f0
repo=.local/blockblast
python=.local/laya-env/bin/python
[[ -x "$python" ]] || ./scripts/laya.sh
if [[ ! -d "$repo/.git" ]]; then
    git init -q "$repo"
    git -C "$repo" fetch --depth 1 https://github.com/Botkraker/block-blast-AI.git "$revision"
    git -C "$repo" checkout --detach FETCH_HEAD
fi
[[ "$(git -C "$repo" rev-parse HEAD)" == "$revision" ]] || { echo "Unexpected Block Blast revision"; exit 1; }
git -C "$repo" diff --quiet HEAD -- src || { echo "Modified Block Blast sources"; exit 1; }
uv pip install --python "$python" --target .local/block-libs --no-deps \
    stable-baselines3==2.8.0 sb3-contrib==2.8.0 gymnasium==1.2.3 cloudpickle==3.1.3 farama-notifications==0.0.6
uv pip install --python "$python" --target .local/block-libs matplotlib==3.10.8 pandas==2.3.3
"$python" -m pilot.block_policy
