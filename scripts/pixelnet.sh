#!/bin/bash
# Keep the optional Core ML converter isolated from the existing agents.
set -euo pipefail
cd "$(dirname "$0")/.."
python=.local/laya-env/bin/python
root=.local/pixelnet
mkdir -p "$root"
[[ -x "$python" && -d .local/laya-2048 ]] || ./scripts/laya.sh
export HF_HUB_OFFLINE=1
export PYTHONPATH="$root/coreml${PYTHONPATH:+:$PYTHONPATH}"
case "${1:-}" in
    generate|train|evaluate|replay|compare|export|blocks) task="$1"; shift ;;
    *) echo "Usage: $0 generate|train|evaluate|replay|compare|export|blocks [options]" >&2; exit 2 ;;
esac
if [[ ( "$task" == export || "$task" == blocks ) && ! -d "$root/coreml/coremltools" ]]; then
    uv pip install --python "$python" --target "$root/coreml" --no-deps \
        coremltools==9.0 protobuf==7.37.0 attrs cattrs pyaml pyyaml packaging tqdm
fi
exec "$python" -m "pixelnet.$task" "$@"
