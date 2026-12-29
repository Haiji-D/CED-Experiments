#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export REPORT_FONT="$PWD/exp/report/tools/NotoSansCJKsc-Regular.otf"
export LAYER_RUN=exp/layer1/layer1_16k
export OUT_CSV=exp/report/ced16k/double_matched_margin.csv
export DEST=_idea_discussion/figures/ced16k/double_matched_margin.png
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p logs/report "$(dirname "$OUT_CSV")" "$(dirname "$DEST")"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "logs/report/$(date +%Y%m%d-%H%M%S)-ced-matched-XXXX.log")
    nohup setsid bash "$PWD/scripts/report/ced_matched.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
python -u src/report/ced_matched.py
