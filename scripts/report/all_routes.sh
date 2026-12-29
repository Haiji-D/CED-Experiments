#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export REPORT_FONT="$PWD/exp/report/tools/NotoSansCJKsc-Regular.otf"
export PROFILE=exp/head2/head2_16k_full/test_routes.csv
export TURNOVER=exp/layer2/route_preview_16k/summary.json
export DEST=_idea_discussion/figures/ced16k_talk/all_routes.png
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p logs/report "$(dirname "$DEST")"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "logs/report/$(date +%Y%m%d-%H%M%S)-all-routes-XXXX.log")
    nohup setsid bash "$PWD/scripts/report/all_routes.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
python -u src/report/all_routes.py
