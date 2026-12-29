#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
export DEST="$PWD/_idea_discussion/CED_12项汇报全图"
export REPORT_FONT="$PWD/exp/report/tools/NotoSansCJKsc-Regular.otf"
export FIG_DPI=135 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
mkdir -p logs/report "$DEST"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "logs/report/$(date +%Y%m%d-%H%M%S)-gallery-XXXX.log")
    nohup setsid bash "$PWD/scripts/report/selected_gallery.sh" --worker "${1:-all}" >"$log" 2>&1 </dev/null &
    echo "PID $! $log"
    exit 0
fi
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate deepseek_niah
export PYTHONPATH="$PWD/exp/report/tools:${PYTHONPATH:-}"
python -u src/report/selected_gallery.py "$2"
