#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export DATA_DIR="$PWD/exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75"
export HEAD_RUN="$PWD/exp/head2/head2_16k_full"
export RESULT_DIR="$PWD/exp/layer2/route_preview_16k"
export SEED=2026 BOOTSTRAPS=2000
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG_DIR="$PWD/logs/layer2"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-preview-XXXX.log")
    nohup setsid bash "$PWD/scripts/layer2/route_preview.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
exec 8>"$LOG_DIR/preview.lock"
flock -n 8 || { echo 'Already running'; exit 1; }
trap 'status=$?; echo "$(date -u) exit status $status"' EXIT
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export PYTHONPATH="$PWD/src/layer1:${PYTHONPATH:-}" PYTHONDONTWRITEBYTECODE=1
python -u src/layer2/route_preview.py
