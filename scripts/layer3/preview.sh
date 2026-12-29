#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export DATA_DIR="$PWD/exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75"
export REFERENCE="$PWD/exp/layer1/layer1_16k"
export TOKENIZER="$PWD/LLM/DeepSeek-V4.1-Flash-1017-TP4/tokenizer.json"
export RESULT_DIR="$PWD/exp/layer3/preview_16k"
export SEED=2026 BOOTSTRAPS=2000 TOLERANCE_PP=2
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
LOG_DIR="$PWD/logs/layer3"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-preview-XXXX.log")
    nohup setsid bash "$PWD/scripts/layer3/preview.sh" --worker >"$log" 2>&1 </dev/null &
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
python -u src/layer3/preview.py
