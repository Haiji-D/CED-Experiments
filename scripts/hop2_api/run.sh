#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
: "${CED_API_BASE_URL:?Set CED_API_BASE_URL to a trusted HTTPS endpoint ending in /v1}"
: "${CED_API_KEY:?Set CED_API_KEY}"
export API_MODEL=deepseek-v4-1-flash-1017
export MODEL="$PWD/LLM/DeepSeek-V4.1-Flash-1017"
export DATA_DIR="$PWD/exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75"
export BASELINE="$PWD/exp/layer1/layer1_16k"
export RESULT_DIR="$PWD/exp/hop2_api/1017_16k"
export RPM=96 WORKERS=6 TRIES=5 TIMEOUT=60 TEMPERATURE=0 MAX_TOKENS=1
LOG_DIR="$PWD/logs/hop2_api"
umask 077
mkdir -p "$LOG_DIR" "$RESULT_DIR/records"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-XXXX.log")
    nohup setsid bash "$PWD/scripts/hop2_api/run.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
exec 8>"$LOG_DIR/1017_16k.lock"
flock -n 8 || { echo "Already running"; exit 1; }
trap 'status=$?; echo "$(date -u) exit status $status"' EXIT
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export PYTHONDONTWRITEBYTECODE=1 TOKENIZERS_PARALLELISM=false
python -u src/hop2_api/replay.py
python -u src/hop2_api/report.py
