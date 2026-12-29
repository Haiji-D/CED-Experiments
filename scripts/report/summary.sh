#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export REPORT_DATA=exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75
export REPORT_TOKENIZER=LLM/DeepSeek-V4.1-Flash-1017-TP4/tokenizer.json
export REPORT_TOOLS="$PWD/exp/report/tools"
export REPORT_FONT="$REPORT_TOOLS/NotoSansCJKsc-Regular.otf"
export REPORT_FIG=_idea_discussion/figures/ced16k
export REPORT_MD="_idea_discussion/36. CED 四维实验结果与分析.md"
export REPORT_TABLE=exp/report/ced16k
export REPORT_SEED=2026 REPORT_DRAWS=2000
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p logs/report "$REPORT_FIG" "$REPORT_TABLE"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "logs/report/$(date +%Y%m%d-%H%M%S)-summary-XXXX.log")
    nohup setsid bash "$PWD/scripts/report/summary.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
exec 8>logs/report/summary.lock
flock -n 8 || exit 1
trap 'status=$?; echo "$(date -u) exit status $status"' EXIT
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export PYTHONPATH="$REPORT_TOOLS:${PYTHONPATH:-}"
python -u src/report/summary.py
python -u src/report/package.py
