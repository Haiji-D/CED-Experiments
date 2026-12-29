#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export DATA_ROOT="$PWD/exp/report/ced_domains"
export MODEL="$PWD/LLM/DeepSeek-V4.1-Flash-1017"
export TOKENIZER="$PWD/LLM/DeepSeek-V4.1-Flash-1017-TP4/tokenizer.json"
export AUDIT_NAMES='gsm8k math500 humaneval csqa mmlu trivia wiki103 hotpot pg19 longbench2 longmem'
export EFFORT=75 CPU_WORKERS=3
export REPORT_FONT="$PWD/exp/report/tools/NotoSansCJKsc-Regular.otf" LENGTH_PLOT="$PWD/_idea_discussion/figures/ced_domains/lengths.png" MPLBACKEND=Agg
export TOKENIZERS_PARALLELISM=false PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
# The default audit uses only local files. To stage public data on the connected host use --prepare.
STAGING_PYTHON=/usr/bin/python
mkdir -p logs/report
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "logs/report/$(date +%Y%m%d-%H%M%S)-lengths-XXXX.log")
    nohup setsid bash "$PWD/scripts/report/domain_lengths.sh" --worker "$@" >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
if [[ ${2:-} == --refresh-long ]]; then export AUDIT_NAMES="longmem longbench2"; fi
if [[ ${2:-} == --prepare ]]; then
    "$STAGING_PYTHON" -u src/report/prepare_domains.py
fi
python -u src/report/domain_lengths.py
python -u src/report/domain_plot.py
