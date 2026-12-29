#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
ENV_NAME=deepseek_niah
export REPORT_FONT="$PWD/exp/report/tools/NotoSansCJKsc-Regular.otf"
export REPORT_FIG=_idea_discussion/figures/ced16k_brief
export REPORT_TABLE=exp/report/ced16k
export LAYER_DIR=exp/layer1/layer1_16k
export KV_DIR=exp/poskv/poskv_16k/analysis
export HEAD_DIR=exp/head2/head2_16k_full
export BRIEF_MD="_idea_discussion/CED 四维实验展示短版.md"
export BRIEF_HTML="_idea_discussion/CED 四维实验展示短版.html"
export MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=""
mkdir -p logs/report "$REPORT_FIG"
if [[ ${1:-} != --worker ]]; then
    log=$(mktemp "logs/report/$(date +%Y%m%d-%H%M%S)-brief-XXXX.log")
    nohup setsid bash "$PWD/scripts/report/brief.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
CONDA_ROOT="$(dirname "$PWD")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export PYTHONPATH="$PWD/exp/report/tools:${PYTHONPATH:-}"
python -u src/report/brief.py
python -u src/report/brief_html.py
