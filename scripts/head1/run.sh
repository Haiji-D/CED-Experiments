#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"
ENV_NAME=deepseek_niah

RUN_NAME=head1_16k_val
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017"
export CUDA_VISIBLE_DEVICES=0,1,2,3 TP=4
export CKPT="$MODEL-TP$TP"
export LENGTH=16384 SPLIT=val
export SMOKE_PER_TASK=2 SAVE_EVERY=8 MAX_AV_ERROR=0.05
MAX_RESTARTS=1
export DATA_DIR="$PROJECT/exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75"
export RESULT_DIR="$PROJECT/exp/head1/$RUN_NAME"
LOG_DIR="$PROJECT/logs/head1/$RUN_NAME"
if [[ ${1:-} != --worker ]]; then
    case ${1:-run} in
        run|prepare|analyze) mode=${1:-run} ;;
        *) echo "Usage: bash scripts/head1/run.sh [run|prepare|analyze]" >&2; exit 2 ;;
    esac
    mkdir -p "$LOG_DIR"
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-$mode-XXXX.log")
    nohup bash "$PROJECT/scripts/head1/run.sh" --worker "$mode" >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi

mode=$2
mkdir -p "$LOG_DIR" "$RESULT_DIR"
exec 9>"$LOG_DIR/run.lock"
flock -n 9 || { echo "Already running: $RUN_NAME"; exit 1; }
trap 'status=$?; echo "$(date -u) exit status $status"' EXIT
source "$CONDA_ROOT/etc/profile.d/conda.sh"
# This shared Conda installation is mounted at different prefixes on the two nodes.
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX" PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TILELANG_CACHE_DIR="$LOG_DIR/tilelang-cache" MPLCONFIGDIR="$LOG_DIR/mpl-cache"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
echo "$(date -u) mode=$mode dataset=$DATA_DIR results=$RESULT_DIR"
export PYTHONPATH="$PROJECT/src/layer1:${PYTHONPATH:-}"
python src/head1/profile_heads.py prepare
if [[ $mode == prepare ]]; then exit 0; fi
if [[ $mode == run ]]; then
    nvidia-smi
    python -m torch.distributed.run --standalone --max-restarts="$MAX_RESTARTS" --nproc-per-node="$TP" src/head1/profile_heads.py run
fi
python src/head1/profile_heads.py analyze
echo "HEAD1_COMPLETE $RESULT_DIR"
