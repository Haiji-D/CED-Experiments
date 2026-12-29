#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"
ENV_NAME=deepseek_niah
RUN_NAME=head2_16k_full
# The first run provides the original validation groups and frozen candidate/control sites.
export SOURCE_DIR="$PROJECT/exp/head2/head2_16k"
export CUDA_VISIBLE_DEVICES=0,1,2,3 TP=4 LENGTH=16384
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017"
export CKPT="$MODEL-TP$TP"
export DATA_DIR="$PROJECT/exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75"
export RESULT_DIR="$PROJECT/exp/head2/$RUN_NAME"
export LAYER_REF="$PROJECT/exp/layer1/layer1_16k/analysis/lens.npz"
export VAL_DOUBLE=60 VAL_GRAPH=160 SINGLE_GROUPS=40 SINGLE_PERIOD=1
export SEED=2026 TOP_K=3 MIN_GROUPS=8 MIN_EFFECT=0.0001 MIN_Z=1.96 MATCH_POOL=3
export MAX_AV_ERROR=0.05 BOOTSTRAPS=2000
MAX_RESTARTS=2
LOG_DIR="$PROJECT/logs/head2/$RUN_NAME"
STOP="$RESULT_DIR/STOP"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
if [[ ${1:-} == stop ]]; then
    touch "$STOP"
    echo "Stop requested. Check the GPU log for STOP_REQUESTED and HEAD2_FINISHED."
    exit 0
fi
if [[ ${1:-} != --worker ]]; then
    mode=${1:-run}
    case "$mode" in
        run|resume|prepare|analyze|test) ;;
        *) echo "Use run, resume, prepare, analyze, test, or stop"; exit 2 ;;
    esac
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-$mode-XXXX.log")
    nohup setsid bash "$PROJECT/scripts/head2/run.sh" --worker "$mode" >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
mode=$2
exec 8>"$LOG_DIR/run.lock"
flock -n 8 || { echo "Already running $RUN_NAME"; exit 1; }
trap 'status=$?; echo "$(date -u) exit status $status"' EXIT
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX" PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TILELANG_CACHE_DIR="$LOG_DIR/tilelang-cache"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PROJECT/src/layer1:${PYTHONPATH:-}"
echo "$(date -u) mode=$mode results=$RESULT_DIR"
if [[ $mode == test ]]; then python src/head2/test_head2.py; exit 0; fi
if [[ $mode == analyze ]]; then python src/head2/main.py analyze; exit 0; fi
if [[ $mode != prepare ]]; then
    nvidia-smi
    if [[ $mode == resume ]]; then rm -f "$STOP"; fi
    if [[ -f $STOP ]]; then echo "STOP exists. Use resume."; exit 1; fi
    # Do not overlap with a legacy run in the same shared checkout.
    mkdir -p logs/head1/head1_16k_val
    exec 9>logs/head1/head1_16k_val/run.lock
    flock -w 30 9 || { echo "Previous Head 1 lock still held"; exit 1; }
fi
python src/head2/main.py prepare
if [[ $mode == prepare ]]; then exit 0; fi
if [[ -f $STOP ]]; then echo "STOP_REQUESTED before launch"; exit 0; fi
python -m torch.distributed.run --standalone --max-restarts="$MAX_RESTARTS" --nproc-per-node="$TP" src/head2/main.py run
python src/head2/main.py analyze
echo "HEAD2_FINISHED $RESULT_DIR"
