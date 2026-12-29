#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"
ENV_NAME=deepseek_niah
RUN_NAME=poskv_16k
export DISTANCES="64 128 256 512 1024 2048 4096"
export INTERVENTIONS="enc_no_local enc_no_global dec_no_global dec_no_local enc_no_local_dec_no_global"
export SEED=2026 RIDGES="0.01 0.1 1.0" BOOTSTRAPS=1000 PROBE_THREADS=6 PROBE_LAYER_BLOCK=4
export MAX_AV_ERROR=0.05
export CUDA_VISIBLE_DEVICES=0,1,2,3 TP=4 LENGTH=16384
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017"
export CKPT="$MODEL-TP$TP"
export DATA_DIR="$PROJECT/exp/layer1/data-16384-2026-720-240-240-0.5-0.25_0.75"
export RESULT_DIR="$PROJECT/exp/poskv/$RUN_NAME"
export LAYER_REF="$PROJECT/exp/layer1/layer1_16k/analysis/lens.npz"
MAX_RESTARTS=2
LOG_DIR="$PROJECT/logs/poskv/$RUN_NAME"
STOP="$RESULT_DIR/STOP"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
if [[ ${1:-} == stop ]]; then
    touch "$STOP"
    echo "Stop requested. Check the GPU log for POSKV_STOPPED."
    exit 0
fi
if [[ ${1:-} != --worker ]]; then
    mode=${1:-run}
    case "$mode" in
        run|resume|prepare|analyze|test) ;;
        *) echo "Use run, resume, prepare, analyze, test, or stop"; exit 2 ;;
    esac
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-$mode-XXXX.log")
    nohup setsid bash "$PROJECT/scripts/poskv/run.sh" --worker "$mode" >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    exit 0
fi
mode=$2
if [[ $mode != test ]]; then
    exec 8>"$LOG_DIR/run.lock"
    flock -n 8 || { echo "Already running $RUN_NAME"; exit 1; }
fi
trap 'status=$?; echo "$(date -u) exit status $status"' EXIT
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX" PATH="$CONDA_PREFIX/bin:$PATH"
export FONTCONFIG_FILE="$CONDA_PREFIX/etc/fonts/fonts.conf"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TILELANG_CACHE_DIR="$LOG_DIR/tilelang-cache"
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PROJECT/src/layer1:${PYTHONPATH:-}"
echo "$(date -u) mode=$mode results=$RESULT_DIR"
if [[ $mode == test ]]; then python src/poskv/selftest.py; exit 0; fi
if [[ $mode != analyze ]]; then
    if [[ $mode == resume ]]; then rm -f "$STOP"; fi
    if [[ -f $STOP ]]; then echo "STOP exists. Use resume."; exit 1; fi
    python src/poskv/runner.py prepare
    if [[ $mode == prepare ]]; then exit 0; fi
    nvidia-smi
    mkdir -p logs/head1/head1_16k_val
    exec 9>logs/head1/head1_16k_val/run.lock
    flock -n 9 || { echo "Another experiment holds the GPU lock"; exit 1; }
    python -m torch.distributed.run --standalone --max-restarts="$MAX_RESTARTS" --nproc-per-node="$TP" src/poskv/runner.py run
    exec 9>&-
    if [[ -f $STOP ]]; then echo "POSKV_STOPPED"; exit 0; fi
fi
export OMP_NUM_THREADS="$PROBE_THREADS" OPENBLAS_NUM_THREADS="$PROBE_THREADS" MKL_NUM_THREADS="$PROBE_THREADS"
python src/poskv/analyze.py
echo "POSKV_FINISHED $RESULT_DIR"
