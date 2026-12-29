#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
ENV_NAME=ced_vllm035
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017"
export DATA="$PROJECT/exp/bench36/data"
export CUDA_VISIBLE_DEVICES=0,1,2,3 TP=4
# GPFS: force vLLM page-cache prefetch. "auto" restores filesystem detection.
export SAFETENSORS_LOAD_STRATEGY="${SAFETENSORS_LOAD_STRATEGY:-prefetch}"
export PREFETCH_THREADS="${PREFETCH_THREADS:-8}" PREFETCH_BLOCK_MIB="${PREFETCH_BLOCK_MIB:-16}"
# One resident TP4 instance. Change RUN_ID if changing settings.
RUN_ID=ced_layers_v1
export CONFIGS="E20_D20 E5_D20 E10_D20 E15_D20 E20_D10 E20_D15 E20_D5"
# Pilot also measures E20/D20 throughput. Set WIDTHS="" to skip the sweep.
export WIDTHS="1 8 32 64" FIXED_N=64 FIXED_NEW=64
export PILOT_N=32 PROBE_TOKENS=4 E20_MAX_GAP=0.03
export MAX_NEW=8192 CTX=16384 EFFORT=75 SEED=1017
export CONCURRENCY=64 CHUNK=128 BATCH_TOKENS=4096 OFFLOAD=1 GPU_MEM=0.88
export LOG_DIR="$PROJECT/logs/bench36"
mkdir -p "$LOG_DIR"
if [[ ${1:-pilot} != --worker ]]; then
    export MODE="${1:-pilot}"
    case "$MODE" in
        check|smoke|pilot|full) ;;
        *) echo "Usage: bash scripts/bench36/layers.sh [check|smoke|pilot|full] [status|stop|resume]"; exit 2 ;;
    esac
    export OUT="$PROJECT/exp/bench36/layers/$RUN_ID/$MODE"
    mkdir -p "$OUT"
    case "${2:-start}" in
        status)
            if [[ -f "$OUT/summary.csv" ]]; then
                cat "$OUT/summary.csv"
            elif [[ -f "$OUT/validation.json" ]]; then
                head -c 90 "$OUT/validation.json"
                echo
            fi
            echo "$OUT"; exit 0 ;;
        stop) touch "$OUT/STOP"; echo "Stop requested for $MODE"; exit 0 ;;
        resume) rm -f "$OUT/STOP" ;;
        start) ;;
        *) echo "Unknown action"; exit 2 ;;
    esac
    log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-layers-$MODE-XXXX.log")
    nohup setsid bash "$PROJECT/scripts/bench36/layers.sh" --worker >"$log" 2>&1 </dev/null &
    echo "PID $!    tail -f '$log'"
    echo "Results   $OUT"
    exit 0
fi
exec 8>"$OUT/run.lock"
flock -n 8 || { echo "This run is already active"; exit 1; }
trap 'rc=$?; echo "$(date -u) CED $MODE exit status $rc"' EXIT
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"
export HOME="$PROJECT/exp/bench36/runtime" TMPDIR="$LOG_DIR/tmp"
export XDG_CACHE_HOME="$HOME/.cache" XDG_CONFIG_HOME="$HOME/.config"
mkdir -p "$TMPDIR" "$HOME" "$XDG_CACHE_HOME" "$XDG_CONFIG_HOME"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PROJECT/src/bench36:$MODEL/encoding"
export CUDA_HOME="$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cu13"
export PATH="$CONDA_PREFIX/bin:$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib:$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
export LIBRARY_PATH="$CUDA_HOME/lib:${LIBRARY_PATH:-}"
export HF_HOME="$XDG_CACHE_HOME/huggingface" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1 HF_HUB_DISABLE_TELEMETRY=1 FLASHINFER_NO_DOWNLOAD=1
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn VLLM_ENGINE_READY_TIMEOUT_S=3600
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TRITON_CACHE_DIR="$XDG_CACHE_HOME/triton" TORCHINDUCTOR_CACHE_DIR="$XDG_CACHE_HOME/inductor"
export TILELANG_CACHE_DIR="$XDG_CACHE_HOME/tilelang" CUDA_CACHE_PATH="$XDG_CACHE_HOME/cuda"
export VLLM_CACHE_ROOT="$XDG_CACHE_HOME/vllm" DG_JIT_CACHE_DIR="$XDG_CACHE_HOME/deepgemm"
echo "MODE=$MODE OUT=$OUT ENV=$CONDA_PREFIX"
if [[ "$MODE" != check ]]; then
    mkdir -p logs/head1/head1_16k_val
    exec 9>logs/head1/head1_16k_val/run.lock
    flock -n 9 || { echo 'Another experiment holds the GPU lock'; exit 1; }
    nvidia-smi
    nvcc --version
    echo "Max locked memory (KiB) $(ulimit -l)"
fi
if [[ $MODE == check ]]; then
    python -B -m unittest discover -s src/bench36 -p 'test_*.py' -v
fi
python -B src/bench36/layers.py
