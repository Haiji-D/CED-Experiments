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
export WIDTHS="1 8 32 64" FIXED_N=64 FIXED_NEW=64
# Pilot only. MAX_NEW counts both thinking and answer tokens.
export SAMPLE_N=128 MAX_NEW=8192 CTX=16384 EFFORT=75 SEED=1017
export GPU_MEM=0.88 BATCH_TOKENS=4096 OFFLOAD=1 EAGER=0
export LOG_DIR="$PROJECT/logs/bench36"
mkdir -p "$LOG_DIR"
case "${1:-run}" in
    run|quick|check)
        export MODE="${1:-run}"
        log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-$MODE-XXXX.log")
        export OUT="$PROJECT/exp/bench36/speed/$(basename "$log" .log)"
        mkdir -p "$OUT"
        nohup setsid bash "$PROJECT/scripts/bench36/speed.sh" --worker >"$log" 2>&1 </dev/null &
        echo "PID $!    tail -f '$log'"
        echo "Summary    $OUT/summary.json"
        exit 0 ;;
    --worker) ;;
    *) echo "Usage: bash scripts/bench36/speed.sh [run|quick|check]"; exit 2 ;;
esac
trap 'rc=$?; echo "$(date -u) speed pilot exit status $rc"' EXIT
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
export PYTHONPATH="$MODEL/encoding"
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
python -B src/bench36/speed.py
