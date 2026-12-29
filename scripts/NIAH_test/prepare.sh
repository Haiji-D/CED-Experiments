#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"

ENV_NAME=deepseek_niah
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017"
export CUDA_VISIBLE_DEVICES=0,1,2,3
export TP=4
export CKPT="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017-TP$TP"
export OUTPUT=32
# Exact input tokens including chat framing. Reserve OUTPUT at the 1M ceiling.
export LENGTHS="1024 4096 8192 16384 32768 65536 131072 262144 524288 $((1048576-OUTPUT))"
export DEPTHS="10 50 90"
export TRIALS=2 SEED=2026 RESOLUTION=1024
export PYTHONUNBUFFERED=1 PYTORCH_ALLOC_CONF=expandable_segments:True
LOG_ROOT="$PROJECT/logs/NIAH_test"


if [[ ${1:-} != --worker ]]; then
    mkdir -p "$LOG_ROOT"
    log="$LOG_ROOT/prepare-$(date +%Y%m%d-%H%M%S).log"
    nohup bash "$PROJECT/scripts/NIAH_test/prepare.sh" --worker > "$log" 2>&1 < /dev/null &
    echo "PID $!   tail -f '$log'"
    exit 0
fi
exec 9>"$LOG_ROOT/prepare.lock"
flock -n 9 || exit 1
trap 'echo "Preparation exit status $?"' EXIT
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
if [[ ! -x "$CONDA_ROOT/envs/$ENV_NAME/bin/python" ]]; then
    conda create -y --override-channels -c conda-forge -p "$CONDA_ROOT/envs/$ENV_NAME" python=3.11 pip
fi
conda activate "$ENV_NAME"
if [[ ! -x "$CONDA_PREFIX/bin/nvcc" ]]; then
    conda install -y --override-channels -c nvidia -c conda-forge cuda-toolkit=12.8
fi
if ! command -v nvcc >/dev/null; then export PATH="/usr/local/cuda/bin:$PATH"; fi
export CUDA_HOME
CUDA_HOME=$(dirname "$(dirname "$(command -v nvcc)")")
nvcc --version
if [[ ! -f "$CONDA_PREFIX/.niah-deps-v1" ]]; then
    python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
    python -m pip install -r "$MODEL/inference/requirements.txt" 'transformers==4.57.6' 'torch==2.10.0'
fi
python -m pip check
touch "$CONDA_PREFIX/.niah-deps-v1"
echo "PREPARATION_COMPLETE"
