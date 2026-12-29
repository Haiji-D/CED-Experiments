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
export TILELANG_CACHE_DIR="$LOG_ROOT/tilelang-cache"

if [[ ${1:-} != --worker ]]; then
    mkdir -p "$LOG_ROOT"
    export RUN_DIR
    RUN_DIR=$(mktemp -d "$LOG_ROOT/$(date +%Y%m%d-%H%M%S)-XXXX")
    nohup bash "$PROJECT/scripts/NIAH_test/run.sh" --worker > "$RUN_DIR/run.log" 2>&1 < /dev/null &
    echo "PID $!   tail -f '$RUN_DIR/run.log'"
    exit 0
fi
exec 9>"$LOG_ROOT/run.lock"
flock -n 9 || { echo "Another NIAH job is running"; exit 1; }
trap 'echo "Process exit status $?"' EXIT
nvidia-smi
source "$CONDA_ROOT/etc/profile.d/conda.sh"
# conda.sh and bin/conda embed the installation host's absolute prefix.
# Call the module through the base interpreter at this node's mount point.
__conda_exe() (
    "$CONDA_ROOT/bin/python" -m conda "$@"
)
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
if [[ ! -f "$CONDA_ROOT/envs/$ENV_NAME/.niah-deps-v1" ]]; then
    echo "Environment missing. Run scripts/NIAH_test/prepare.sh on the networked node first."
    exit 1
fi
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX"
export PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
nvcc --version
python -c 'import os, torch; print(torch.__version__, torch.version.cuda); assert torch.cuda.device_count() == int(os.environ["TP"]), "visible GPU count differs from TP"'
if [[ ! -d "$CKPT" ]]; then
    echo "Running upstream kernel smoke test before checkpoint conversion"
    python "$MODEL/inference/model.py"
    staging="$CKPT.partial"
    mkdir -p "$staging"
    python "$MODEL/inference/convert.py" --hf-ckpt-path "$MODEL" --tokenizer-path "$MODEL" \
        --save-path "$staging" --model-parallel "$TP" --expert-dtype fp4
    mv -T "$staging" "$CKPT"
fi
for ((rank=0; rank<TP; rank++)); do
    [[ -s "$CKPT/model$rank-mp$TP.safetensors" ]] || { echo "Missing TP shard $rank"; exit 1; }
done
echo "Model=$MODEL TP=$TP lengths=$LENGTHS depths=$DEPTHS trials=$TRIALS output=$OUTPUT"
python src/NIAH_test/sweep.py
