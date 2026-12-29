#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
ENV_NAME=deepseek_niah
RUN_NAME=longbench2_multi_think_v1
export TP=4 CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017" CKPT="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017-TP4"
export RESULT_DIR="$PROJECT/exp/longthink/$RUN_NAME"
export DOMAIN_ROOT="$PROJECT/exp/report/ced_domains"
export TASK="Multi-Document QA" MAX_PROMPT=16384 EFFORT=75 MAX_NEW=8192
export MODES="clean reuse_think" STRIDE=128 PING=128 NBOOT=2000 SEED=1017
export REPORT_FONT="$PROJECT/exp/report/tools/NotoSansCJKsc-Regular.otf"
MAX_RESTARTS=2
LOG_DIR="$PROJECT/logs/longthink/$RUN_NAME"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
case "${1:-run}" in
    status) cat "$RESULT_DIR/status.json" 2>/dev/null || echo "LongBench not started yet"; exit 0 ;;
    stop) touch "$RESULT_DIR/STOP"; echo "Requested LongBench stop"; exit 0 ;;
    run|resume|test|prepare|analyze)
        log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-XXXX.log")
        nohup setsid bash "$PROJECT/scripts/longthink/run.sh" --worker "${1:-run}" >"$log" 2>&1 </dev/null &
        echo "PID $!    tail -f '$log'"
        exit 0 ;;
    --worker) ;;
    *) echo "Use run, resume, stop, status, test, prepare or analyze"; exit 2 ;;
esac
mode=$2
exec 8>"$LOG_DIR/run.lock"
flock -n 8 || { echo 'Already running LongBench'; exit 1; }
trap 'rc=$?; echo "$(date -u) longthink exit status $rc"' EXIT
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX" PATH="$CONDA_PREFIX/bin:$PATH" PYTHONDONTWRITEBYTECODE=1
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false PYTHONUNBUFFERED=1
export TILELANG_CACHE_DIR="$LOG_DIR/tilelang-cache" PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg
export PYTHONPATH="$PROJECT/src/layer1:$PROJECT/src/report:$MODEL/encoding:${PYTHONPATH:-}"
export FONTCONFIG_FILE="$CONDA_PREFIX/etc/fonts/fonts.conf"
if [[ $mode == analyze ]]; then python src/longthink/summary_think.py; exit 0; fi
if [[ $mode == resume ]]; then rm -f "$RESULT_DIR/STOP"; fi
python src/longthink/prepare.py
if [[ $mode == prepare ]]; then exit 0; fi
python src/longthink/selftest.py
if [[ $mode == test ]]; then exit 0; fi
if [[ -e "$RESULT_DIR/STOP" ]]; then echo 'STOP exists, use resume'; exit 1; fi
mkdir -p logs/head1/head1_16k_val
exec 9>logs/head1/head1_16k_val/run.lock
flock -n 9 || { echo 'Another experiment holds the GPU lock'; exit 1; }
nvidia-smi
python -m torch.distributed.run --standalone --max-restarts="$MAX_RESTARTS" --nproc-per-node="$TP" src/longthink/runner.py
exec 9>&-
if [[ -e "$RESULT_DIR/STOP" ]]; then echo 'LONGTHINK_STOPPED'; exit 0; fi
python src/longthink/summary_think.py
echo "LONGTHINK_FINISHED $RESULT_DIR"
