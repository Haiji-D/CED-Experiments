#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
PROJECT="$PWD"
ENV_NAME=deepseek_niah
RUN_NAME=pg19_reselect_v1
export TP=4 CUDA_VISIBLE_DEVICES=0,1,2,3
export MODEL="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017" CKPT="$PROJECT/LLM/DeepSeek-V4.1-Flash-1017-TP4"
export TEXT_DIR="$PROJECT/exp/report/ced_domains/portable"
export RESULT_DIR="$PROJECT/exp/overnight/$RUN_NAME"
export LENGTHS="2048 8192 16384" TARGETS=512 SEGMENTS=6 WIKI_ARTICLES=40 SEED=1017
export CONDITIONS="clean reuse21 no_far matched no_global no_local"
export BLOCK=32 BOOTSTRAPS=2000 MAX_RESTARTS=2 REPORT_EVERY=30
export REPORT_FONT="$PROJECT/exp/report/tools/NotoSansCJKsc-Regular.otf"
LOG_DIR="$PROJECT/logs/overnight/$RUN_NAME"
mkdir -p "$LOG_DIR" "$RESULT_DIR"
case "${1:-run}" in
    stop) touch "$RESULT_DIR/STOP"; echo "Stop requested after current forward"; exit 0 ;;
    status) cat "$RESULT_DIR/status.json" 2>/dev/null || echo "No status yet"; exit 0 ;;
    --worker) ;;
    run|resume|prepare|analyze|test)
        mode=${1:-run}
        log=$(mktemp "$LOG_DIR/$(date +%Y%m%d-%H%M%S)-$mode-XXXX.log")
        nohup setsid bash "$PROJECT/scripts/overnight/run.sh" --worker "$mode" >"$log" 2>&1 </dev/null &
        echo "PID $!    tail -f '$log'"
        exit 0 ;;
    *) echo "Use run, prepare, test, status, analyze, stop or resume"; exit 2 ;;
esac
mode=$2
exec 8>"$LOG_DIR/run.lock"
flock -n 8 || { echo "Already running $RUN_NAME"; exit 1; }
trap 'rc=$?; echo "$(date -u) exit status $rc"' EXIT
CONDA_ROOT="$(dirname "$PROJECT")/miniconda3"
source "$CONDA_ROOT/etc/profile.d/conda.sh"
__conda_exe() ( "$CONDA_ROOT/bin/python" -m conda "$@" )
export CONDA_ENVS_PATH="$CONDA_ROOT/envs"
conda activate "$ENV_NAME"
set -u
export CUDA_HOME="$CONDA_PREFIX" PATH="$CONDA_PREFIX/bin:$PATH"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export TILELANG_CACHE_DIR="$LOG_DIR/tilelang-cache" PYTORCH_ALLOC_CONF=expandable_segments:True
export PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONPATH="$PROJECT/src/layer1:${PYTHONPATH:-}" MPLBACKEND=Agg
export FONTCONFIG_FILE="$CONDA_PREFIX/etc/fonts/fonts.conf"
echo "$(date -u) $mode $RESULT_DIR"
if [[ $mode == analyze ]]; then python src/overnight/analyze.py; exit 0; fi
if [[ $mode == resume ]]; then rm -f "$RESULT_DIR/STOP"; fi
python src/overnight/prepare.py
if [[ $mode == prepare ]]; then exit 0; fi
python src/overnight/measure.py test
if [[ $mode == test ]]; then python src/overnight/selftest.py; exit 0; fi
if [[ -f "$RESULT_DIR/STOP" ]]; then echo "STOP exists. Use resume."; exit 1; fi
mkdir -p logs/head1/head1_16k_val
exec 9>logs/head1/head1_16k_val/run.lock
flock -n 9 || { echo "Another experiment holds the GPU lock"; exit 1; }
nvidia-smi
python -m torch.distributed.run --standalone --max-restarts="$MAX_RESTARTS" --nproc-per-node="$TP" src/overnight/measure.py run
exec 9>&-
if [[ -f "$RESULT_DIR/STOP" ]]; then echo "OVERNIGHT_STOPPED"; exit 0; fi
python src/overnight/analyze.py
echo "OVERNIGHT_FINISHED $RESULT_DIR"
