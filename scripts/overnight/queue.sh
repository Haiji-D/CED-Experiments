#!/usr/bin/env bash
# One foreground worker per TP4 stage under a single background supervisor.
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
FIRST=scripts/overnight/run.sh
SECOND=scripts/longthink/run.sh
LOG=logs/overnight/queue
FIRST_NAME=pg19_reselect_v1
mkdir -p "$LOG"
case "${1:-run}" in
    status)
        cat "$LOG/state" 2>/dev/null || true
        bash "$FIRST" status
        if [[ -f "$SECOND" ]]; then bash "$SECOND" status; fi
        exit 0 ;;
    stop)
        touch "$LOG/STOP"
        bash "$FIRST" stop
        if [[ -f "$SECOND" ]]; then bash "$SECOND" stop; fi
        exit 0 ;;
    run|resume)
        out=$(mktemp "$LOG/$(date +%Y%m%d-%H%M%S)-XXXX.log")
        nohup setsid bash "$PWD/scripts/overnight/queue.sh" --worker "${1:-run}" >"$out" 2>&1 </dev/null &
        echo "PID $!    tail -f '$PWD/$out'"
        exit 0 ;;
    --worker) ;;
    *) echo "Use run, status, stop or resume"; exit 2 ;;
esac
exec 7>"$LOG/lock"
flock -n 7 || { echo 'Queue already running'; exit 1; }
state() { echo "$(date -u) $*" | tee "$LOG/state"; }
if [[ $2 == resume ]]; then rm -f "$LOG/STOP"; fi
stopped() { if [[ -f "$LOG/STOP" ]]; then state QUEUE_STOPPED; exit 0; fi; }
stopped
# If the original first-stage launcher was already started, wait for its run lock.
base=logs/overnight/$FIRST_NAME
mkdir -p "$base"
exec 6>"$base/run.lock"
if ! flock -n 6; then
    state WAITING_FOR_ACTIVE_FIRST
    flock 6
fi
exec 6>&-
stopped
if [[ $2 != resume && -e exp/overnight/$FIRST_NAME/STOP ]]; then state 'First stage paused. Use resume.'; exit 1; fi
state STAGE_1_PG19
first=0
bash "$FIRST" --worker "$2" || first=$?
stopped
if [[ -e exp/overnight/$FIRST_NAME/STOP ]]; then state QUEUE_STOPPED; exit 0; fi
if ((first)); then state "STAGE_1_FAILED rc=$first. Continuing independent stage 2."; fi
state STAGE_2_LONGBENCH
second=0
bash "$SECOND" --worker "$2" || second=$?
stopped
if ((first || second)); then state "QUEUE_ERRORS first=$first second=$second"; exit 1; fi
state QUEUE_FINISHED
