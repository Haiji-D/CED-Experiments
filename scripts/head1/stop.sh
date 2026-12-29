#!/usr/bin/env bash
set -eo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.."
mkdir -p logs/head1/head1_16k_9h
log=$(mktemp logs/head1/head1_16k_9h/stop-XXXX.log)
nohup ../miniconda3/envs/deepseek_niah/bin/python -u src/head1/stop_night.py >"$log" 2>&1 </dev/null &
pid=$!
echo "stop PID $pid  log $log"
rc=0
wait "$pid" || rc=$?
cat "$log"
exit "$rc"
