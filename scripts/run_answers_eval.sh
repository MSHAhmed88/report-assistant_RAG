#!/usr/bin/env bash
# Asks Qwen the agreed questions and scores the answers. It starts Qwen if it isn't running, and stops it afterwards.
#
#   --split test       the 50 test questions (fresh: the 25 newer ones); the default is practice, which also tries the injection cases
#   --carry-on FILE    finish a run that stopped, with the questions it started with
#   --again            ask the test questions a second time, and publish both runs
#   --summary FILE     only show the scores of a saved run
set -euo pipefail
cd "$(dirname "$0")/.."
ready() { curl -sf http://127.0.0.1:8081/health > /dev/null; }

if [[ " $* " != *" --summary "* ]] && ! ready; then
    bash scripts/start_qwen.sh > /tmp/report-assistant-qwen.log 2>&1 &
    qwen=$!
    trap 'kill "$qwen" 2> /dev/null; wait "$qwen" 2> /dev/null || true' EXIT
    echo "Starting Qwen..."
    for _ in $(seq 120); do
        ready && break
        kill -0 "$qwen" 2> /dev/null || { tail -5 /tmp/report-assistant-qwen.log; exit 1; }
        sleep 1
    done
fi
~/report-env/bin/python -m evals.answers "$@"
