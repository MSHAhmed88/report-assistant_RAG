#!/usr/bin/env bash
# Asks Qwen the agreed questions and scores the answers. It starts Qwen if it isn't running, and stops it afterwards.
#
#   --split test       the 50 test questions (fresh: the 25 newer ones); the default is practice, which also tries the injection cases
#   --carry-on FILE    finish a run that stopped, with the questions it started with
#   --again            ask the test questions a second time, and publish both runs
#   --summary FILE     only show the scores of a saved run
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ " $* " != *" --summary "* ]]; then
    source scripts/qwen_if_needed.sh
fi
~/report-env/bin/python -m evals.answers "$@"
