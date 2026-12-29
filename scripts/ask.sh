#!/usr/bin/env bash
# Asks a question about one of the public reports, or compares two. It starts Qwen if it isn't running, and stops it afterwards.
#
#   bash scripts/ask.sh "How many programmers use Nvidia's software tools?" nvidia-2025
#   bash scripts/ask.sh "How did gaming revenue change?" nvidia-2025 nvidia-2026
#   bash scripts/ask.sh --list
#
# To ask several questions without waiting for Qwen to start each time, leave scripts/start_qwen.sh running in another window.
set -euo pipefail
cd "$(dirname "$0")/.."
if [[ " $* " != *" --list "* && " $* " != *" -h "* && " $* " != *" --help "* ]]; then
    ~/report-env/bin/python -m rag.ask --check "$@"  # a mistake is explained at once
    source scripts/qwen_if_needed.sh
fi
~/report-env/bin/python -m rag.ask "$@"
