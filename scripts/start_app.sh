#!/usr/bin/env bash
# Opens Report Assistant at http://localhost:7861. It starts Qwen if it isn't running, and stops it afterwards.
#
#   bash scripts/start_app.sh
#
# Your reports are kept in ~/report-assistant-data in Ubuntu. To use another folder, set REPORT_ASSISTANT_DATA.
set -euo pipefail
cd "$(dirname "$0")/.."
source scripts/qwen_if_needed.sh
# Give memory back as soon as it isn't needed. Otherwise the app keeps about 300 MB more after reading a report, which
# pushes Qwen out of memory. Adding a report takes about 7 seconds longer this way.
MALLOC_MMAP_THRESHOLD_=1048576 ~/report-env/bin/python -m rag.server
