#!/usr/bin/env bash
# Shows you each of Qwen's answers with its passages, and saves your marks. Stop with q, and run it again to carry on.
#
#   bash scripts/mark_answers.sh evals/results/answers-test-DATE.json
set -euo pipefail
cd "$(dirname "$0")/.."
exec ~/report-env/bin/python -m evals.mark "$@"
