#!/usr/bin/env bash
# Scores the search on the agreed questions. The first run builds the index, which takes a few minutes.
#
#   --split practice   the questions for trying out changes; the default is the test questions
#   --method keyword   score one method instead of all of them
#   --all-reports      search every report instead of the ticked ones
set -euo pipefail
cd "$(dirname "$0")/.."
exec ~/report-env/bin/python -m evals.retrieval "$@"
