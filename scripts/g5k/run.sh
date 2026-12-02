#!/usr/bin/env bash
# OAR job running one georeset-assess command with the shared environment, for example:
#   oarsub -q abaca -l gpu=1,walltime=0:30 -n gr-knn \
#     -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err \
#     "bash gr-eval/code/scripts/g5k/run.sh knn"
# The command gets --root gr-eval appended.
set -euo pipefail
source "$HOME/gr-eval/code/scripts/g5k/common.sh"
W="/tmp/gr-run-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
unpack_env "$W"
VENV="$W/venv"
# Downloads stay on the node, never in the 25 GB home.
export HF_HOME="$W/hf" HF_TOKEN="$(cat ~/.hf_token)" HF_XET_HIGH_PERFORMANCE=1
georeset-assess "$@" --root "$ROOT"
