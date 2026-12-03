#!/usr/bin/env bash
# OAR CPU job on the home site, after both pools are finished and finalized:
# publishes the land-use pools (LFM yes and no, Gemma yes) and the comparison card in one Hub commit.
# Set GR_TAG (for example v1.0) to tag that commit.
#   oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:30 -n gr-compare \
#     -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err "bash gr-eval/code/scripts/g5k/compare.sh"
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/common.sh"
W="/tmp/gr-compare-$OAR_JOB_ID"
trap 'rm -rf "$W"' EXIT
unpack_env "$W"
PYTHONPATH="$ROOT/code/src" "$W/venv/bin/python" -m georeset_corpus_assessment.cli \
  publish-comparison --roots "$HOME/gr-eval" "$HOME/gr-eval-no" "$HOME/gr-eval-gemma" \
  ${GR_TAG:+--tag "$GR_TAG"}
