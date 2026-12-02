#!/usr/bin/env bash
# OAR CPU job on the home site: re-render each finished EUNIS run's card, then publish
# the pools and the root card in one Hub commit.
#   oarsub -q abaca -p gpu_count=0 -l core=4,walltime=0:40 -n gr-publish \
#     -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err "bash gr-eval/code/scripts/g5k/publish_eunis.sh"
set -euo pipefail
for root in gr-eval gr-eval-no gr-eval-gemma; do
  GR_ROOT="$root" bash "$HOME/gr-eval/code/scripts/g5k/run.sh" finalize
done
bash "$HOME/gr-eval/code/scripts/g5k/compare.sh"
echo "PUBLISHED EUNIS"
