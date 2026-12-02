#!/usr/bin/env bash
# OAR CPU job on the home site: build one land-use pool's sentence order and legend
# under $GR_ROOT, then copy them to every other site, where that pool's workers read them.
#   GR_ROOT=gr-eval-no oarsub -q abaca -p gpu_count=0 -l core=16,walltime=1:00 -n gr-pool-no \
#     -O gr-eval-no/logs/%jobid%.out -E gr-eval-no/logs/%jobid%.err "bash gr-eval/code/scripts/g5k/pool.sh no"
set -euo pipefail
source "$HOME/gr-eval/code/scripts/g5k/common.sh"
bash "$(dirname "$0")/run.sh" prepare --landuse "$1"
for site in $SITES; do
  [ "$site" = "$HOME_SITE" ] && continue
  rsync -a -e "ssh -o ConnectTimeout=20" "$ROOT/order.parquet" "$ROOT/legend.parquet" \
    "$site.grid5000.fr:$(basename "$ROOT")/" && echo "copied to $site" || echo "NOT copied to $site"
done
