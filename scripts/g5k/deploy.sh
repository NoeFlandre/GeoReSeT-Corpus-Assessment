#!/usr/bin/env bash
# Run on the laptop: copy the working tree to ~/gr-eval/code on every site.
# Usage: scripts/g5k/deploy.sh <g5k_login>
set -euo pipefail
LOGIN="${1:?usage: deploy.sh <g5k_login>}"
source "$(dirname "$0")/sites.sh"
cd "$(dirname "$0")/../.."

ssh -J "$LOGIN@access.grid5000.fr" "$LOGIN@nancy.grid5000.fr" \
  mkdir -p $REMOTE_DIRS
rsync -a --delete -e "ssh -J $LOGIN@access.grid5000.fr" \
  --exclude .git --exclude .venv --exclude '.*_cache' --exclude .DS_Store \
  --exclude site --exclude mutants --exclude coverage.json \
  ./ "$LOGIN@nancy.grid5000.fr:gr-eval/code/"
ssh -J "$LOGIN@access.grid5000.fr" "$LOGIN@nancy.grid5000.fr" "
  for site in $SITES; do
    [ \$site = nancy ] && continue
    ssh -o ConnectTimeout=20 \$site.grid5000.fr mkdir -p $REMOTE_DIRS \
      && rsync -a --delete gr-eval/code/ \$site.grid5000.fr:gr-eval/code/ \
      && echo \"deployed to \$site\" || echo \"NOT deployed to \$site\"
  done"
