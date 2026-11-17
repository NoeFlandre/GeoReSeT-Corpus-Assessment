#!/usr/bin/env bash
# Shared settings of the Grid'5000 scripts. Sourced, never run.
# Every site has its own home: ~/gr-eval holds the code, the order, the queue and
# the logs. The packed environment lives on ENV_SITE only and the model on
# MODEL_SITE only, so no home goes over its 25 GB quota; jobs copy both to the node.

ROOT="$HOME/gr-eval"
SITES="nancy grenoble rennes sophia"
HOME_SITE=nancy
ENV_SITE=nancy
MODEL_SITE=rennes
UV_VERSION=0.11.32

# The site this shell runs on, from the host name (gres-2.nancy.grid5000.fr -> nancy).
this_site() {
  hostname -f | awk -F. '{print $(NF-2)}'
}

# fetch <site> <path under gr-eval> <destination>: copy from a site's home,
# directly when it is this site, over the internal network otherwise.
fetch() {
  if [ "$(this_site)" = "$1" ]; then
    rsync -a "$ROOT/$2" "$3"
  else
    rsync -a "$1.grid5000.fr:gr-eval/$2" "$3"
  fi
}

# unpack_env <folder>: unpack the shared Python environment into a node folder.
unpack_env() {
  mkdir -p "$1/venv"
  fetch "$ENV_SITE" env/venv.tar.zst "$1/"
  zstd -dcq "$1/venv.tar.zst" | tar -C "$1/venv" -xf -
  rm -f "$1/venv.tar.zst"
}

# Run the package from the deployed code, with the unpacked environment's libraries.
georeset() {
  PYTHONPATH="$ROOT/code/src" "$VENV/bin/python" -m georeset_corpus_assessment.cli "$@"
}
