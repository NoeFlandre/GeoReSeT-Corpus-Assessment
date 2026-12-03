#!/usr/bin/env bash
# Shared settings of the Grid'5000 scripts. Sourced, never run.
# Every site has its own home: ~/gr-eval holds the code, the order, the queue,
# the logs, the packed environment and the model, so jobs copy from their own
# site's NFS only (about 22 GB per home, under the 25 GB quota).

source "$(dirname "${BASH_SOURCE[0]}")/sites.sh"
# The pool root under the home folder: gr-eval by default, another one with GR_ROOT.
ROOT="$HOME/${GR_ROOT:-gr-eval}"
# The code these scripts belong to: a root's `code` link picks the code it runs.
CODE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
UV_VERSION=0.11.32

# unpack_env <folder>: unpack the shared Python environment into a node folder.
unpack_env() {
  mkdir -p "$1/venv"
  zstd -dcq "$HOME/gr-eval/env/venv.tar.zst" | tar -C "$1/venv" -xf -
}

# Run the package from the deployed code, with the unpacked environment's libraries.
georeset-assess() {
  PYTHONPATH="$CODE/src" "$VENV/bin/python" -m georeset_corpus_assessment.cli "$@"
}
