#!/usr/bin/env bash
# OAR CPU job on the home site, run once (rerun after a lockfile or model change):
#   oarsub -q abaca -p gpu_count=0 -l core=16,walltime=4:00 -n gr-prep \
#     -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err "bash gr-eval/code/scripts/g5k/prepare.sh"
# Builds and packs the Python environment, downloads the model, and builds the
# sentence order and legend; all four are copied to every site.
# Each step is skipped when its READY fingerprint is current.
set -euo pipefail
source "$HOME/gr-eval/code/scripts/g5k/common.sh"

B="/tmp/gr-prep-$OAR_JOB_ID"
mkdir -p "$B/bin"
trap 'rm -rf "$B"' EXIT
curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" \
  | env UV_INSTALL_DIR="$B/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$B/bin:$PATH" UV_CACHE_DIR="$B/cache" UV_LINK_MODE=copy \
  UV_PYTHON_PREFERENCE=only-system HF_HOME="$B/hf" UV_PROJECT_ENVIRONMENT="$B/venv"
VENV="$B/venv"
cd "$ROOT/code"
uv sync --frozen --no-dev --no-install-project --extra gpu --python 3.13 -q

setting() {
  PYTHONPATH="$ROOT/code/src" "$VENV/bin/python" -c \
    "from georeset_corpus_assessment import settings; print(settings.$1)"
}

# 1. Environment, packed here.
ENV_PRINT="$(sha256sum uv.lock | cut -c1-16)"
mkdir -p "$ROOT/env"
if [ "$(cat "$ROOT/env/READY" 2>/dev/null)" != "$ENV_PRINT" ]; then
  tar -C "$VENV" -cf - . | zstd -T0 -3 -q > "$ROOT/env/venv.tar.zst.tmp"
  mv "$ROOT/env/venv.tar.zst.tmp" "$ROOT/env/venv.tar.zst"
  echo "$ENV_PRINT" > "$ROOT/env/READY"
fi

# 2. Model, downloaded here.
MODEL_ID="$(setting MODEL_ID)"
MODEL_REV="$(setting MODEL_REVISION)"
MODEL_PRINT="$MODEL_ID@$MODEL_REV"
if [ "$(cat "$ROOT/model/READY" 2>/dev/null)" != "$MODEL_PRINT" ]; then
  rm -rf "$ROOT/model"
  "$VENV/bin/hf" download "$MODEL_ID" --revision "$MODEL_REV" --local-dir "$ROOT/model" \
    --exclude "assets/*" --exclude ".eval_results/*" > /dev/null
  rm -rf "$ROOT/model/.cache"
  echo "$MODEL_PRINT" > "$ROOT/model/READY"
fi

# 3. Sentence order and legend; then everything is copied to every site.
if [ ! -s "$ROOT/order.parquet" ]; then
  georeset prepare --root "$ROOT"
  rm -f "$ROOT/eunis_legend_detailed.csv"
fi
# Copy to every other site in parallel; an unreachable site is reported, not fatal.
copy_to() {
  rsync -a --delete -e "ssh -o ConnectTimeout=20" "$ROOT/env" "$ROOT/model" \
    "$ROOT/order.parquet" "$ROOT/legend.parquet" "$ROOT/pool.json" "$1.grid5000.fr:gr-eval/" \
    && echo "copied to $1" || echo "NOT copied to $1"
}
for site in $SITES; do
  [ "$site" = "$HOME_SITE" ] || copy_to "$site" &
done
wait
echo "prepared: env $ENV_PRINT, model $MODEL_PRINT"
