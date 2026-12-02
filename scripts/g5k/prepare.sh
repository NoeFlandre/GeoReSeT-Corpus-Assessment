#!/usr/bin/env bash
# OAR CPU job on the home site, run once (rerun after a lockfile or model change):
#   oarsub -q abaca -p gpu_count=0 -l core=16,walltime=4:00 -n gr-prep \
#     -O gr-eval/logs/%jobid%.out -E gr-eval/logs/%jobid%.err "bash gr-eval/code/scripts/g5k/prepare.sh [llm]"
# Builds and packs the Python environment, and builds the pool, the sentence
# order and the legend of one labelling round (ROUND, default: the default round)
# under GR_ROOT. With `llm`, it also downloads the model and copies everything to
# every site, for the LLM workers. Done steps are skipped.
# The environment and the model live once in ~/gr-eval; other roots link to them.
set -euo pipefail
source "$HOME/gr-eval/code/scripts/g5k/common.sh"

# A pool root other than gr-eval shares its code, environment and model by link.
if [ "$ROOT" != "$HOME/gr-eval" ]; then
  mkdir -p "$HOME/gr-eval/env" "$HOME/gr-eval/model" "$ROOT"
  for d in code env model; do [ -e "$ROOT/$d" ] || ln -s "$HOME/gr-eval/$d" "$ROOT/$d"; done
fi

B="/tmp/gr-prep-$OAR_JOB_ID"
mkdir -p "$B/bin"
trap 'rm -rf "$B"' EXIT
curl -LsSf "https://astral.sh/uv/$UV_VERSION/install.sh" \
  | env UV_INSTALL_DIR="$B/bin" UV_NO_MODIFY_PATH=1 sh -s -- -q
export PATH="$B/bin:$PATH" UV_CACHE_DIR="$B/cache" UV_LINK_MODE=copy \
  UV_PYTHON_PREFERENCE=only-system HF_HOME="$B/hf" UV_PROJECT_ENVIRONMENT="$B/venv" \
  HF_TOKEN="$(cat ~/.hf_token)" HF_XET_HIGH_PERFORMANCE=1
VENV="$B/venv"
cd "$ROOT/code"
uv sync --frozen --no-dev --no-install-project --extra gpu --extra labelling --python 3.13 -q

setting() {
  PYTHONPATH="$ROOT/code/src" "$VENV/bin/python" -c \
    "from georeset_corpus_assessment import settings; print(settings.$1)"
}

# 1. Environment, packed in the shared folder.
ENV_PRINT="$( (cat uv.lock; echo gpu,labelling) | sha256sum | cut -c1-16)"
mkdir -p "$HOME/gr-eval/env"
if [ "$(cat "$HOME/gr-eval/env/READY" 2>/dev/null)" != "$ENV_PRINT" ] \
  || [ ! -s "$HOME/gr-eval/env/venv.tar.zst" ]; then
  tar -C "$VENV" -cf - . | zstd -T0 -3 -q > "$HOME/gr-eval/env/venv.tar.zst.tmp"
  mv "$HOME/gr-eval/env/venv.tar.zst.tmp" "$HOME/gr-eval/env/venv.tar.zst"
  echo "$ENV_PRINT" > "$HOME/gr-eval/env/READY"
fi

# 2. Pool, sentence order and legend of the round, under this root.
ROUND="${ROUND:-$(setting DEFAULT_ROUND)}"
if [ ! -s "$ROOT/pool.parquet" ]; then
  georeset-assess prepare --root "$ROOT" --round "$ROUND"
  rm -f "$ROOT/eunis_legend_detailed.csv"
fi
[ "${1:-}" = llm ] || { echo "prepared: env $ENV_PRINT, pool of round $ROUND, order"; exit 0; }

# 3. LLM runs only: the model in the shared folder, then copied to every site.
MODEL_ID="$(setting MODEL_ID)"
MODEL_REV="$(setting MODEL_REVISION)"
MODEL_PRINT="$MODEL_ID@$MODEL_REV"
if [ "$(cat "$HOME/gr-eval/model/READY" 2>/dev/null)" != "$MODEL_PRINT" ]; then
  rm -rf "$HOME/gr-eval/model"
  "$VENV/bin/hf" download "$MODEL_ID" --revision "$MODEL_REV" --local-dir "$HOME/gr-eval/model" \
    --exclude "assets/*" --exclude ".eval_results/*" > /dev/null
  rm -rf "$HOME/gr-eval/model/.cache"
  echo "$MODEL_PRINT" > "$HOME/gr-eval/model/READY"
fi
# Copy the shared environment and model to every other site, and this root's
# order and legend next to the site's root. An unreachable site is reported, not fatal.
copy_to() {
  local site="$1.grid5000.fr" name
  name="$(basename "$ROOT")"
  rsync -a --delete -e "ssh -o ConnectTimeout=20" "$HOME/gr-eval/env/" "$site:gr-eval/env/" \
    && rsync -a --delete -e "ssh -o ConnectTimeout=20" "$HOME/gr-eval/model/" "$site:gr-eval/model/" \
    && rsync -a -e "ssh -o ConnectTimeout=20" "$ROOT/order.parquet" "$ROOT/legend.parquet" "$site:$name/" \
    && ssh -o ConnectTimeout=20 "$site" "mkdir -p $name/queue $name/outbox $name/logs $name/results && cd $name && for d in code env model; do [ -e \$d ] || ln -s ../gr-eval/\$d \$d; done" \
    && echo "copied to $1" || echo "NOT copied to $1"
}
for site in $SITES; do
  [ "$site" = "$HOME_SITE" ] || copy_to "$site" &
done
wait
echo "prepared: env $ENV_PRINT, pool of round $ROUND, order, model $MODEL_PRINT"
