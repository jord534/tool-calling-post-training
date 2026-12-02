source "$(dirname "$0")/env.sh"
export PATH="$HOME/.local/bin:$PATH"
cd "$REMOTE_DIR"
step() {
    local name=$1; shift
    echo "$name" > "$OUT/STAGE"
    "$@" > "$OUT/$name.out" 2>&1 || { echo "$name exit $?" > "$OUT/FAILED"; exit 1; }
}
step prepare uv run python scripts/prepare_xlam.py "$DATA_CONFIG"
step fetch uv run python scripts/fetch.py "$BENCH_CONFIG"
[ -f "$CACHE/manifest.json" ] || { echo "prepare built something else than $CACHE" > "$OUT/FAILED"; exit 1; }
for m in $MODELS; do
    step "eval_$m" uv run python scripts/eval_model.py --model "$m" ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"} ${TOKEN_BUDGET:+--token-budget "$TOKEN_BUDGET"}
done
touch "$OUT/DONE"
