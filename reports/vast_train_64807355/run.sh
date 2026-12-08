source "$(dirname "$0")/env.sh"
export PATH="$HOME/.local/bin:$PATH"
cd "$REMOTE_DIR"
step() {
    local name=$1; shift
    echo "$name" > "$OUT/STAGE"
    "$@" > "$OUT/$name.out" 2>&1 || { echo "$name exit $?" > "$OUT/FAILED"; exit 1; }
}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True  # less memory lost to fragmentation
step prepare uv run python scripts/prepare_xlam.py "$DATA_CONFIG"
[ -f "$CACHE/manifest.json" ] || { echo "prepare built something else than $CACHE" > "$OUT/FAILED"; exit 1; }
if [ "$JOB" = train ]; then
    step train uv run torchrun --standalone --nproc_per_node="$NUM_GPUS" scripts/training_pipeline.py "$CONFIG"
else
    step fetch uv run python scripts/fetch.py "$BENCH_CONFIG"
    for m in $MODELS; do
        step "eval_$m" uv run python scripts/eval_model.py --model "$m" ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"} ${TOKEN_BUDGET:+--token-budget "$TOKEN_BUDGET"}
    done
fi
touch "$OUT/DONE"
