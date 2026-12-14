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
    RUN_DIR="artifacts/runs/$RUN_NAME"
    if [ -n "$HUB_REPO" ]; then
        # resume: the logs and the newest checkpoint from the repo; then the pusher uploads new files while training runs
        [ -n "$RESUME" ] && step pull uv run python scripts/hub_sync.py pull "$RUN_NAME" "$HUB_REPO" "$RUN_DIR" --token-file "$HUB_TOKEN_FILE"
        uv run python scripts/hub_sync.py push "$RUN_DIR" "$HUB_REPO" --token-file "$HUB_TOKEN_FILE" --until "$OUT/TRAIN_END" \
            --extra-dir "$OUT" --extra-name "instance_$(basename "$OUT" | sed 's/.*_//')" > "$OUT/hub.out" 2>&1 &
        pusher=$!
    fi
    echo train > "$OUT/STAGE"
    uv run torchrun --standalone --nproc_per_node="$NUM_GPUS" scripts/training_pipeline.py "$CONFIG" ${RESUME:+--resume} > "$OUT/train.out" 2>&1
    code=$?
    if [ -n "$HUB_REPO" ]; then
        echo hub > "$OUT/STAGE"  # the last upload pass, failed run or not: what was trained is kept
        touch "$OUT/TRAIN_END"
        wait "$pusher"
    fi
    [ "$code" -eq 0 ] || { echo "train exit $code" > "$OUT/FAILED"; exit 1; }
    [ -f "$RUN_DIR/STOPPED" ] && { cat "$RUN_DIR/STOPPED" > "$OUT/FAILED"; exit 1; }  # saved and stopped on request: resume later
else
    for e in $EXPORTS; do  # step 3.6 on the instance: checkpoint from the repo -> artifacts/export/<run>_epoch<k>/
        HF_TOKEN="$(cat "$HUB_TOKEN_FILE")" step "export_${e%@*}_${e#*@}" uv run python scripts/export_hf.py "${e%@*}" "${e#*@}" --hub-repo "$EXPORT_REPO"
    done
    step fetch uv run python scripts/fetch.py "$BENCH_CONFIG"
    for m in $MODELS; do
        step "eval_$m" uv run python scripts/eval_model.py --model "$m" ${BATCH_SIZE:+--batch-size "$BATCH_SIZE"} ${TOKEN_BUDGET:+--token-budget "$TOKEN_BUDGET"}
    done
fi
touch "$OUT/DONE"
