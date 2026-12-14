# train runs: watches time and money on the instance itself, so none of this needs the mac
#   remaining_min: steps left x measured time per step (validations and checkpoints included) + END_MIN
#   balance: every 5 min; covering less than SAVE_MARGIN_MIN -> STOP_REQUESTED: the run saves a checkpoint and stops
#   HUB_REPO only (the checkpoints are safe there), the instance destroys itself:
#     GRACE_MIN after DONE or FAILED (1 min after a low-balance stop), if the mac didn't do it first
#     FAILSAFE_MIN after launch: last upload pass (at most 10 min), then destroy, whatever the run is doing
source "$(dirname "$0")/env.sh"
cd "$REMOTE_DIR"
PROC1_ENV="${PROC1_ENV:-/proc/1/environ}"  # vast's variables live in the container's first process, not in ssh sessions
CONTAINER_ID="$(tr '\0' '\n' < "$PROC1_ENV" | sed -n 's/^CONTAINER_ID=//p')"
CONTAINER_API_KEY="$(tr '\0' '\n' < "$PROC1_ENV" | sed -n 's/^CONTAINER_API_KEY=//p')"
export PATH="$HOME/.local/bin:$PATH"
RUN_DIR="artifacts/runs/$RUN_NAME"
TOTAL="$(sed -n 's/^ *total_steps: *\([0-9]*\).*/\1/p' "$CONFIG" | head -1)"
say() { echo "[$(date +%H:%M:%S)] $*"; }
api() { curl -s --max-time 30 -H "Authorization: Bearer $CONTAINER_API_KEY" "$@"; }  # vast's rest api, per-instance key
VAST_API="https://console.vast.ai/api/v0"
json_num() { sed -n "s/.*\"$1\": *\([-0-9.e]*\).*/\1/p" | head -1; }  # a number field from vast's json
destroy_self() {
    [ -n "$HUB_REPO" ] || { say "not destroying: without HUB_REPO the checkpoints are only here, the mac must collect them"; return; }
    say "destroying this instance: $1"
    for try in 1 2 3 4 5; do
        [ "$(api -o /dev/null -w '%{http_code}' -X DELETE "$VAST_API/instances/$CONTAINER_ID/")" = 200 ] && return
        sleep 30
    done
}
deadline=$(( $(date +%s) + FAILSAFE_MIN * 60 ))
say "watching: $TOTAL steps; ${HUB_REPO:+destroy $GRACE_MIN min after the run ends, or at $(date -d @$deadline +%H:%M); }save and stop when the balance covers < $SAVE_MARGIN_MIN min"
s0=""; t0=""; last_balance=0; low=""; warned=""
while :; do
    now=$(date +%s)
    # time left, from the measured pace since this watchdog started
    step="$(tail -n 1 "$RUN_DIR/log.jsonl" 2>/dev/null | sed -n 's/.*"step": \([0-9]*\).*/\1/p')"
    if [ -n "$step" ]; then
        if [ -z "$s0" ]; then s0=$step; t0=$now; fi
        if [ "$step" -gt "$s0" ]; then
            echo $(( (TOTAL - step) * (now - t0) / (step - s0) / 60 + END_MIN )) > "$OUT/remaining_min"
        fi
    fi
    # money left, every 5 min
    if [ $((now - last_balance)) -ge 300 ] && [ -z "$low" ]; then
        last_balance=$now
        credit="$(api "$VAST_API/users/current/" | json_num credit)"
        rate="$(api "$VAST_API/instances/$CONTAINER_ID/" | json_num dph_total)"
        if [ -n "$credit" ] && [ -n "$rate" ]; then
            covers="$(awk -v c="$credit" -v r="$rate" 'BEGIN { printf "%d", c / r * 60 }')"
            remaining="$(cat "$OUT/remaining_min" 2>/dev/null)"
            say "balance \$$credit at \$$rate/h covers ~$covers min; the run needs ~${remaining:-?} min"
            echo "$covers" > "$OUT/covers_min"
            if [ "$covers" -lt "$SAVE_MARGIN_MIN" ] && [ ! -f "$OUT/DONE" ] && [ ! -f "$OUT/FAILED" ]; then
                [ -f "$RUN_DIR/STOP_REQUESTED" ] || echo "low vast balance: \$$credit, ~$covers min left" > "$RUN_DIR/STOP_REQUESTED"
                say "low balance: asked the run to save a checkpoint and stop"
                low=1
            fi
        elif [ -z "$warned" ]; then
            say "balance not readable with the per-instance key: only the mac watches it"
            warned=1
        fi
    fi
    [ -f "$RUN_DIR/STOP_REQUESTED" ] && low=1  # the mac may have asked too
    # the end of the run
    if [ -f "$OUT/DONE" ] || [ -f "$OUT/FAILED" ]; then
        if [ -n "$low" ]; then sleep 60; destroy_self "stopped for low balance, checkpoint uploaded"
        else sleep $((GRACE_MIN * 60)); destroy_self "the run ended $GRACE_MIN min ago and the mac didn't destroy the instance"; fi
        exit 0
    fi
    if [ "$now" -ge "$deadline" ]; then
        touch "$OUT/TRAIN_END"  # the uploader makes its last pass
        for i in $(seq 60); do grep -q "last pass done" "$OUT/hub.out" 2>/dev/null && break; sleep 10; done
        destroy_self "failsafe: $FAILSAFE_MIN min"
        exit 0
    fi
    sleep 30
done
