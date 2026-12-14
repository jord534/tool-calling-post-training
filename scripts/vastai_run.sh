#!/usr/bin/env bash
# rents gpus on vast.ai, prepares the data, then runs one job, syncs the results to the mac, destroys the instance
#   JOB=eval (default): 1 gpu with >= 80 GB (cheapest a100 or rtx pro 6000), evaluates MODELS -> eval/<model>/
#            EXPORTS="<run>@<step> ...": first exports those checkpoints from EXPORT_REPO (step 3.6, needs HF_WRITE_TOKEN)
#   JOB=train: 2 a100 sxm (nvlink), torchrun on CONFIG -> artifacts/runs/<run_name>/, checkpoints included,
#              copied to the mac at every check, so a lost instance only costs the steps since the last checkpoint
#   JOB=train RESUME=1: uploads the newest checkpoint from the mac's artifacts/runs/<run_name>/ and continues the run
#   HUB_REPO=<user>/<repo> (train): the instance itself uploads the run folder and its own logs to that private hugging
#              face repo as it goes (needs HF_WRITE_TOKEN); the mac then only copies the logs, RESUME=1 downloads from the repo,
#              and the instance no longer needs the mac: it destroys itself GRACE_MIN after the run ends, or at FAILSAFE_MIN
# train: vast balance watched (instance watchdog + mac): when it only covers SAVE_MARGIN_MIN more, the run saves a checkpoint
#        and stops (then, with HUB_REPO, the instance destroys itself); top up, then RESUME=1
# any error (setup, data, job, ssh lost, FAILSAFE_MIN reached, ctrl-c) -> sync what exists, then destroy
# a closed terminal window or a mac restart only detaches: the instance keeps running, ATTACH=<id> watches it again
# usage, from the repo root on the mac:
#   scripts/vastai_run.sh
#   JOB=train CONFIG=configs/train/sft_xlam_s0_short.yaml FAILSAFE_MIN=45 scripts/vastai_run.sh
#   JOB=train CONFIG=configs/train/sft_xlam_no_tool_s0.yaml DATA_CONFIG=configs/data/xlam_no_tool.yaml FAILSAFE_MIN=270 scripts/vastai_run.sh
#   JOB=train RESUME=1 CONFIG=configs/train/sft_xlam_s0.yaml FAILSAFE_MIN=120 scripts/vastai_run.sh
#   JOB=train HUB_REPO=jord534/tool-calling-checkpoints CONFIG=configs/train/sft_xlam_s0.yaml FAILSAFE_MIN=240 scripts/vastai_run.sh
#   ATTACH=<instance id> + the same JOB, CONFIG, HUB_REPO, DATA_CONFIG as the launch, FAILSAFE_MIN = minutes left
# before: HF_TOKEN exported, configs pushed to origin/BRANCH (the instance clones it)
set -uo pipefail

#### SETTINGS
REPO_URL="https://github.com/jord534/tool-calling-post-training.git"
BRANCH="${BRANCH:-main}"
JOB="${JOB:-eval}"            # eval or train
DATA_CONFIG="${DATA_CONFIG:-configs/data/xlam.yaml}"  # train: the data config that builds CONFIG's cache
BENCH_CONFIG="configs/eval/benchmarks.yaml"
MODELS="${MODELS:-b0 ref}"    # eval only
EXPORTS="${EXPORTS:-}"        # eval only: checkpoints to export before evaluating, as <run>@<step>
EXPORT_REPO="${EXPORT_REPO:-}"  # eval only: the hub repo holding those checkpoints
CONFIG="${CONFIG:-}"          # train only: a yaml from configs/train/
RESUME="${RESUME:-}"          # train only: 1 = continue CONFIG's run from its newest checkpoint (on the mac, or in HUB_REPO)
HUB_REPO="${HUB_REPO:-}"      # train only: private hf repo the instance uploads the run to; HF_WRITE_TOKEN must be exported
HUB_TOKEN_FILE="/root/.hf_write_token"
ATTACH="${ATTACH:-}"          # an instance id this script launched earlier: skips renting, setup and launch, then watches
BATCH_SIZE="${BATCH_SIZE:-}"      # empty = generation.batch_size from the config
TOKEN_BUDGET="${TOKEN_BUDGET-auto}"  # auto = fit the free gpu memory; a number = that budget; empty = BATCH_SIZE. same value for every model you compare
# torch 2.15 ships cuda 13 libraries: the host driver must support cuda >= 13.0
# inet_down in Mbit/s: setup downloads 4-5 GB (torch + cuda libraries), about 1 min at 1 Gbit/s
COMMON_QUERY="gpu_ram>=79 cuda_vers>=13.0 direct_port_count>=1 reliability>0.98 verified=true rentable=true inet_down>=1000"
if [ "$JOB" = train ]; then
    # ddp all-reduces 5.4 GB of fp32 gradients per step: sxm boards link their gpus with nvlink, pcie cards don't
    NUM_GPUS=2
    DISK=120  # 4 fp32 checkpoints of 5.4 GB, plus packages, model and data
    QUERY="${QUERY:-num_gpus=2 gpu_name=A100_SXM4 disk_space>=$DISK $COMMON_QUERY}"
    GPU_NAMES="A100 SXM"
else
    NUM_GPUS=1
    DISK=60
    QUERY="${QUERY:-num_gpus=1 disk_space>=$DISK $COMMON_QUERY}"
    GPU_NAMES="A100|PRO 6000"
fi
OFFER="${OFFER:-}"            # set it to rent a specific offer id, skips the search
IMAGE="${IMAGE:-nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04}"  # torch brings its own cuda libraries, the image only needs the driver
KEY="${KEY:-$HOME/.ssh/id_ed25519}"
REMOTE_DIR="/root/tool-calling-post-training"
FAILSAFE_MIN="${FAILSAFE_MIN:-150}"
BOOT_TIMEOUT_MIN=15
SYNC_TIMEOUT_MIN=15  # uv sync longer than this = slow host: give up (then destroy)
SETUP_LOG="/root/setup.out"  # outside the repo: it starts before the clone
POLL_S="${POLL_S:-120}"
UNREACHABLE_MIN="${UNREACHABLE_MIN:-30}"  # ssh down this long while vast still says "running": give up
GRACE_MIN="${GRACE_MIN:-15}"  # HUB_REPO: after the run ends, the instance waits this long for the mac, then destroys itself
SAVE_MARGIN_MIN="${SAVE_MARGIN_MIN:-20}"  # train: balance covering less than this many minutes -> save and stop
END_MIN=10                    # train: last validation, checkpoint and upload, added to the remaining-time estimate
LOCAL_DIR="$(cd "$(dirname "$0")/.." && pwd)"
####

#### LOGGING
mkdir -p "$LOCAL_DIR/reports"
LOG="$LOCAL_DIR/reports/vast_${JOB}_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1
say() { echo "[$(date +%H:%M:%S)] $*"; }
####

#### STATE in files, so the failsafe (a separate process) sees what the main script learns later
STATE="$(mktemp -d)"
MAIN_PID=$$
SSH_OPTS="-i $KEY -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new -o UserKnownHostsFile=$STATE/known_hosts -o ConnectTimeout=15 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 -o LogLevel=ERROR"
get() { cat "$STATE/$1" 2>/dev/null; }
json() { python3 -c "import json,sys; d=json.load(sys.stdin); print($1)"; }
remote() { ssh $SSH_OPTS -p "$(get port)" "root@$(get host)" "$@"; }
# values for a remote script, as VAR='value' lines: no word splitting over ssh
remote_vars() { for v in "$@"; do printf '%s=%q\n' "$v" "${!v}"; done; }
####

#### SYNC: this instance's report folder (logs, gpu, commit), then the job's results; nothing else
sync_back() {
    local rsh src ok=0 m
    rsh="ssh $SSH_OPTS -p $(get port)"
    src="root@$(get host):$REMOTE_DIR"
    mkdir -p "$LOCAL_DIR/eval" "$LOCAL_DIR/$(get out)"
    rsync -az -e "$rsh" "$src/$(get out)/" "$LOCAL_DIR/$(get out)/" || ok=1
    if remote "test -f $SETUP_LOG" 2>/dev/null; then
        rsync -az -e "$rsh" "root@$(get host):$SETUP_LOG" "$LOCAL_DIR/$(get out)/setup.out" || ok=1
    fi
    if [ "$JOB" = train ]; then
        # the run folder: config, run.json, log.jsonl, val.jsonl, and the checkpoints (5.4 GB each, finished ones only)
        if remote "test -d $REMOTE_DIR/artifacts/runs/$RUN_NAME" 2>/dev/null; then
            mkdir -p "$LOCAL_DIR/artifacts/runs/$RUN_NAME"
            # no --partial: rsync writes to a temporary name and renames when complete, so the mac never holds half a checkpoint
            if [ -n "$HUB_REPO" ]; then  # the checkpoints are in the hub repo: the mac only takes the logs
                rsync -a -e "$rsh" --exclude='*.tmp' --exclude='checkpoints/' "$src/artifacts/runs/$RUN_NAME/" "$LOCAL_DIR/artifacts/runs/$RUN_NAME/" || ok=1
            else
                rsync -a -e "$rsh" --exclude='*.tmp' "$src/artifacts/runs/$RUN_NAME/" "$LOCAL_DIR/artifacts/runs/$RUN_NAME/" || ok=1
            fi
            prune_resume_states "$LOCAL_DIR/artifacts/runs/$RUN_NAME"
        fi
        return $ok
    fi
    if [ -n "$EXPORTS" ] && remote "test -d $REMOTE_DIR/artifacts/export" 2>/dev/null; then
        # each export's export.json (source run, step, check), not the models themselves
        mkdir -p "$LOCAL_DIR/artifacts/export"
        rsync -a -e "$rsh" --include='*/' --include='export.json' --exclude='*' "$src/artifacts/export/" "$LOCAL_DIR/artifacts/export/" || ok=1
    fi
    for m in $MODELS; do
        # only once the eval wrote metrics.json: a half-written folder would look like a result
        remote "test -f $REMOTE_DIR/eval/$m/metrics.json" 2>/dev/null || continue
        rsync -az -e "$rsh" "$src/eval/$m/" "$LOCAL_DIR/eval/$m/" || ok=1
    done
    return $ok
}
####

#### CHECKPOINTS ON THE MAC: step_<n>.pt (weights, all kept) + resume_step_<n>.pt (optimizer, only the newest is needed)
latest_resume_step() {
    # the newest step with both files in run folder $1, empty if none
    local f n best=""
    for f in "$1"/checkpoints/resume_step_*.pt; do
        [ -e "$f" ] || continue
        n="${f##*resume_step_}"; n="${n%.pt}"
        [ -f "$1/checkpoints/step_$n.pt" ] || continue
        if [ -z "$best" ] || [ "$n" -gt "$best" ]; then best="$n"; fi
    done
    echo "$best"
}
prune_resume_states() {
    # 10.8 GB each: delete those older than the newest complete one (a newer one whose weights are still coming stays)
    local keep f n
    keep="$(latest_resume_step "$1")"
    [ -n "$keep" ] || return 0
    for f in "$1"/checkpoints/resume_step_*.pt; do
        [ -e "$f" ] || continue
        n="${f##*resume_step_}"; n="${n%.pt}"
        [ "$n" -lt "$keep" ] && rm -f "$f"
    done
    return 0
}
hub_latest_resume_step() {
    # the newest step with both files in HUB_REPO/<run_name>/checkpoints, empty if none (or no such folder)
    curl -s -H "Authorization: Bearer $HF_WRITE_TOKEN" "https://huggingface.co/api/models/$HUB_REPO/tree/main/$RUN_NAME/checkpoints" \
        | python3 -c "
import json, sys
try:
    names = {f['path'].split('/')[-1] for f in json.load(sys.stdin)}
except Exception:
    names = set()
steps = [int(n[12:-3]) for n in names if n.startswith('resume_step_') and n.endswith('.pt')]
steps = [s for s in steps if f'step_{s}.pt' in names]
print(max(steps) if steps else '')"
}
hub_run_exists() {
    curl -s -H "Authorization: Bearer $HF_WRITE_TOKEN" "https://huggingface.co/api/models/$HUB_REPO/tree/main/$RUN_NAME" \
        | python3 -c "import json, sys; d = json.load(sys.stdin); print('yes' if isinstance(d, list) and d else '')" 2>/dev/null
}
vast_status() {
    # the instance's status; "gone" = vast answers and the instance isn't listed; "unknown" = vast not reachable
    local all
    all="$(vastai show instances --raw 2>/dev/null)" || { echo unknown; return; }
    echo "$all" | json "next((i.get('actual_status') or 'unknown' for i in d if str(i['id']) == '$(get id)'), 'gone')" 2>/dev/null || echo unknown
}
####

#### BALANCE
vast_credit() { vastai show user --raw 2>/dev/null | json "d.get('credit', '')" 2>/dev/null; }
minutes_covered() { python3 -c "print(int(float('$1') / float('$2') * 60))" 2>/dev/null; }  # credit $, rate $/h
budget_check() {
    # every check: how long the balance lasts against what the run still needs; too little -> ask the run to save and stop
    local credit rate covers remaining
    credit="$(vast_credit)"
    rate="$(vastai show instances --raw 2>/dev/null | json "next((i.get('dph_total') for i in d if str(i['id']) == '$(get id)'), '')" 2>/dev/null)"
    covers="$(minutes_covered "$credit" "$rate")"
    [ -n "$covers" ] || return 0
    remaining="$(remote "cat $REMOTE_DIR/$(get out)/remaining_min 2>/dev/null")"
    if [ -n "$remaining" ]; then
        if [ "$covers" -gt "$remaining" ]; then verdict="enough"; else verdict="NOT ENOUGH: it will save and stop at ~$SAVE_MARGIN_MIN min left"; fi
        say "balance \$$credit at \$$rate/h covers ~$covers min; the run needs ~$remaining min: $verdict"
    else
        say "balance \$$credit at \$$rate/h covers ~$covers min"
    fi
    if [ "$covers" -lt "$SAVE_MARGIN_MIN" ]; then
        remote "cd $REMOTE_DIR/artifacts/runs/$RUN_NAME && { test -f STOP_REQUESTED || echo 'low vast balance: \$$credit, ~$covers min left (seen by the mac)' > STOP_REQUESTED; }" \
            && say "!!! low balance: asked the run to save a checkpoint and stop"
    fi
}
####

#### DESTROY, checked until the instance is gone
destroy() {
    local id ids
    id="$(get id)"
    [ -n "$id" ] || return 0
    for try in 1 2 3 4 5 6; do
        vastai destroy instance "$id" -y >/dev/null 2>&1
        sleep 5
        ids="$(vastai show instances --raw 2>/dev/null | json "' '.join(str(i['id']) for i in d) or 'none'" 2>/dev/null)"
        if [ -n "$ids" ] && ! echo " $ids " | grep -q " $id "; then
            say "instance $id destroyed"
            return 0
        fi
        say "instance $id still listed, retry $try"
    done
    say "!!! COULD NOT DESTROY INSTANCE $id: destroy it on cloud.vast.ai NOW"
    return 1
}
####

#### FINISH: sync then destroy, runs once (mkdir is atomic: the first caller gets the lock)
finish() {
    [ -d "$STATE/detached" ] && return 0  # left running on purpose
    mkdir "$STATE/lock" 2>/dev/null || return 1
    if [ -n "$(get host)" ]; then
        say "syncing to the mac"
        for try in 1 2 3; do
            sync_back && break
            say "sync failed, retry $try"
            sleep 10
        done
    fi
    if [ -n "$(get id)" ]; then
        mkdir -p "$LOCAL_DIR/$(get out)"
        vastai logs "$(get id)" > "$LOCAL_DIR/$(get out)/vast_instance.log" 2>&1  # what the host saw: a crash, a restart
    fi
    destroy
    say "log: $LOG"
    return 0
}
stop_failsafe() { kill "$(get failsafe)" 2>/dev/null; }
attach_command() {
    echo "ATTACH=$(get id) JOB=$JOB ${CONFIG:+CONFIG=$CONFIG }${HUB_REPO:+HUB_REPO=$HUB_REPO }DATA_CONFIG=$DATA_CONFIG ${MODELS:+MODELS=\"$MODELS\" }FAILSAFE_MIN=<minutes left> scripts/vastai_run.sh"
}
# a closed window (HUP) or a mac restart (TERM): leave the instance running, it doesn't need the mac to train
detach() {
    [ -d "$STATE/lock" ] && return 0       # finish already ran: nothing left running
    [ -n "$(get id)" ] || return 0         # nothing rented yet
    mkdir "$STATE/detached" 2>/dev/null || return 0
    stop_failsafe
    if [ -n "$HUB_REPO" ]; then
        say "!!! detached: instance $(get id) keeps running; it uploads to $HUB_REPO and destroys itself $GRACE_MIN min after the run ends"
    else
        say "!!! detached: instance $(get id) keeps running and billing, with no failsafe until you attach again:"
    fi
    say "    to watch it again: $(attach_command)"
}
# ctrl-c = stop on purpose: sync + destroy
trap 'finish; stop_failsafe; exit 130' INT
trap 'detach; exit 143' TERM HUP
trap 'finish; stop_failsafe' EXIT
####

#### CHECKS ON THE MAC, before paying for anything
[ -f "$KEY" ] || { say "ssh key $KEY not found"; exit 1; }
[ -n "${HF_TOKEN:-}" ] || { say "HF_TOKEN is not set: export HF_TOKEN=hf_..."; exit 1; }
user="$(curl -s -H "Authorization: Bearer $HF_TOKEN" https://huggingface.co/api/whoami-v2 | json "d.get('name') or ''" 2>/dev/null)"
[ -n "$user" ] || { say "HF_TOKEN is rejected by huggingface"; exit 1; }
say "huggingface user: $user"
git -C "$LOCAL_DIR" fetch -q origin "$BRANCH" || { say "cannot fetch origin/$BRANCH"; exit 1; }
case "$JOB" in
    eval)  NEEDED="$BENCH_CONFIG configs/eval/models.yaml scripts/fetch.py scripts/eval_model.py" ;;
    train) [ -n "$CONFIG" ] || { say "JOB=train needs CONFIG=configs/train/<name>.yaml"; exit 1; }
           NEEDED="$CONFIG scripts/training_pipeline.py" ;;
    *)     say "JOB must be eval or train, got $JOB"; exit 1 ;;
esac
for f in $DATA_CONFIG scripts/prepare_xlam.py $NEEDED; do
    git -C "$LOCAL_DIR" cat-file -e "origin/$BRANCH:$f" 2>/dev/null || { say "$f is not pushed to origin/$BRANCH"; exit 1; }
done
# the cache folder the job reads must be the one prepare_xlam builds; the mac's copy proves the name
if [ "$JOB" = train ]; then
    CACHE="$(sed -n 's/^ *cache: *\([^ #]*\).*/\1/p' "$LOCAL_DIR/$CONFIG")"
    RUN_NAME="$(sed -n 's/^run_name: *\([^ #]*\).*/\1/p' "$LOCAL_DIR/$CONFIG")"
    [ -n "$RUN_NAME" ] || { say "no run_name in $CONFIG"; exit 1; }
    if [ -n "$HUB_REPO" ]; then
        [ -n "${HF_WRITE_TOKEN:-}" ] || { say "HUB_REPO needs HF_WRITE_TOKEN: a token with write access to $HUB_REPO"; exit 1; }
        code="$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer $HF_WRITE_TOKEN" "https://huggingface.co/api/models/$HUB_REPO")"
        [ "$code" = 200 ] || { say "$HUB_REPO not reachable with HF_WRITE_TOKEN (http $code): create the private repo first"; exit 1; }
        git -C "$LOCAL_DIR" cat-file -e "origin/$BRANCH:scripts/hub_sync.py" 2>/dev/null || { say "scripts/hub_sync.py is not pushed to origin/$BRANCH"; exit 1; }
    fi
    if [ -n "$ATTACH" ]; then
        :  # the run is already going on the instance
    elif [ -n "$RESUME" ] && [ -n "$HUB_REPO" ]; then
        RESUME_STEP="$(hub_latest_resume_step)"
        [ -n "$RESUME_STEP" ] || { say "RESUME=1 but $HUB_REPO has no step_<n>.pt + resume_step_<n>.pt pair under $RUN_NAME/checkpoints"; exit 1; }
        say "will resume $RUN_NAME from step $RESUME_STEP, downloaded from $HUB_REPO"
    elif [ -n "$RESUME" ]; then
        RESUME_STEP="$(latest_resume_step "$LOCAL_DIR/artifacts/runs/$RUN_NAME")"
        [ -n "$RESUME_STEP" ] || { say "RESUME=1 but artifacts/runs/$RUN_NAME has no step_<n>.pt + resume_step_<n>.pt pair"; exit 1; }
        say "will resume $RUN_NAME from step $RESUME_STEP"
    else
        [ -e "$LOCAL_DIR/artifacts/runs/$RUN_NAME" ] && { say "artifacts/runs/$RUN_NAME already exists on the mac: change run_name, move it away, or RESUME=1"; exit 1; }
        if [ -n "$HUB_REPO" ] && [ -n "$(hub_run_exists)" ]; then
            say "$RUN_NAME already exists in $HUB_REPO: change run_name, delete it there, or RESUME=1"; exit 1
        fi
    fi
else
    CACHE="$(sed -n 's/^xlam_cache: *\([^ #]*\).*/\1/p' "$LOCAL_DIR/$BENCH_CONFIG")"
    RUN_NAME=""
    if [ -z "$ATTACH" ]; then
        for m in $MODELS; do
            [ -e "$LOCAL_DIR/eval/$m" ] && { say "eval/$m already exists on the mac: move it away first"; exit 1; }
            git -C "$LOCAL_DIR" show "origin/$BRANCH:configs/eval/models.yaml" | grep -q "name: $m\$" \
                || { say "no model named $m in the pushed configs/eval/models.yaml"; exit 1; }
        done
        if [ -n "$EXPORTS" ]; then
            [ -n "$EXPORT_REPO" ] && [ -n "${HF_WRITE_TOKEN:-}" ] || { say "EXPORTS needs EXPORT_REPO and HF_WRITE_TOKEN"; exit 1; }
            git -C "$LOCAL_DIR" cat-file -e "origin/$BRANCH:scripts/export_hf.py" 2>/dev/null || { say "scripts/export_hf.py is not pushed"; exit 1; }
            for e in $EXPORTS; do
                code="$(curl -s -o /dev/null -w '%{http_code}' -I -H "Authorization: Bearer $HF_WRITE_TOKEN" \
                    "https://huggingface.co/$EXPORT_REPO/resolve/main/${e%@*}/checkpoints/step_${e#*@}.pt")"
                case "$code" in 200|302) ;; *) say "${e%@*}/checkpoints/step_${e#*@}.pt not found in $EXPORT_REPO (http $code)"; exit 1 ;; esac
            done
        fi
    fi
fi
[ -f "$LOCAL_DIR/$CACHE/manifest.json" ] || { say "$CACHE/manifest.json not found on the mac: run prepare_xlam.py locally once, or fix the cache path"; exit 1; }
caffeinate -i -w $MAIN_PID &  # mac stays awake while this runs (plugged in, lid open)
####

#### RENT: OFFER if set, else the 5 cheapest matching offers in turn (an offer can be taken in the meantime)
LABEL="tcpt_${JOB}_${RUN_NAME:-eval}"  # set at creation: ATTACH checks it, so a wrong id can't touch another instance
if [ -n "$ATTACH" ]; then
    label="$(vastai show instance "$ATTACH" --raw 2>/dev/null | json "d.get('label') or ''" 2>/dev/null)"
    [ "$label" = "$LABEL" ] || { say "instance $ATTACH has label '$label', expected '$LABEL': wrong id, or JOB/CONFIG differ from the launch"; exit 1; }
    echo "$ATTACH" > "$STATE/id"; echo "reports/vast_${JOB}_$ATTACH" > "$STATE/out"
    offer="(attached)"
else
if [ -z "$OFFER" ]; then
    say "searching: $QUERY, gpu name ~ $GPU_NAMES"
    offers="$(vastai search offers "$QUERY" -o 'dph_total' --storage $DISK --raw 2>/dev/null)"
    keep="[o for o in d if __import__('re').search('$GPU_NAMES', o['gpu_name'])][:5]"
    OFFER="$(echo "$offers" | json "' '.join(str(o['id']) for o in $keep)")"
    [ -n "$OFFER" ] || { say "no offer matches"; exit 1; }
    echo "$offers" | json "'\n'.join(f\"  {o['id']}  {o['gpu_name']}  {o['gpu_ram']/1024:.0f} GB  \${o['dph_total']:.3f}/h\" for o in $keep)"
    rate="$(echo "$offers" | json "$keep[0]['dph_total']")"
    credit="$(vast_credit)"
    covers="$(minutes_covered "$credit" "$rate")"
    if [ -n "$covers" ]; then
        say "balance \$$credit covers ~$covers min at \$$rate/h (FAILSAFE_MIN $FAILSAFE_MIN)"
        [ "$covers" -ge $((SAVE_MARGIN_MIN + 30)) ] || { say "!!! balance too low to start: top up on cloud.vast.ai"; exit 1; }
        [ "$covers" -ge "$FAILSAFE_MIN" ] || say "!!! the balance may run out before the run ends: it will save and stop at ~$SAVE_MARGIN_MIN min left"
    fi
fi
for offer in $OFFER; do
    out="$(vastai create instance "$offer" --image "$IMAGE" --disk $DISK --ssh --direct --label "$LABEL" --raw 2>&1)"
    id="$(echo "$out" | json "d.get('new_contract') or ''" 2>/dev/null)"
    if [ -n "$id" ]; then echo "$id" > "$STATE/id"; echo "reports/vast_${JOB}_$id" > "$STATE/out"; break; fi
    say "offer $offer failed: $out"
done
fi
[ -n "$(get id)" ] || { say "could not rent"; exit 1; }
START=$(date +%s)
minutes() { echo $(( ($(date +%s) - START) / 60 )); }
say "instance $(get id) from offer $offer, failsafe at $(date -r $((START + FAILSAFE_MIN * 60)) +%H:%M)"
####

#### FAILSAFE: separate process, at FAILSAFE_MIN -> sync + destroy, then stops the main script
(
    trap - INT EXIT
    trap 'kill $nap 2>/dev/null; exit 0' TERM  # the main script kills it when it finishes first
    sleep $((FAILSAFE_MIN * 60)) >/dev/null 2>&1 &
    nap=$!
    wait $nap
    say "!!! FAILSAFE at $FAILSAFE_MIN min: sync + destroy"
    finish && kill -TERM $MAIN_PID
) &
echo $! > "$STATE/failsafe"
####

#### WAIT FOR THE INSTANCE, THEN SSH
while :; do
    status="$(vastai show instance "$(get id)" --raw 2>/dev/null | json "d.get('actual_status')" 2>/dev/null)"
    [ "$status" = running ] && break
    [ "$(minutes)" -ge $BOOT_TIMEOUT_MIN ] && { say "not running after $BOOT_TIMEOUT_MIN min ($status)"; exit 1; }
    say "status: ${status:-starting}"
    sleep 15 & wait $!
done
url="$(vastai ssh-url "$(get id)" 2>/dev/null)"  # ssh://root@HOST:PORT
url="${url#ssh://}"; url="${url#root@}"
echo "${url%:*}" > "$STATE/host"
echo "${url##*:}" > "$STATE/port"
say "to watch: ssh -i $KEY -p $(get port) root@$(get host)"
if [ "$JOB" = train ]; then
    say "   then: tail -F $SETUP_LOG $REMOTE_DIR/$(get out)/{prepare,pull,train,hub,watchdog}.out"
else
    # the step names run.sh uses: prepare, fetch, export_<run>_<step> for each EXPORTS, eval_<model> for each MODELS
    names="prepare fetch"
    for e in $EXPORTS; do names="$names export_${e%@*}_${e#*@}"; done
    for m in $MODELS; do names="$names eval_$m"; done
    say "   then: tail -F $SETUP_LOG $(for n in $names; do printf '%s ' "$REMOTE_DIR/$(get out)/$n.out"; done)"
fi
until remote true 2>/dev/null; do
    [ "$(minutes)" -ge $BOOT_TIMEOUT_MIN ] && { say "ssh not reachable after $BOOT_TIMEOUT_MIN min"; exit 1; }
    sleep 10 & wait $!
done
####

if [ -z "$ATTACH" ]; then  # attach: tokens, setup and launch were done by the first launch
#### HF TOKEN: through ssh stdin into the file huggingface_hub reads, never on a command line
printf '%s' "$HF_TOKEN" | remote 'mkdir -p ~/.cache/huggingface && umask 077 && cat > ~/.cache/huggingface/token' \
    || { say "could not write the hf token"; exit 1; }
####

if [ -n "$HUB_REPO" ] || [ -n "$EXPORTS" ]; then
    printf '%s' "$HF_WRITE_TOKEN" | remote "umask 077 && cat > $HUB_TOKEN_FILE" || { say "could not write the hf write token"; exit 1; }
fi
####

#### SET UP THE INSTANCE: tools, clone, packages, gpu check; stops at the first error (then finish destroys)
say "setting up"
OUT="$(get out)"
{ remote_vars REPO_URL BRANCH REMOTE_DIR OUT SETUP_LOG SYNC_TIMEOUT_MIN NUM_GPUS HUB_REPO; cat <<'SETUP'; } | remote bash -s
set -euo pipefail
export PATH="$HOME/.local/bin:$PATH"
exec > >(tee -a "$SETUP_LOG") 2>&1  # shown on the mac and written on the instance
step() { echo "[$(date +%H:%M:%S)] $*"; }

# tools the image may lack: git to clone, rsync to sync back, tmux to survive ssh drops, curl for uv
missing=""
for tool in git rsync tmux curl; do command -v $tool >/dev/null || missing="$missing $tool"; done
if [ -n "$missing" ]; then
    step "installing$missing"
    apt-get update -q && DEBIAN_FRONTEND=noninteractive apt-get install -y -q $missing ca-certificates
fi
command -v uv >/dev/null || { step "installing uv"; curl -LsSf https://astral.sh/uv/install.sh | sh; }

step "cloning $REPO_URL ($BRANCH)"
git clone --branch "$BRANCH" "$REPO_URL" "$REMOTE_DIR"
cd "$REMOTE_DIR"
mkdir -p "$OUT"
git rev-parse HEAD > "$OUT/commit.txt"
step "uv sync: python + packages, 4-5 GB"
timeout "${SYNC_TIMEOUT_MIN}m" uv sync --locked || { step "uv sync failed or took over $SYNC_TIMEOUT_MIN min"; exit 1; }
step "checking the gpu"
uv run python -c "import torch; n = torch.cuda.device_count(); assert n == $NUM_GPUS, f'expected $NUM_GPUS gpus, found {n}'; print(torch.__version__, torch.version.cuda, n, 'x', torch.cuda.get_device_name(0))" | tee "$OUT/gpu.txt"
{ nvidia-smi; nvidia-smi topo -m; } >> "$OUT/gpu.txt"  # topo: NV# between the gpus = nvlink
if [ -n "$HUB_REPO" ]; then
    # the watchdog destroys this instance with vast's per-instance key; check it works before paying for a run
    step "checking the instance can destroy itself"
    CONTAINER_ID="$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_ID=//p')"
    CONTAINER_API_KEY="$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^CONTAINER_API_KEY=//p')"
    [ -n "$CONTAINER_ID" ] && [ -n "$CONTAINER_API_KEY" ] || { step "no CONTAINER_ID / CONTAINER_API_KEY in the container's environment"; exit 1; }
    # vast's rest api with curl: the vastai cli would need building (no wheels for this python, no compiler here)
    code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 30 -H "Authorization: Bearer $CONTAINER_API_KEY" "https://console.vast.ai/api/v0/instances/$CONTAINER_ID/")"
    [ "$code" = 200 ] || { step "the per-instance vast key was refused (http $code)"; exit 1; }
fi
SETUP
[ $? -eq 0 ] || { say "setup failed"; exit 1; }
say "setup done at +$(minutes) min: $(remote "head -1 $REMOTE_DIR/$OUT/gpu.txt" 2>/dev/null)"
####

#### RESUME: upload the run folder with only the checkpoint to continue from (about 16 GB)
if [ -n "$RESUME" ] && [ -z "$HUB_REPO" ]; then
    say "uploading artifacts/runs/$RUN_NAME at step $RESUME_STEP"
    remote "mkdir -p $REMOTE_DIR/artifacts/runs/$RUN_NAME" || { say "upload failed"; exit 1; }
    rsync -a -e "ssh $SSH_OPTS -p $(get port)" \
        --include='checkpoints/' --include="checkpoints/step_$RESUME_STEP.pt" --include="checkpoints/resume_step_$RESUME_STEP.pt" \
        --exclude='checkpoints/*' --exclude='*.tmp' \
        "$LOCAL_DIR/artifacts/runs/$RUN_NAME/" "root@$(get host):$REMOTE_DIR/artifacts/runs/$RUN_NAME/" \
        || { say "upload failed"; exit 1; }
    say "upload done at +$(minutes) min"
fi
####

#### RUN in tmux (survives ssh drops): data, then the job's commands; stops at the first error
# STAGE = what runs now, FAILED = what broke, DONE = all finished
{ remote_vars REMOTE_DIR OUT DATA_CONFIG BENCH_CONFIG CACHE MODELS BATCH_SIZE TOKEN_BUDGET JOB CONFIG NUM_GPUS RESUME RUN_NAME HUB_REPO HUB_TOKEN_FILE SETUP_LOG FAILSAFE_MIN GRACE_MIN SAVE_MARGIN_MIN END_MIN EXPORTS EXPORT_REPO; cat <<'LAUNCH'; } | remote bash -s
set -euo pipefail
cd "$REMOTE_DIR"
declare -p REMOTE_DIR OUT DATA_CONFIG BENCH_CONFIG CACHE MODELS BATCH_SIZE TOKEN_BUDGET JOB CONFIG NUM_GPUS RESUME RUN_NAME HUB_REPO HUB_TOKEN_FILE SETUP_LOG FAILSAFE_MIN GRACE_MIN SAVE_MARGIN_MIN END_MIN EXPORTS EXPORT_REPO > "$OUT/env.sh"
cp "$SETUP_LOG" "$OUT/setup.out" 2>/dev/null || true  # so it reaches the hub repo with the other logs
[ -n "$RUN_NAME" ] && rm -f "artifacts/runs/$RUN_NAME/STOP_REQUESTED" "artifacts/runs/$RUN_NAME/STOPPED"  # a resumed run starts clean
cat > "$OUT/run.sh" <<'RUN'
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
RUN
cat > "$OUT/watchdog.sh" <<'WATCHDOG'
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
        # restart the clock when the log goes back (a resume trims the pulled log to the checkpoint)
        if [ -z "$s0" ] || [ "$step" -lt "$s0" ]; then s0=$step; t0=$now; fi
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
WATCHDOG
tmux new -d -s eval "bash $OUT/run.sh"
if [ "$JOB" = train ]; then tmux new -d -s watchdog "bash $OUT/watchdog.sh > $OUT/watchdog.out 2>&1"; fi
LAUNCH
[ $? -eq 0 ] || { say "launch failed"; exit 1; }
if [ "$JOB" = train ]; then say "running: data, then torchrun on $CONFIG"; else say "running: data, benchmarks, then $MODELS"; fi
####
else
    say "attached: watching what runs on instance $ATTACH"
fi

#### WATCH: stop when DONE or FAILED; train: copy the run folder at every check
# ssh down: ask vast; stop if the instance isn't running anymore, or after UNREACHABLE_MIN while it says running
fails=0
last_ckpt=""
result=""
while :; do
    sleep "$POLL_S" & wait $!
    if flag="$(remote "cd $REMOTE_DIR/$OUT && { test -f DONE && echo done; } || { test -f FAILED && echo failed; } || { tmux has-session -t eval 2>/dev/null && echo running; } || echo died" 2>/dev/null)"; then
        fails=0
        case "$flag" in
            done)   say "all done"; result=ok; break ;;
            failed) say "!!! failed: $(remote "cat $REMOTE_DIR/$OUT/FAILED" 2>/dev/null)"; break ;;
            died)   say "!!! the run stopped without DONE or FAILED"; break ;;
        esac
        stage="$(remote "cat $REMOTE_DIR/$OUT/STAGE" 2>/dev/null)"
        # tqdm rewrites its line with \r: keep the last version
        last="$(remote "tail -c 400 $REMOTE_DIR/$OUT/$stage.out 2>/dev/null | tr '\r' '\n' | grep -v '^\s*$' | tail -1" 2>/dev/null)"
        say "+$(minutes) min | $stage | ${last:0:160}"
        if [ "$JOB" = train ]; then
            budget_check
            sync_back >/dev/null 2>&1 || say "copy to the mac failed this time, retrying at the next check"
            if [ -n "$HUB_REPO" ]; then ckpt="$(hub_latest_resume_step)"; where="in $HUB_REPO"; else ckpt="$(latest_resume_step "$LOCAL_DIR/artifacts/runs/$RUN_NAME")"; where="on the mac"; fi
            if [ -n "$ckpt" ] && [ "$ckpt" != "$last_ckpt" ]; then say "$where: checkpoint of step $ckpt, ready to resume from"; last_ckpt="$ckpt"; fi
        fi
    else
        fails=$((fails + 1))
        status="$(vast_status)"
        say "ssh failed ($fails), vast says: $status"
        # "unknown" = vast itself not reachable: likely the mac's own network (a bag, a train): keep waiting
        case "$status" in
            running|unknown) ;;
            gone) say "the instance is gone: it destroyed itself (run ended or its failsafe), or was destroyed by hand${HUB_REPO:+; results in $HUB_REPO}"; break ;;
            *) say "!!! the instance is $status: giving up"; break ;;
        esac
        [ "$status" = running ] && [ $((fails * POLL_S)) -ge $((UNREACHABLE_MIN * 60)) ] && { say "!!! no ssh for $UNREACHABLE_MIN min although vast says running: giving up"; break; }
    fi
done
####

#### END
[ "$result" = ok ] || remote "tail -n 30 $REMOTE_DIR/$OUT/\$(cat $REMOTE_DIR/$OUT/STAGE).out" 2>/dev/null
finish
stop_failsafe
if [ "$JOB" = train ]; then RESULTS="artifacts/runs/$RUN_NAME/"; else RESULTS="eval/"; fi
if [ "$JOB" = train ] && [ "$result" != ok ]; then
    if [ -n "$HUB_REPO" ]; then ckpt="$(hub_latest_resume_step)"; else ckpt="$(latest_resume_step "$LOCAL_DIR/artifacts/runs/$RUN_NAME")"; fi
    [ -n "$ckpt" ] && say "to continue from step $ckpt: JOB=train RESUME=1 ${HUB_REPO:+HUB_REPO=$HUB_REPO }CONFIG=$CONFIG DATA_CONFIG=$DATA_CONFIG scripts/vastai_run.sh"
fi
say "done in $(minutes) min, results in $RESULTS and $OUT/"
[ "$result" = ok ]
####