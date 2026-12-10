import argparse
import json
import time
from pathlib import Path

from huggingface_hub import CommitOperationAdd, HfApi, hf_hub_download

# keeps a training run's folder in a private hugging face repo, under <run_name>/, straight from the instance
#   push: runs next to the training, uploads new files as they appear, stops after a last pass once --until exists
#   pull: downloads a run's logs and its newest checkpoint into a run folder, to resume on a new instance
# checkpoints/step_<n>.pt are all kept; only the newest checkpoints/resume_step_<n>.pt is kept, and the repo's
# history is squashed after each new one: a git repo keeps deleted files in its history, which would fill the storage

STATE_FILE = ".hub_sync.json"  # what was uploaded already: path -> [size, mtime]
LOG_EVERY_S = 300              # small files (logs) at most every 5 min: one commit each time


#### HELPERS
def read_token(token_file: str) -> str:
    token = Path(token_file).read_text().strip()
    if not token:
        raise ValueError(f"{token_file} is empty")
    return token


def step_of(name: str) -> int:
    # checkpoints/step_875.pt -> 875, checkpoints/resume_step_875.pt -> 875
    return int(Path(name).stem.split("_")[-1])


def latest_pair(paths: list[str]) -> int | None:
    # newest step whose weights and resume state are both in paths (paths relative to the run folder)
    names = set(paths)
    steps = [step_of(p) for p in names if p.startswith("checkpoints/resume_step_") and p.endswith(".pt")]
    steps = [n for n in steps if f"checkpoints/step_{n}.pt" in names]
    return max(steps) if steps else None


def remote_run_files(api: HfApi, repo: str, run_name: str) -> list[str]:
    # the run's files in the repo, relative to <run_name>/
    prefix = f"{run_name}/"
    return [p[len(prefix):] for p in api.list_repo_files(repo) if p.startswith(prefix)]
####


#### PUSH
def changed_files(run_dir: Path, state: dict) -> list[str]:
    # finished files that are new or changed since their last upload; .tmp files are still being written
    changed = []
    for path in sorted(run_dir.rglob("*")):
        rel = path.relative_to(run_dir).as_posix()
        if not path.is_file() or rel == STATE_FILE or path.name.endswith(".tmp"):
            continue
        stat = path.stat()
        if state.get(rel) != [stat.st_size, stat.st_mtime_ns]:
            changed.append(rel)
    return changed


def push_once(api: HfApi, repo: str, run_dir: Path, state: dict, upload_logs: bool) -> bool:
    # one pass: checkpoints first (weights, then resume state), then the small files; returns True if a log upload ran
    run_name = run_dir.name
    changed = changed_files(run_dir, state)
    weights = sorted([p for p in changed if p.startswith("checkpoints/step_")], key=step_of)
    resumes = sorted([p for p in changed if p.startswith("checkpoints/resume_step_")], key=step_of)
    small = [p for p in changed if not p.startswith("checkpoints/")]

    for rel in weights + resumes:  # a resume state is only useful once its weights are up
        local = run_dir / rel
        if not local.exists():  # an older resume state deleted by the training in the meantime
            continue
        stat = local.stat()
        print(f"uploading {rel} ({stat.st_size / 1e9:.1f} GB)", flush=True)
        api.upload_file(path_or_fileobj=str(local), path_in_repo=f"{run_name}/{rel}", repo_id=repo,
                        commit_message=f"{run_name}: {rel}")
        state[rel] = [stat.st_size, stat.st_mtime_ns]
        save_state(run_dir, state)

    if resumes:
        # keep only the newest resume state in the repo, then squash the history so the old ones stop counting
        newest = f"checkpoints/resume_step_{step_of(resumes[-1])}.pt"
        old = [p for p in remote_run_files(api, repo, run_name)
               if p.startswith("checkpoints/resume_step_") and p != newest]
        for rel in old:
            api.delete_file(path_in_repo=f"{run_name}/{rel}", repo_id=repo, commit_message=f"{run_name}: drop {rel}")
            state.pop(rel, None)
        if old:
            api.super_squash_history(repo_id=repo, commit_message="squashed: only the newest resume state is kept")
            print(f"dropped {len(old)} older resume state(s), history squashed", flush=True)
        save_state(run_dir, state)

    if small and upload_logs:
        operations, stats = [], {}
        for rel in small:
            local = run_dir / rel
            stats[rel] = [local.stat().st_size, local.stat().st_mtime_ns]  # before reading: a later write shows as changed again
            operations.append(CommitOperationAdd(path_in_repo=f"{run_name}/{rel}", path_or_fileobj=local.read_bytes()))
        api.create_commit(repo_id=repo, operations=operations, commit_message=f"{run_name}: logs")
        state.update(stats)
        save_state(run_dir, state)
        return True
    return False


def load_state(run_dir: Path) -> dict:
    path = run_dir / STATE_FILE
    return json.loads(path.read_text()) if path.exists() else {}


def save_state(run_dir: Path, state: dict):
    path = run_dir / STATE_FILE
    tmp = path.with_name(STATE_FILE + ".tmp")
    tmp.write_text(json.dumps(state))
    tmp.replace(path)


def push(run_dir: Path, repo: str, token_file: str, until: Path, interval_s: int):
    # loops next to the training; a failed pass (network, hub) is retried at the next one, never stops the training
    api = HfApi(token=read_token(token_file))
    last_logs = 0.0
    while True:
        finishing = until.exists()  # checked before the pass, so the last pass sees every file the training wrote
        if run_dir.exists():
            try:
                state = load_state(run_dir)
                due = finishing or time.time() - last_logs >= LOG_EVERY_S
                if push_once(api, repo, run_dir, state, upload_logs=due):
                    last_logs = time.time()
            except Exception as e:
                print(f"push failed, retrying in {interval_s}s: {type(e).__name__}: {e}", flush=True)
                if finishing:
                    time.sleep(interval_s)
                    continue  # the last pass must succeed: keep trying (the mac's failsafe still bounds the time)
        if finishing:
            print("last pass done", flush=True)
            return
        time.sleep(interval_s)
####


#### PULL
def pull(run_name: str, repo: str, token_file: str, run_dir: Path):
    # logs + the newest weights/resume pair, into run_dir; older weights stay in the repo only
    token = read_token(token_file)
    api = HfApi(token=token)
    files = remote_run_files(api, repo, run_name)
    step = latest_pair(files)
    if step is None:
        raise FileNotFoundError(f"No checkpoint pair for {run_name} in {repo}: needs step_<n>.pt and resume_step_<n>.pt")
    wanted = [p for p in files if not p.startswith("checkpoints/")]
    wanted += [f"checkpoints/step_{step}.pt", f"checkpoints/resume_step_{step}.pt"]
    run_dir.mkdir(parents=True, exist_ok=True)
    for rel in wanted:
        print(f"downloading {rel}", flush=True)
        hf_hub_download(repo_id=repo, filename=f"{run_name}/{rel}", local_dir=run_dir.parent, token=token)
    # what is already in the repo doesn't need pushing again
    state = {rel: [(run_dir / rel).stat().st_size, (run_dir / rel).stat().st_mtime_ns] for rel in wanted}
    save_state(run_dir, state)
    print(f"pulled {run_name} at step {step}", flush=True)
####


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Keep a run folder in a private hugging face repo")
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("push")
    p.add_argument("run_dir")
    p.add_argument("repo")
    p.add_argument("--token-file", required=True)
    p.add_argument("--until", required=True, help="stop after a last pass once this file exists")
    p.add_argument("--interval", type=int, default=60)
    p = sub.add_parser("pull")
    p.add_argument("run_name")
    p.add_argument("repo")
    p.add_argument("run_dir")
    p.add_argument("--token-file", required=True)
    args = parser.parse_args()

    if args.command == "push":
        push(Path(args.run_dir), args.repo, args.token_file, Path(args.until), args.interval)
    else:
        pull(args.run_name, args.repo, args.token_file, Path(args.run_dir))
