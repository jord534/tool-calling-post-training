import argparse
import copy
import json
import shutil
import subprocess
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import torch
import yaml
from datasets import load_from_disk
from huggingface_hub import hf_hub_download
from transformers import AutoModelForCausalLM

from tool_calling_post_training.load import get_tokenizer

# step 3.6: a training checkpoint -> a hugging face model folder that eval_model.py loads like b0 or ref
#   artifacts/export/<run>_epoch<k>/ : bf16 weights (safetensors), tokenizer, export.json (source run, step, commit, check)
# the checkpoint comes from the run folder on this machine, or from the hub repo the training uploaded it to (--hub-repo)
# check: the training model (fp32 checkpoint) and the reloaded export (bf16) on one fixed batch of validation examples,
#        same next-token choices and probabilities within bf16 noise; tolerances fixed here, before looking
# usage: uv run python scripts/export_hf.py sft_xlam_s0 3500 --hub-repo jord534/tool-calling-checkpoints

REPO_ROOT = Path(__file__).resolve().parent.parent
CHECK_EXAMPLES = 8           # validation examples in the fixed batch
MIN_ARGMAX_AGREEMENT = 0.99  # share of answer tokens where both models pick the same next token
MAX_PROB_DIFF = 0.05         # largest difference of a next-token probability between the two models


#### SOURCES
def fetch(run: str, rel: str, hub_repo: str | None) -> Path:
    # artifacts/runs/<run>/<rel> if it is here, else downloaded from the hub repo into the same place
    local = REPO_ROOT / "artifacts" / "runs" / run / rel
    if local.exists():
        return local
    if not hub_repo:
        raise FileNotFoundError(f"{local} not found, and no --hub-repo to download it from")
    print(f"downloading {run}/{rel} from {hub_repo}")
    return Path(hf_hub_download(repo_id=hub_repo, filename=f"{run}/{rel}", local_dir=REPO_ROOT / "artifacts" / "runs"))


def export_name(run: str, step: int, cfg: dict) -> str:
    # <run>_epoch<k> for the epoch checkpoints (as the guide names them), <run>_step<n> otherwise
    every = cfg["train"]["checkpoint_every"]
    return f"{run}_epoch{step // every}" if step % every == 0 else f"{run}_step{step}"
####


#### CHECK
@torch.no_grad()
def check_export(trained, export_dir: Path, cache_dir: Path, device: torch.device) -> dict:
    # the same fixed batch through both models; compared on the answer tokens only (the ones training learned)
    exported = AutoModelForCausalLM.from_pretrained(export_dir, dtype=torch.bfloat16).to(device).eval()
    rows = load_from_disk(str(cache_dir / "val")).select(range(CHECK_EXAMPLES))
    agree, total, max_diff = 0, 0, 0.0
    for row in rows:
        ids = torch.tensor([row["input_ids"]], device=device)
        labels = torch.tensor([row["labels"]], device=device)
        p_trained = torch.softmax(trained(input_ids=ids).logits.float(), dim=-1)[:, :-1]
        p_export = torch.softmax(exported(input_ids=ids).logits.float(), dim=-1)[:, :-1]
        answer = labels[:, 1:] != -100  # position t predicts token t + 1
        agree += (p_trained.argmax(-1) == p_export.argmax(-1))[answer].sum().item()
        total += answer.sum().item()
        max_diff = max(max_diff, (p_trained - p_export).abs()[answer].max().item())
    result = {
        "examples": CHECK_EXAMPLES,
        "answer_tokens": total,
        "argmax_agreement": agree / total,
        "max_prob_diff": max_diff,
        "tolerances": {"min_argmax_agreement": MIN_ARGMAX_AGREEMENT, "max_prob_diff": MAX_PROB_DIFF},
    }
    result["passed"] = result["argmax_agreement"] >= MIN_ARGMAX_AGREEMENT and max_diff <= MAX_PROB_DIFF
    return result
####


#### EXPORT
def export(run: str, step: int, hub_repo: str | None, overwrite: bool) -> Path:
    with open(fetch(run, "config.yaml", hub_repo)) as f:
        cfg = yaml.safe_load(f)
    model_id, revision = cfg["model"]["model_id"], cfg["model"]["revision"]
    out_dir = REPO_ROOT / "artifacts" / "export" / export_name(run, step, cfg)
    if out_dir.exists() and not overwrite:
        raise FileExistsError(f"{out_dir} already exists: pass --overwrite to replace it")
    weights_path = fetch(run, f"checkpoints/step_{step}.pt", hub_repo)

    # the training model: base architecture at its pinned revision, then the checkpoint's fp32 weights
    device = torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu")  # the mac's mps has no bf16
    model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision, dtype=torch.float32)
    model.load_state_dict(torch.load(weights_path, map_location="cpu"))  # strict: every weight must match
    model.to(device).eval()
    tokenizer = get_tokenizer(model_id, revision)

    # write next to the final folder, rename when complete: never a half-written export under the real name
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=out_dir.parent, prefix=f".{out_dir.name}.tmp-"))
    try:
        bf16 = copy.deepcopy(model).to(torch.bfloat16)  # a copy: the fp32 model stays as trained, for the check
        bf16.save_pretrained(tmp_dir)                    # bf16, like b0 and ref are evaluated: half the size
        del bf16
        tokenizer.save_pretrained(tmp_dir)
        check = check_export(model, tmp_dir, REPO_ROOT / cfg["data"]["cache"], device)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()
        info = {
            "run": run, "step": step, "source": hub_repo or "local", "base_model": model_id, "base_revision": revision,
            "commit": commit, "created_at": datetime.now(timezone.utc).isoformat(), "check": check,
        }
        (tmp_dir / "export.json").write_text(json.dumps(info, indent=2) + "\n")
        if out_dir.exists():
            shutil.rmtree(out_dir)
        tmp_dir.replace(out_dir)
    except BaseException:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise

    print(f"check: argmax agreement {check['argmax_agreement']:.4f} (>= {MIN_ARGMAX_AGREEMENT}), "
          f"max prob diff {check['max_prob_diff']:.4f} (<= {MAX_PROB_DIFF}) on {check['answer_tokens']} answer tokens")
    if not check["passed"]:
        raise SystemExit(f"export check FAILED for {out_dir}: do not evaluate it")
    print(f"written to {out_dir}")
    return out_dir
####


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Export a training checkpoint as a bf16 hugging face model folder")
    parser.add_argument("run", help="run name, e.g. sft_xlam_s0")
    parser.add_argument("step", type=int, help="checkpoint step, e.g. 3500")
    parser.add_argument("--hub-repo", default=None, help="where the checkpoint is, if not in artifacts/runs/<run>/")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args()
    export(args.run, args.step, args.hub_repo, args.overwrite)
