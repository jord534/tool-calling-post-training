import json
import shutil
import yaml
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import torch
import random
import math
import numpy as np
from torch.nn.parallel import DistributedDataParallel
import time
from contextlib import nullcontext

from tool_calling_post_training.evaluate import score_calls
from tool_calling_post_training.tools import convert_to_xlam_tool
from tool_calling_post_training.generate import render_prompts, generate_answers
from tool_calling_post_training.distributed import(
    sum_accross_gpus,
    max_accross_gpus,
    wait_for_all,
    
)

def get_optimizer_and_lr_scheduler(model, lr, weight_decay, warmup_step, total_steps):
    params = model.parameters()
    active_parms = [p for p in params if p.requires_grad]
    is_cuda = active_parms[0].is_cuda
    optimizer =  torch.optim.AdamW(
        params=active_parms,
        lr = lr,
        weight_decay=weight_decay,
        fused=is_cuda, # this saves memory on DDP runs but prevents differentiate through the optimize step, we do not need that
    )
    multiplier = lambda step: (step< warmup_step)*((step+1)/warmup_step) + (step>=warmup_step)* 0.5 * (1+math.cos(math.pi*(step- warmup_step)/(total_steps - warmup_step)))
    lr_scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=multiplier)

    return optimizer, lr_scheduler


def set_seed(seed: int):
    # every source of randomness depends on the seed: data order, dropout
    random.seed(seed) # python's core randomness
    np.random.seed(seed) # numpy core randomness
    torch.manual_seed(seed) # torch on cpu (also seeds the gpus)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed) # every gpu, explicitly
    return None

def training_step(
        model: DistributedDataParallel,
        micro_batches: list, 
        optimizer: torch.optim.AdamW, 
        scheduler: torch.optim.lr_scheduler.LambdaLR, 
        max_grad_norm: float, 
        use_autocast: bool, # to enable mixed precision for a quick forward pass and accurate loss and grad
        world_size: int,
        fsdp: bool = False,
    ):
    
    model.train() # make sure the model is in train mode
    device = next(model.parameters()).device # a ddp wrapper has no .device: ask a parameter

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device) 
        torch.cuda.synchronize() # wait for previous GPU work to finish

    start = time.perf_counter()

    optimizer.zero_grad()

    learned_tokens = sum([batch["n_learned"] for batch in micro_batches])
    total_tokens = sum([batch["n_tokens"] for batch in micro_batches])
    total_loss = 0
    if world_size > 1:
        learned_tokens = sum_accross_gpus(learned_tokens, device) # for DDP we will compute the average loss over all tokens involved accross GPUs

    for i, batch in enumerate(micro_batches):
        model_sync_condition = get_context(model, i, len(micro_batches), world_size, fsdp) # handle gradient syncing behaviour
        with model_sync_condition:
            labels = batch["labels"].to(device)
            input_ids = batch["input_ids"].to(device)
            attn_mask = batch["attention_mask"].to(device)
            with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled = use_autocast): # mixed precision
                model_output = model(input_ids=input_ids, attention_mask = attn_mask) # forward pass
            logits = model_output.logits
            loss = get_loss(logits, labels, learned_tokens)
            total_loss += loss.item() 
            (loss*world_size).backward() # the backward pass should account for the whole loss from the whole world
    
    grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm)
    # checking the grad and the loss are < inf:
    if not torch.isfinite(grad_norm) :
        raise ValueError(f"The gradient exploded: {grad_norm.item()}.")
    if not math.isfinite(total_loss):
        raise ValueError(f"The loss has exploded: {total_loss}.")

    lr = optimizer.param_groups[0]["lr"]

    optimizer.step()
    scheduler.step()
    step = scheduler.last_epoch
    if device.type == "cuda":
        torch.cuda.synchronize()
    step_time = time.perf_counter() - start

    peak_mem = torch.cuda.max_memory_allocated(device) / 1e9 if device.type == "cuda" else None

    return {
        "step": step,
        "loss": total_loss,
        "grad_norm": grad_norm.item(),
        "lr": lr,
        "tokens": total_tokens,
        "learned_tokens": learned_tokens,
        "step_time_s": step_time, # diagnostics
        "peak_memory_gb": peak_mem, # diagnostics
    }

def get_context(model: DistributedDataParallel,
                i: int,
                n_micro_batches: int,
                world_size: int,
                fsdp: bool
    ):
    if world_size == 1 or i == n_micro_batches - 1:  # either no parallel or final micro batch (where gradients need syncing between GPUs)
        if fsdp:
            model.set_requires_gradient_sync(True)
        return nullcontext()
    if i < n_micro_batches - 1: # either DDP or FSDP with gradient syncing left for the final micro batch only to prevent repeated syncing
        if fsdp:
            model.set_requires_gradient_sync(False)
            return nullcontext()
        return model.no_sync() # ddp case


def get_loss(logits, labels, n_learned):
    # cross entropy of logits and labels
    
    # B, length, vocab_size: logits
    # B, length: labels

    # the last logits in dim = 1 does not have a label
    # the first label in dim = 1 does not have a logit
    # we drop both these
    logits = logits[:, :-1, :]
    labels = labels[:, 1:]

    ## compute the cross entropy directly:
    # we ignore elements whose labels are -100 (padding)
    # also the .cross_entropy expects the first dim to be rows of the second dim which is vocab size
    # so let's reshape by flattening
    B, l, v = logits.shape
    B, l = labels.shape
    logits = torch.reshape(logits, (B*l, v)).float() # logits.float() bumping precision to fp32 from bf16 to avoid loss
    labels = torch.reshape(labels, (B*l,))
    loss = torch.nn.functional.cross_entropy(logits, labels, ignore_index=-100, reduction="sum") / n_learned

    return loss


#### RUN FOLDER, EPOCHS, LOG
def start_run(cfg: dict, config_path: str, rank: int, runs_root: Path) -> Path:
    # artifacts/runs/<run_name>/ with a copy of the config and what produced the run; never overwritten
    run_dir = Path(runs_root) / cfg["run_name"]
    if rank == 0:
        if run_dir.exists():
            raise FileExistsError(f"{run_dir} already exists: change run_name or move the old run")
        run_dir.mkdir(parents=True)
        shutil.copy(config_path, run_dir / "config.yaml")
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(config_path).resolve().parent, capture_output=True, text=True).stdout.strip()
        manifest = {
            "run_name": cfg["run_name"],
            "commit": commit,
            "data_cache": cfg["data"]["cache"],
            "started_at": datetime.now(timezone.utc).isoformat(),
            "world_size": torch.distributed.get_world_size() if torch.distributed.is_initialized() else 1,
            "torch": torch.__version__,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
        }
        with open(run_dir / "run.json", "w") as f:
            json.dump(manifest, f, indent=2)
    wait_for_all()  # the other gpus wait until the folder exists
    return run_dir


def get_epoch_counts(n_micro_batches_per_epoch: int, total_steps: int, accumulation_steps: int) -> tuple[int, float]:
    # enough epochs to serve total_steps x accumulation_steps micro-batches; steps per epoch for the log
    if n_micro_batches_per_epoch == 0:
        raise ValueError("No full micro-batch per gpu: fewer rows than micro_batch_size x gpus")
    n_epochs = math.ceil(total_steps * accumulation_steps / n_micro_batches_per_epoch)
    return n_epochs, n_micro_batches_per_epoch / accumulation_steps


def write_log(log: dict, run_dir: Path, rank: int, total_steps: int, steps_per_epoch: float, step_times: list):
    # rank 0 appends one json line per step to log.jsonl and prints a short line with the eta
    if rank != 0:
        return
    log["epoch"] = log["step"] / steps_per_epoch
    with open(run_dir / "log.jsonl", "a") as f:
        f.write(json.dumps(log) + "\n")
    recent = step_times[-20:]
    eta_min = (total_steps - log["step"]) * sum(recent) / len(recent) / 60
    print(f"step {log['step']}/{total_steps} | epoch {log['epoch']:.2f} | loss {log['loss']:.4f} | "
          f"grad {log['grad_norm']:.2f} | lr {log['lr']:.2e} | learned {log['learned_tokens']}/{log['tokens']} | "
          f"{log['step_time_s']:.2f}s | eta {eta_min:.0f} min")
####


#### VALIDATION AND CHECKPOINTS
def unwrap(model):
    # the model inside the ddp wrapper: generation, saving and plain forward passes use it
    return model.module if isinstance(model, DistributedDataParallel) else model


@torch.no_grad()
def get_val_loss(model, val_loader, use_autocast: bool) -> float:
    # loss on the tokenized val split: every gpu takes its shard, then sums are added across gpus
    module = unwrap(model).eval()
    device = next(module.parameters()).device
    loss_sum, n_learned = 0.0, 0
    for batch in val_loader:
        labels = batch["labels"].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
            logits = module(input_ids=batch["input_ids"].to(device), attention_mask=batch["attention_mask"].to(device)).logits
        loss_sum += get_loss(logits, labels, 1).item()  # n_learned = 1: the sum, divided below
        n_learned += batch["n_learned"]
    loss_sum = sum_accross_gpus(loss_sum, device)
    n_learned = sum_accross_gpus(n_learned, device)
    return loss_sum / n_learned


@torch.no_grad()
def get_val_exact_match(model, tokenizer, val_items: list[dict], system_message: str,
                        max_new_tokens: int, batch_size: int, use_autocast: bool) -> dict:
    # the baseline evaluation's functions on the first rows of raw/val: greedy answers, scored like the xlam test
    module = unwrap(model)
    device = next(module.parameters()).device
    prompts = render_prompts(val_items, tokenizer, system_message)
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_autocast):
        texts = generate_answers(module, tokenizer, prompts, batch_size, max_new_tokens, show_progress=False)
    scores = [score_calls(text, item["reference"], convert_to_xlam_tool(item["tools"])) for item, text in zip(val_items, texts)]
    n = len(scores)
    return {
        "val_exact_match": sum(s["exact_match"] for s in scores) / n,
        "val_name_match": sum(s["name_match"] for s in scores) / n,
        "val_parse_ok": sum(s["parse_ok"] for s in scores) / n,
    }


def run_validation(model, step: int, val_loader, val_items: list[dict], tokenizer, system_message: str,
                   val_cfg: dict, use_autocast: bool, rank: int, run_dir: Path):
    # every gpu: val loss; gpu 0 only: exact match, the others wait at the barrier; then back to training
    start = time.perf_counter()
    record = {"step": step, "val_loss": get_val_loss(model, val_loader, use_autocast)}
    if rank == 0:
        record.update(get_val_exact_match(model, tokenizer, val_items, system_message,
                                          val_cfg["max_new_tokens"], val_cfg["batch_size"], use_autocast))
    wait_for_all()
    unwrap(model).train()
    record["val_time_s"] = time.perf_counter() - start
    if rank == 0:
        with open(run_dir / "val.jsonl", "a") as f:
            f.write(json.dumps(record) + "\n")
        print(f"val step {step} | loss {record['val_loss']:.4f} | exact match {record['val_exact_match']:.3f} | "
              f"parse ok {record['val_parse_ok']:.3f} | {record['val_time_s']:.0f}s")
    return record


def save_checkpoint(model, optimizer, scheduler, step: int, rank: int, run_dir: Path):
    # gpu 0 saves, the others wait:
    #   checkpoints/step_<n>.pt         fp32 weights of the unwrapped model (no "module." prefix), kept for every checkpoint
    #   checkpoints/resume_step_<n>.pt  optimizer, scheduler, step and random states: only the latest one is kept
    # each file is written in full under a .tmp name, then renamed: never a half-written checkpoint
    if rank == 0:
        ckpt_dir = run_dir / "checkpoints"
        ckpt_dir.mkdir(exist_ok=True)
        save_atomic(unwrap(model).state_dict(), ckpt_dir / f"step_{step}.pt")
        resume_state = {
            "step": step,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict(),
            "random": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            },
        }
        save_atomic(resume_state, ckpt_dir / f"resume_step_{step}.pt")
        for old in ckpt_dir.glob("resume_step_*.pt"):  # the optimizer state is 2x the weights: keep only the newest
            if old.name != f"resume_step_{step}.pt":
                old.unlink()
        print(f"checkpoint saved: step {step}")
    wait_for_all()


def save_atomic(obj, path: Path):
    tmp_path = path.with_name(path.name + ".tmp")
    torch.save(obj, tmp_path)
    tmp_path.replace(path)


def find_resume_step(run_dir: Path) -> int:
    # the newest step with both its weights and its resume state
    ckpt_dir = run_dir / "checkpoints"
    steps = [int(p.stem.removeprefix("resume_step_")) for p in ckpt_dir.glob("resume_step_*.pt")]
    steps = [n for n in steps if (ckpt_dir / f"step_{n}.pt").exists()]
    if not steps:
        raise FileNotFoundError(f"No checkpoint to resume from in {ckpt_dir}: needs step_<n>.pt and resume_step_<n>.pt")
    return max(steps)


def resume_run(cfg: dict, config_path: str, rank: int, runs_root: Path) -> tuple[Path, int]:
    # the run folder of an interrupted run: same config, logs cut back to the checkpoint, the resume noted in run.json
    run_dir = Path(runs_root) / cfg["run_name"]
    if not run_dir.exists():
        raise FileNotFoundError(f"{run_dir} does not exist: nothing to resume")
    with open(run_dir / "config.yaml") as f:
        saved_cfg = yaml.safe_load(f)
    if saved_cfg != cfg:
        raise ValueError(f"{config_path} differs from the config the run started with ({run_dir / 'config.yaml'}): a resumed run must use the same one")
    step = find_resume_step(run_dir)
    if rank == 0:
        for name in ["log.jsonl", "val.jsonl"]:  # lines after the checkpoint were lost with the old instance: drop them
            path = run_dir / name
            if path.exists():
                kept = [line for line in path.read_text().splitlines() if line.strip() and json.loads(line)["step"] <= step]
                path.write_text("".join(line + "\n" for line in kept))
        with open(run_dir / "run.json") as f:
            manifest = json.load(f)
        commit = subprocess.run(["git", "rev-parse", "HEAD"], cwd=Path(config_path).resolve().parent, capture_output=True, text=True).stdout.strip()
        manifest.setdefault("resumes", []).append({"step": step, "at": datetime.now(timezone.utc).isoformat(), "commit": commit})
        clear_stop_files(run_dir)
        with open(run_dir / "run.json", "w") as f:
            json.dump(manifest, f, indent=2)
    wait_for_all()
    return run_dir, step


def load_resume_state(model, optimizer, scheduler, run_dir: Path, step: int):
    # every gpu: weights, optimizer and scheduler as they were at the checkpoint
    # weights before the first step only: ddp copies gpu 0's weights at wrap time, so all gpus load the same file
    device = next(model.parameters()).device
    weights = torch.load(run_dir / "checkpoints" / f"step_{step}.pt", map_location=device)
    unwrap(model).load_state_dict(weights)
    del weights
    state = torch.load(run_dir / "checkpoints" / f"resume_step_{step}.pt", map_location=device, weights_only=False)  # our own file: it holds python random states
    if state["step"] != step:
        raise ValueError(f"resume_step_{step}.pt says step {state['step']}")
    optimizer.load_state_dict(state["optimizer"])
    scheduler.load_state_dict(state["scheduler"])
    random.setstate(state["random"]["python"])
    np.random.set_state(state["random"]["numpy"])
    torch.set_rng_state(state["random"]["torch"].cpu())
    if state["random"]["cuda"] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["random"]["cuda"]])
    if scheduler.last_epoch != step:
        raise ValueError(f"scheduler at step {scheduler.last_epoch} after loading, expected {step}")
    print(f"resumed from step {step}")
####


#### EARLY STOP ON REQUEST (low vast balance)
STOP_REQUEST = "STOP_REQUESTED"  # written in the run folder by the watchdog or the mac, with the reason
STOPPED = "STOPPED"              # written by the training once it saved and stopped


def stop_requested(run_dir: Path) -> bool:
    # every gpu checks the file, then they agree: if one gpu stopped a step before the other, the other would hang
    device = torch.device("cuda", torch.cuda.current_device()) if torch.cuda.is_available() else torch.device("cpu")
    asked = 1 if (run_dir / STOP_REQUEST).exists() else 0
    return max_accross_gpus(asked, device) > 0


def mark_stopped(run_dir: Path, step: int, rank: int):
    if rank == 0:
        reason = (run_dir / STOP_REQUEST).read_text().strip() if (run_dir / STOP_REQUEST).exists() else "asked"
        (run_dir / STOPPED).write_text(f"stopped at step {step}: {reason}\n")
        print(f"stopped early at step {step}: {reason}")
    wait_for_all()


def clear_stop_files(run_dir: Path):
    # a resumed run must not stop again on the old request
    for name in [STOP_REQUEST, STOPPED]:
        (run_dir / name).unlink(missing_ok=True)
####
