import argparse
from functools import partial
from pathlib import Path

import torch
import yaml

from tool_calling_post_training.load import get_model, get_tiny_model, get_pad_id, get_tokenizer, pick_device
from tool_calling_post_training.generate import read_system_message, load_xlam
from tool_calling_post_training.distributed import (
    open_group,
    wrap_model_ddp,
    get_group_log,
    close_group,
)
from tool_calling_post_training.data import (
    read_cached_data,
    collate_batch,
    get_sampler_loader,
    yield_batch,
)
from tool_calling_post_training.train import (
    get_optimizer_and_lr_scheduler,
    set_seed,
    training_step,
    start_run,
    get_epoch_counts,
    write_log,
    run_validation,
    save_checkpoint,
    resume_run,
    load_resume_state,
    stop_requested,
    mark_stopped,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
VAL_DEFAULTS = {"n_examples": 500, "max_new_tokens": 256, "batch_size": 64}  # the validation exact match of step 3.4


#### CONFIG
def load_config(path: str) -> dict:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"Could not find the config file: {path}")
    with open(path) as f:
        return yaml.safe_load(f)
####


#### MODEL
def get_wrapped_model(model_cfg: dict, device: torch.device, autocast: bool, world_size: int, local_rank: int):
    # tiny: same class and tokenizer, 2 small layers, random weights (the mac test of step 3.1)
    if model_cfg.get("tiny", False):
        model = get_tiny_model(model_cfg["model_id"], model_cfg["revision"], device)
    else:
        model = get_model(model_cfg["model_id"], model_cfg["revision"], device, autocast)
    if world_size > 1:
        return wrap_model_ddp(model, local_rank)
    return model
####


#### TRAIN
def train(config_path: str, resume: bool = False):
    cfg = load_config(config_path)
    train_cfg = cfg["train"]

    group = open_group(pick_device())  # rank, local_rank, world_size, device
    runs_root = REPO_ROOT / "artifacts" / "runs"
    if resume:
        run_dir, start_step = resume_run(cfg, config_path, group["rank"], runs_root)
    else:
        run_dir, start_step = start_run(cfg, config_path, group["rank"], runs_root), 0
    set_seed(cfg["seed"])

    model = get_wrapped_model(cfg["model"], group["device"], train_cfg["autocast"], group["world_size"], group["local_rank"])
    optimizer, scheduler = get_optimizer_and_lr_scheduler(
        model, train_cfg["learning_rate"], train_cfg["weight_decay"], train_cfg["warmup_steps"], train_cfg["total_steps"])
    if resume:
        load_resume_state(model, optimizer, scheduler, run_dir, start_step)

    # read the tokenized cache (n_examples: only the first rows, for the mac test)
    train_set, val_set = read_cached_data(REPO_ROOT / cfg["data"]["cache"])
    if "n_examples" in cfg["data"]:
        train_set = train_set.select(range(cfg["data"]["n_examples"]))

    # the loader calls collate(batch) with one argument: the pad id is fixed here
    collate = partial(collate_batch, pad_token=get_pad_id(cfg["model"]["model_id"], cfg["model"]["revision"]))

    # make the sampler and loader for train and val
    train_sampler, train_loader = get_sampler_loader(
        train_set,
        cfg["seed"],
        train_cfg["micro_batch_size"],
        collate,
        group["rank"],
        group["world_size"],
    )
    val_sampler, val_loader = get_sampler_loader(
        val_set,
        cfg["seed"],
        train_cfg["micro_batch_size"],
        collate,
        group["rank"],
        group["world_size"],
        shuffle=False,
        drop_last=False,
    )

    # make batch yield object ("batches on tap") for the whole run
    n_epochs, steps_per_epoch = get_epoch_counts(len(train_loader), train_cfg["total_steps"], train_cfg["accumulation_steps"])
    batches = yield_batch(n_epochs, train_loader, train_sampler, start_step * train_cfg["accumulation_steps"])

    # validation exact match: the tokenizer, the training system message, the first rows of raw/val
    val_cfg = {**VAL_DEFAULTS, **cfg.get("validation", {})}
    cache_dir = REPO_ROOT / cfg["data"]["cache"]
    tokenizer = get_tokenizer(cfg["model"]["model_id"], cfg["model"]["revision"])
    system_message = read_system_message(cache_dir)
    val_items = load_xlam(cache_dir, "val")[: val_cfg["n_examples"]]

    # step 0: the untrained model, the start of the validation curves (a resumed run already has it)
    if not resume:
        run_validation(model, 0, val_loader, val_items, tokenizer, system_message, val_cfg,
                       train_cfg["autocast"], group["rank"], run_dir)

    step_times = []
    for _ in range(start_step, train_cfg["total_steps"]):
        micro_batches = [next(batches) for _ in range(train_cfg["accumulation_steps"])]
        log = training_step(model, micro_batches, optimizer, scheduler, train_cfg["max_grad_norm"],
                            train_cfg["autocast"], group["world_size"])
        log, step_times = get_group_log(log, model, step_times)
        write_log(log, run_dir, group["rank"], train_cfg["total_steps"], steps_per_epoch, step_times)

        step = log["step"]
        if step % train_cfg["eval_every"] == 0 or step == train_cfg["total_steps"]:
            run_validation(model, step, val_loader, val_items, tokenizer, system_message, val_cfg,
                           train_cfg["autocast"], group["rank"], run_dir)
        saved = step % train_cfg["checkpoint_every"] == 0 or step == train_cfg["total_steps"]
        if saved:
            save_checkpoint(model, optimizer, scheduler, step, group["rank"], run_dir)

        # low balance: save now (unless just done), then stop; RESUME=1 continues from here
        if step < train_cfg["total_steps"] and stop_requested(run_dir):
            if not saved:
                save_checkpoint(model, optimizer, scheduler, step, group["rank"], run_dir)
            mark_stopped(run_dir, step, group["rank"])
            break

    close_group()
    if group["rank"] == 0:
        print(f"training done: {run_dir}")
####


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="SFT on the tokenized xlam cache (single gpu, or ddp with torchrun)")
    parser.add_argument("config", help="a yaml file from configs/train/")
    parser.add_argument("--resume", action="store_true", help="continue the run from its newest checkpoint in artifacts/runs/<run_name>/")
    args = parser.parse_args()
    train(args.config, args.resume)