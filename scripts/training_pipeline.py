from tool_calling_post_training.load import get_model
from tool_calling_post_training.distributed import (
    open_group,
    wrap_model_ddp,
    get_group_log,
    close_group
)
from tool_calling_post_training.data import (
    read_cached_data,
    collate_batch,
    get_sampler_loader,
    yield_batch,
)
from tool_calling_post_training.train import(
    get_optimizer_and_lr_scheduler,
    set_seed,
    training_step,
)
import torch

def get_wrapped_model(model_name: str, revision: str, device: torch.device, autocast: bool, world_size: int, local_rank: int|None):
    model = get_model(model_name, revision, device, autocast)
    # wrap model / perform fsdp split
    if world_size > 1:
        wrapped_model = wrap_model_ddp(model, local_rank)
        return wrapped_model
    return model


def train():
    # read config file

    # open/create this run's directory (safely

    group = open_group(device)

    # read all parameters from the config file and load them

    # audit the environment (optional)

    # write manifest for run along environment audit

    # set seed
    set_seed(seed)

    # instantiate model
    model = get_wrapped_model(
        model_name, 
        revision, 
        device, 
        autocast,
        world_size, 
        local_rank
    )

    # get optimizer and scheduler

    optimizer, scheduler = get_optimizer_and_lr_scheduler(
        model,
        lr,
        weight_decay,
        warmup_step,
        total_steps,
    )
    
    # read and load raw cache
    train_set, val_set = read_cached_data(cache_path)

    # make the sampler and loader for train and val
    train_sampler, train_loader = get_sampler_loader(
        train_set, 
        seed, 
        micro_batch_size, 
        collate_batch, 
        rank, 
        world_size
    )

    val_sampler, val_loader = get_sampler_loader(
        val_set,
        seed,
        micro_batch_size,
        collate_batch,
        rank,
        world_size,
        shuffle = False,
        drop_last=False,
    )
    
    # make batch yield object ("batches on tap") for train and val
    batches = yield_batch(n_epochs, train_loader, train_sampler)

    steptimes = []
    # loop over epochs
    for step in range(n_steps):
        # make batch
        # prepare the micro_batches
        micro_batches = [next(batches) for _ in range(accumulation_steps)] 

        log = training_step(
            model,
            micro_batches,
            optimizer,
            scheduler,
            max_grad_norm,
            use_autocast,
            world_size,
        )

        distributed_group_log, steptimes = get_group_log(log, model, steptimes)

        close_group() # closing our torchrun group
        print("Training concluded.")

    #### loop over data
    #### log every epoch and every batch etc

