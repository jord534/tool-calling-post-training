from tool_calling_post_training.load import get_model
from tool_calling_post_training.distributed import (
    open_group,
    wrap_model_ddp,
)

def train():
    # read config file

    # open/create this run's directory (safely

    group = open_group(device)

    # read all parameters from the config file and laod them

    # audit the environment (optional)

    # write manifest for run along environment audit

    # set seed

    # instantiate model
    model = get_model(name, revision, device, autocast)
    # wrap model / perform fsdp split
    wrapped_model = wrap_model_ddp(model, group["local_rank"])
    # get optimizer and scheduler
    
    # read and load raw cache

    # make the sampler and loader for train and val

    # make batch yiled object ("batches on tap") for traina and val
    
    # loop over epochs

    #### loop over data
    #### log every epoch and every batch etc



    

