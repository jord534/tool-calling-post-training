from tool_calling_post_training.load import get_model
from tool_calling_post_training.distributed import (
    open_group,
    wrap_model_ddp,
)

def train():
    # load pinned model from yaml file

    group = open_group(device)

    # instantiate model
    model = get_model(name, revision, device, autocast)

    # wrap model
    wrapped_model = wrap_model_ddp(model, group["local_rank"])

    # data batches
    
    # get sampler that distributes samples per GPU
    # get loader which calls the collate batch function to feed batches (ie rectangular blocks) to the model

    # and organise the "infinite loop" over the batches as we progres through epochs ("batches on tap")


    

