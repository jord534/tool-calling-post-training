from tool_calling_post_training.load import get_model
from tool_calling_post_training.distributed import (
    open_group,
    wrap_model_ddp,
)

def train():
    # load pinned model from yaml file

    # open group
    group = open


    model = get_model(name, revision, device, autocast)



