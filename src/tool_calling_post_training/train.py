
import torch
import random
import math
import numpy as np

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
    multiplier = lambda step: (step<= warmup_step)*(step/warmup_step) + (step>warmup_step)* 0.5 * (1+math.cos(math.pi*(step- warmup_step)/(total_steps - warmup_step)))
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