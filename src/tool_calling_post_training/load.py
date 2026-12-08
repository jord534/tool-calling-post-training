import torch
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer


def get_tokenizer(id, revision):
    return AutoTokenizer.from_pretrained(id, revision = revision)


def get_pad_id(id, revision) -> int:
    # the tokenizer's pad id, or end-of-sequence if it has none
    tokenizer = get_tokenizer(id, revision)
    return tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id


def pick_device() -> torch.device:
    # the best device available: cuda on the rented gpus, mps on the mac, else cpu
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_model(id, revision, device: torch.device, autocast:bool = False):
    # id: a hugging face id (b0, ref) or a local export folder (sft), revision: a commit hash or None
    # bf16 on cuda for speed; fp32 elsewhere (the m1 has no bf16)
    dtype = torch.bfloat16 if (device.type == "cuda" and not autocast) else torch.float32

    model = AutoModelForCausalLM.from_pretrained(id, revision = revision, dtype = dtype)

    # To use BF16 for forward pass:
    # with torch.autocast(device_type = "cuda", dtype = torch.bfloat16):
    #     outputs = model(**batch)
    #     loss = outputs.loss    
    
    return model.to(device)



def get_tiny_model(id, revision, device: torch.device, n_layers: int = 2, hidden_size: int = 256):
    # same class and vocabulary as the real model, 2 small layers, random weights: tests the training code fast
    config = AutoConfig.from_pretrained(id, revision = revision)
    n_heads = 4
    config.num_hidden_layers = n_layers
    config.hidden_size = hidden_size
    config.intermediate_size = hidden_size * 11 // 4  # keeps the real model's ratio, 5504 / 2048
    config.num_attention_heads = n_heads
    config.num_key_value_heads = n_heads
    config.head_dim = hidden_size // n_heads
    model = AutoModelForCausalLM.from_config(config, dtype = torch.float32)
    return model.to(device)