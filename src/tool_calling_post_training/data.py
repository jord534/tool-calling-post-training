from torch.nn.utils.rnn import pad_sequence
import torch
from datasets import load_from_disk, Dataset
from pathlib import Path
import json
from torch.utils.data import DataLoader, DistributedSampler
from datasets import Dataset
from typing import Callable, Tuple
import itertools

# This will have the collate function

# the loading dataset function

def collate_batch(tokenized_data_list: list[dict], pad_token = 0):
    # this function reads a list of dicts created by tokenize_row:
    # {
    #     "input_ids": [321, 76, 82, 137, ...]
    #     "labels": [-100, -100, 82, 137, ...],
    #     "n_tokens": 25, 
    #     "n_learned": 23,
    # }
    # and batches them
    # The output of this function will be usefl for the DataLoader 
    # whose role is to bridge the sampler's assigned subset output for this GPU
    # with this GPU's batch as model input

    # the output is a dict:
    # {
    #     "input_ids": input_ids, # tsr
    #     "attention_mask": attention_mask, #tsr
    #     "labels": labels, #tsr
    #     "n_tokens": n_tokens, 
    #     "n_padding": n_padding,
    #     "n_learned": n_learned,
    # }

    vocab_ids_tsr_list = []
    attention_mask_tsr_list = []
    labels_tsr_list = []
    batch_n_tokens = 0
    batch_n_learned = 0

    for sample in tokenized_data_list:
        this_vocab_ids, this_labels = sample["input_ids"], sample["labels"]
        this_n_tokens, this_n_learned = sample["n_tokens"], sample["n_learned"]

        this_vocab_ids_tsr = torch.tensor(this_vocab_ids, dtype = torch.int64)
        this_labels_tsr = torch.tensor(this_labels, dtype = torch.int64)

        vocab_ids_tsr_list.append(this_vocab_ids_tsr)
        labels_tsr_list.append(this_labels_tsr)
        attention_mask_tsr_list.append(torch.ones(this_n_tokens, dtype = torch.int64))

        batch_n_tokens += this_n_tokens
        batch_n_learned += this_n_learned

    input_ids = pad_sequence(vocab_ids_tsr_list, batch_first = True, padding_value = pad_token, padding_side="right")
    attention_mask = pad_sequence(attention_mask_tsr_list, batch_first= True, padding_value = 0, padding_side="right")
    labels = pad_sequence(labels_tsr_list, batch_first= True, padding_value=-100, padding_side="right")

    B, longest_length = input_ids.shape
    batch_n_padding = B*longest_length - batch_n_tokens


    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels,
        "n_tokens": batch_n_tokens,
        "n_padding": batch_n_padding,
        "n_learned": batch_n_learned,
    }

def get_sampler_loader(dataset: Dataset, seed: int, micro_batch_size: int, fn: Callable, rank: int, world_size:int, shuffle:bool = True, drop_last:bool = True) -> Tuple[DistributedSampler, DataLoader]:
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=shuffle, seed=seed, drop_last=drop_last)
    loader = DataLoader(dataset, batch_size=micro_batch_size, sampler=sampler,
                        collate_fn=fn, drop_last=drop_last)
    return sampler, loader


def yield_batch(n_epochs:int, data_loader: DataLoader, data_sampler: DistributedSampler, start_micro_batch: int = 0):
    # micro-batches for the whole run, epoch after epoch; a resumed run starts where the last one stopped
    # the order of an epoch only depends on the seed and the epoch number, so skipping start_micro_batch gives the same stream
    first_epoch, skip = divmod(start_micro_batch, len(data_loader))
    for epoch in range(first_epoch, n_epochs):
        data_sampler.set_epoch(epoch)
        batches = iter(data_loader)
        if epoch == first_epoch and skip:
            batches = itertools.islice(batches, skip, None)  # skips the micro-batches already trained on
        yield from batches
          


def read_cached_data(cache_path: str) -> tuple[Dataset, Dataset]:
    # this reads what was previously saved
    ds_path = Path(cache_path)

    train_path = ds_path / "train"
    val_path = ds_path / "val"
    if not train_path.exists():
        raise FileNotFoundError("Train path was not found.")
    if not val_path.exists():
        raise FileNotFoundError("Val path was not found.")


    train_set = load_from_disk(train_path)
    val_set = load_from_disk(val_path)

    return train_set, val_set