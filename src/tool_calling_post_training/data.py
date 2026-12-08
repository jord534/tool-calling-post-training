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

def collate_batch(tokenized_data_list: list[dict]):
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

    input_ids = pad_sequence(vocab_ids_tsr_list, batch_first = True, padding_value = 0, padding_side="right")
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

def get_sampler_loader(dataset: Dataset, seed: int, micro_batch_size: int, fn: Callable, rank: int, world_size:int) -> Tuple[DistributedSampler, DataLoader]:
    sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank,
                                 shuffle=True, seed=seed, drop_last=True)
    loader = DataLoader(dataset, batch_size=micro_batch_size, sampler=sampler,
                        collate_fn=fn, drop_last=True)
    return sampler, loader


def yield_batch(n_epochs:int, data_loader: DataLoader, data_sampler: DistributedSampler):
     for epoch in range(n_epochs):
          data_sampler.set_epoch(epoch)
          yield from itertools.islice(data_loader)
          


def read_cached_data(cache_path: str) -> tuple[Dataset, Dataset, Dataset]:
    # this reads what was previously saved
    ds_path = Path(cache_path)

    train_path = ds_path / "train"
    val_path = ds_path / "val"
    test_path = ds_path / "test"
    if not train_path.exists():
        raise FileNotFoundError("Train path was not found.")
    if not val_path.exists():
        raise FileNotFoundError("Val path was not found.")
    if not test_path.exists():
            raise FileNotFoundError("Test path was not found.")

    train_set = load_from_disk(train_path)
    val_set = load_from_disk(val_path)
    test_set = load_from_disk(test_path)

    return train_set, val_set, test_set