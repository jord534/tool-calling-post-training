from torch.nn.utils.rnn import pad_sequence
import torch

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

