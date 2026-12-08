import json
from pathlib import Path

import torch
from datasets import load_from_disk
from tqdm.auto import tqdm

from tool_calling_post_training.tools import build_messages, parse_json_field

# generation shared by scripts/eval_model.py (the tests) and scripts/training_pipeline.py (validation exact match)


#### DATA
def read_system_message(cache_dir: Path):
    # the system message used in training, so prompts match it exactly
    manifest_path = cache_dir / "manifest.json"
    if not manifest_path.exists():
        raise FileNotFoundError(f"No manifest in {cache_dir}: run prepare_xlam.py first")
    with open(manifest_path) as f:
        return json.load(f)["system_prompt"]


def load_xlam(cache_dir: Path, split: str) -> list[dict]:
    # split: "test" for the held-out test, "val" for validation mode
    raw_dir = cache_dir / "raw" / split
    if not raw_dir.exists():
        raise FileNotFoundError(f"No raw rows in {raw_dir}: prepare_xlam.py must save raw/{split}")
    items = []
    for row in load_from_disk(str(raw_dir)):
        items.append({
            "test": f"xlam_{split}",
            "category": "xlam",
            "id": str(row["id"]),
            "query": row["query"],
            "tools": parse_json_field(row["tools"]),
            "reference": parse_json_field(row["answers"]),
        })
    return items
####


#### GENERATION
def render_prompts(items: list[dict], tokenizer, system_message) -> list[str]:
    # the same prompt as in training: build_messages, then the chat template up to the answer
    prompts = []
    for item in items:
        messages = build_messages(item["tools"], item["query"], system_message)
        prompts.append(tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
    return prompts

def get_allocated_memory(device: torch.device):
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated() / (1024**3)
    if device.type == "mps":
        return torch.mps.current_allocated_memory() / (1024**3)


def make_batches(lengths: list[int], batch_size: int, max_new_tokens: int, token_budget: int | None = None) -> list[list[int]]:
    # prompt indices grouped into batches, shortest prompts first
    # no token_budget: fixed batch_size
    # token_budget: a batch grows while size x (longest prompt + max_new_tokens) <= token_budget,
    # so every batch has about the same kv cache: big batches of short prompts, small batches of long ones
    order = sorted(range(len(lengths)), key=lambda i: lengths[i])
    if not token_budget:
        return [order[start : start + batch_size] for start in range(0, len(order), batch_size)]
    batches, batch = [], []
    for i in order:
        # sorted: the new prompt is the longest of the batch, it sets the padded length
        if batch and (len(batch) + 1) * (lengths[i] + max_new_tokens) > token_budget:
            batches.append(batch)
            batch = []
        batch.append(i)  # a prompt longer than the budget alone still gets a batch of 1
    if batch:
        batches.append(batch)
    return batches


@torch.no_grad()
def generate_answers(
    model,
    tokenizer,
    prompts: list[str],
    batch_size: int,
    max_new_tokens: int,
    token_budget: int | None = None,
    show_progress: bool = True,
) -> list[str]:
    # greedy decoding, in batches of similar lengths; returns only the generated text, in the input order
    tokenizer.padding_side = "left"  # left padding: every prompt ends where generation starts
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = model.eval()

    lengths = [len(tokenizer(p, add_special_tokens=False)["input_ids"]) for p in prompts]
    batches = make_batches(lengths, batch_size, max_new_tokens, token_budget)
    answers = [None] * len(prompts)
    if show_progress:
        print("longest prompt:", max(lengths), "tokens")
        print(f"{len(batches)} batches, sizes {len(batches[0])} to {min(len(b) for b in batches)}")
    with tqdm(total=len(prompts), desc="Generating answers", disable=not show_progress) as pbar:
        for batch_ids in batches:
            if show_progress:
                mem = get_allocated_memory(model.device)
                print(f"\nCurrently allocated memory on {model.device}: {mem} GiB")

            # the template already wrote the begin-of-sentence token as text: don't add another one
            inputs = tokenizer(
                [prompts[i] for i in batch_ids],
                return_tensors="pt",
                padding=True,
                add_special_tokens=False,
            ).to(model.device)
            outputs = model.generate(
                **inputs,
                do_sample=False,  # greedy decoding for reproducibility
                max_new_tokens=max_new_tokens,
                eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            )
            new_tokens = outputs[:, inputs["input_ids"].shape[1] :]  # same prompt length for the whole batch
            decoded = tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
            for i, text in zip(batch_ids, decoded):
                answers[i] = text
            pbar.update(len(batch_ids))

    return answers
####
