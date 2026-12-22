from __future__ import annotations

import random

import numpy as np


def device() -> str:
    import torch
    return "cuda" if torch.cuda.is_available() else "cpu"


def free_memory() -> None:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_tokenizer(name: str):
    from transformers import AutoTokenizer, PreTrainedTokenizerFast
    try:
        return AutoTokenizer.from_pretrained(name)
    except TypeError:
        return PreTrainedTokenizerFast.from_pretrained(name)


def word_segmenter(enabled: bool = True):
    if not enabled:
        return lambda text: text
    from pyvi import ViTokenizer
    return ViTokenizer.tokenize


def encode(tok, texts: list[str], max_len: int, labels=None) -> list[dict]:
    items = [dict(tok(text, truncation=True, max_length=max_len)) for text in texts]
    if labels is not None:
        for item, label in zip(items, labels):
            item["labels"] = int(label)
    return items


def train_classifier(name: str, tok, texts: list[str], labels, seed: int, epochs: int, lr: float, batch: int,
                     max_len: int, **model_options):
    import torch
    from torch.utils.data import DataLoader
    from transformers import (AutoModelForSequenceClassification, DataCollatorWithPadding,
                              get_linear_schedule_with_warmup)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = AutoModelForSequenceClassification.from_pretrained(name, **model_options).to(device())
    loader = DataLoader(encode(tok, texts, max_len, labels), batch_size=batch, shuffle=True,
                        collate_fn=DataCollatorWithPadding(tok))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps = epochs * len(loader)
    schedule = get_linear_schedule_with_warmup(optimizer, int(0.1 * steps), steps)
    model.train()
    for _ in range(epochs):
        for inputs in loader:
            model(**{k: v.to(device()) for k, v in inputs.items()}).loss.backward()
            optimizer.step()
            schedule.step()
            optimizer.zero_grad()
    return model.eval()


def predict_proba(model, tok, texts: list[str], max_len: int, batch: int = 128) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader
    from transformers import DataCollatorWithPadding
    loader = DataLoader(encode(tok, texts, max_len), batch_size=batch, collate_fn=DataCollatorWithPadding(tok))
    with torch.no_grad():
        return np.concatenate([torch.softmax(model(**{k: v.to(device()) for k, v in inputs.items()}).logits.float(), -1)
                               .cpu().numpy() for inputs in loader])
