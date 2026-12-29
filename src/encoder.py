"""Batching, device selection, and scoring for the cross-encoder."""

import gc
import math
from functools import lru_cache, partial

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.config import MODEL, ModelSettings


def device_choice(preference: str = MODEL.device) -> torch.device:
    """The configured device, or the fastest one the machine offers."""
    if preference != "auto":
        return torch.device(preference)
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def memory_release() -> None:
    """Return cached device memory between phases of a long run."""
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()


@lru_cache(maxsize=1)
def encoder_bundle(checkpoint: str, preference: str = MODEL.device):
    """Tokenizer, model, and device of one checkpoint, held for repeated scoring."""
    memory_release()
    device = device_choice(preference)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint).to(device).eval()
    return AutoTokenizer.from_pretrained(checkpoint), model, device


def bundle_reset() -> None:
    """Drop the resident checkpoint and the memory it holds."""
    encoder_bundle.cache_clear()
    memory_release()


def batch_encoding(rows: list, tokenizer, max_length: int):
    """Tokenized batch padded to its longest pair."""
    outcomes, sentences, labels = zip(*rows)
    encoded = tokenizer(list(outcomes), list(sentences), truncation=True, max_length=max_length,
                        padding=True, return_tensors="pt")
    encoded["labels"] = torch.tensor(labels, dtype=torch.float32)
    return encoded


def length_batches(frame: pd.DataFrame, batch_size: int,
                   rng: np.random.Generator | None = None) -> list[list[int]]:
    """Row positions grouped by similar length, longest first unless a generator shuffles rows."""
    lengths = (frame["outcome_text"].str.len() + frame["text"].str.len()).to_numpy()
    count = math.ceil(lengths.size / batch_size)
    if count == 0:
        return []
    rows = np.arange(lengths.size) if rng is None else rng.permutation(lengths.size)
    batches = np.array_split(rows[np.argsort(-lengths[rows], kind="stable")], count)
    order = range(count) if rng is None else rng.permutation(count)
    return [batches[position].tolist() for position in order]


def pair_batches(frame: pd.DataFrame, tokenizer, batches: list, device: torch.device,
                 settings: ModelSettings) -> DataLoader:
    """Tokenized batches of a pair table, in the order the row positions are given."""
    labels = frame["label"] if "label" in frame else np.zeros(len(frame))
    return DataLoader(list(zip(frame["outcome_text"], frame["text"], labels)),
                      batch_sampler=batches,
                      num_workers=0 if device.type == "cpu" else settings.workers,
                      collate_fn=partial(batch_encoding, tokenizer=tokenizer,
                                         max_length=settings.max_length))


def batch_logits(frame: pd.DataFrame, tokenizer, model, device: torch.device,
                 settings: ModelSettings, batch_size: int) -> np.ndarray:
    """Relevance logits at one batch size, returned in the row order of the frame."""
    scores = np.empty(len(frame), dtype=np.float32)
    batches = length_batches(frame, batch_size)
    with torch.inference_mode():
        for rows, batch in zip(batches, pair_batches(frame, tokenizer, batches, device, settings)):
            batch.pop("labels")
            logits = model(**{key: value.to(device) for key, value in batch.items()}).logits
            scores[rows] = logits.squeeze(-1).float().cpu().numpy()
    return scores


def model_scores(frame: pd.DataFrame, checkpoint, settings: ModelSettings = MODEL) -> np.ndarray:
    """Logits for every pair, halving the batch each time the device runs out of memory."""
    tokenizer, model, device = encoder_bundle(str(checkpoint), settings.device)
    size = settings.eval_batch_size
    while True:
        try:
            return batch_logits(frame, tokenizer, model, device, settings, size)
        except RuntimeError as error:
            if size == 1 or "out of memory" not in str(error).lower():
                raise
        size //= 2
        memory_release()
