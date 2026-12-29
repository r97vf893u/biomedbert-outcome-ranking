"""Fine-tuning only. Checkpoints and the training curve are written here, no scoring."""

import hashlib
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.optim import AdamW
from transformers import (AutoModelForSequenceClassification, AutoTokenizer,
                          get_linear_schedule_with_warmup)

from src.config import MODEL, PATHS, ModelSettings, directories
from src.encoder import device_choice, length_batches, memory_release, pair_batches
from src.pairs import split_texts, training_pairs
from src.transfer import complete_write

PARTS = ("model", "optimizer", "scheduler")


def run_digest(settings: ModelSettings, *frames: pd.DataFrame) -> str:
    """Identity of the settings and the exact rows a stored state belongs to."""
    digest = hashlib.sha256(repr(settings).encode())
    for frame in frames:
        rows = pd.util.hash_pandas_object(frame[["outcome_text", "text", "label"]], index=False)
        digest.update(rows.to_numpy().tobytes())
    return digest.hexdigest()


def run_state(destination: Path, digest: str) -> dict:
    """State of an earlier run on the same settings and rows, or that of a new run."""
    path = destination / "state.pt"
    if path.exists() and (destination / "best").exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["digest"] == digest:
            return state
    return {"digest": digest, "epoch": 0, "best": math.inf, "stalled": 0, "curve": []}


def finished(state: dict, settings: ModelSettings) -> bool:
    """True when the epochs are spent or validation loss stopped improving."""
    return state["epoch"] >= settings.epochs or state["stalled"] >= settings.patience


def balanced_loss(labels: np.ndarray, device: torch.device):
    """Cross entropy whose mean over these rows gives positives and negatives equal weight."""
    positives = int(labels.sum())
    negatives = labels.size - positives
    if not positives or not negatives:
        raise ValueError("the loss needs both positive and negative labels")
    weight = torch.tensor(negatives / positives, dtype=torch.float32, device=device)
    scale = labels.size / (2 * negatives)
    return lambda logits, targets: scale * binary_cross_entropy_with_logits(
        logits, targets, pos_weight=weight)


def training_parts(rows: int, settings: ModelSettings, device: torch.device, state: dict) -> tuple:
    """Model, optimizer, and warmup schedule, restored when the run already started."""
    model = AutoModelForSequenceClassification.from_pretrained(settings.name, num_labels=1)
    model = model.to(device)
    optimizer = AdamW(model.parameters(), lr=settings.learning_rate,
                      weight_decay=settings.weight_decay)
    steps = math.ceil(rows / settings.batch_size) * settings.epochs
    scheduler = get_linear_schedule_with_warmup(optimizer, int(steps * settings.warmup_share),
                                                steps)
    parts = (model, optimizer, scheduler)
    if state["epoch"]:
        for name, part in zip(PARTS, parts):
            part.load_state_dict(state[name])
    return parts


def batch_loss(model, batch, criterion, device: torch.device) -> torch.Tensor:
    """Loss of one batch, with a bfloat16 forward pass where the device supports it."""
    labels = batch.pop("labels").to(device)
    inputs = {key: value.to(device) for key, value in batch.items()}
    supported = device.type == "mps" or (device.type == "cuda" and torch.cuda.is_bf16_supported())
    with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=supported):
        logits = model(**inputs).logits.squeeze(-1)
    return criterion(logits.float(), labels)


def epoch_pass(parts: tuple, batches, criterion, device: torch.device,
               settings: ModelSettings) -> float:
    """Mean loss of one pass over the training batches."""
    model, optimizer, scheduler = parts
    model.train()
    total, seen, start = 0.0, 0, time.perf_counter()
    for step, batch in enumerate(batches, start=1):
        size = len(batch["labels"])
        loss = batch_loss(model, batch, criterion, device)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), settings.max_grad_norm)
        optimizer.step()
        scheduler.step()
        total += loss.item() * size
        seen += size
        if step % settings.log_every == 0:
            rate = step / (time.perf_counter() - start)
            print(f"step {step} of {len(batches)} loss {total / seen:.4f} "
                  f"remaining {(len(batches) - step) / rate / 60:.0f} minutes")
    return total / seen


def validation_loss(model, batches, criterion, device: torch.device) -> float:
    """Mean loss on the validation pools, which selects the checkpoint."""
    model.eval()
    total, seen = 0.0, 0
    with torch.inference_mode():
        for batch in batches:
            size = len(batch["labels"])
            total += batch_loss(model, batch, criterion, device).item() * size
            seen += size
    return total / seen


def epoch_saved(destination: Path, parts: tuple, tokenizer, state: dict, trained: float,
                held: float) -> None:
    """Advance the run by one epoch and write its save points."""
    epoch = state["epoch"] + 1
    if not math.isfinite(trained + held):
        raise FloatingPointError(f"loss is not finite at epoch {epoch}")
    improved = held < state["best"]
    if improved:
        parts[0].save_pretrained(destination / "best")
        tokenizer.save_pretrained(destination / "best")
    curve = [*state["curve"], {"epoch": epoch, "train_loss": trained, "validation_loss": held}]
    state.update(epoch=epoch, best=min(held, state["best"]), curve=curve,
                 stalled=0 if improved else state["stalled"] + 1,
                 **{name: part.state_dict() for name, part in zip(PARTS, parts)})
    pd.DataFrame(curve).to_csv(destination / "training_curve.csv", index=False)
    with complete_write(destination / "state.pt") as partial:
        torch.save(state, partial)
    print(f"epoch {epoch} train {trained:.4f} validation {held:.4f}")


def fine_tune(train_pairs: pd.DataFrame, validation_pairs: pd.DataFrame, destination: Path,
              settings: ModelSettings = MODEL) -> Path:
    """Fine-tune the cross-encoder and keep the checkpoint with the lowest validation loss."""
    if train_pairs.empty or validation_pairs.empty:
        raise ValueError("fine-tuning needs training and validation rows")
    destination.mkdir(parents=True, exist_ok=True)
    state = run_state(destination, run_digest(settings, train_pairs, validation_pairs))
    if not finished(state, settings):
        torch.use_deterministic_algorithms(True, warn_only=True)
        torch.manual_seed(settings.seed)
        device = device_choice(settings.device)
        tokenizer = AutoTokenizer.from_pretrained(settings.name)
        parts = training_parts(len(train_pairs), settings, device, state)
        fitted, selecting = (balanced_loss(frame["label"].to_numpy(), device)
                             for frame in (train_pairs, validation_pairs))
    while not finished(state, settings):
        torch.manual_seed(settings.seed + state["epoch"] + 1)
        rng = np.random.default_rng((settings.seed, state["epoch"]))
        batches = length_batches(train_pairs, settings.batch_size, rng)
        trained = epoch_pass(parts, pair_batches(train_pairs, tokenizer, batches, device, settings),
                             fitted, device, settings)
        memory_release()
        batches = length_batches(validation_pairs, settings.eval_batch_size)
        held = validation_loss(parts[0], pair_batches(validation_pairs, tokenizer, batches, device,
                                                      settings), selecting, device)
        memory_release()
        epoch_saved(destination, parts, tokenizer, state, trained, held)
    print(f"{destination.name} epochs {state['epoch']} best validation loss {state['best']:.4f}")
    return destination / "best"


if __name__ == "__main__":
    directories()
    fine_tune(training_pairs(split_texts("train")), split_texts("validation"), PATHS.checkpoints)
