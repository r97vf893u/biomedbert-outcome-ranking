from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch

from src import encoder
from src.config import ModelSettings

SETTINGS = ModelSettings(eval_batch_size=16)
LENGTHS = np.random.default_rng(0).permutation(np.arange(1, 24))
FRAME = pd.DataFrame({"outcome_text": "pain", "text": ["x" * length for length in LENGTHS]})


def tokenizer(outcomes, sentences, **options):
    assert set(outcomes) == {"pain"}
    assert options["truncation"] and options["max_length"] == SETTINGS.max_length
    return {"input_ids": torch.tensor([[len(sentence)] for sentence in sentences])}


def bundle(monkeypatch, limit, message="MPS backend out of memory"):
    def model(input_ids):
        if len(input_ids) > limit:
            raise RuntimeError(message)
        return SimpleNamespace(logits=input_ids.float())

    monkeypatch.setattr(encoder, "encoder_bundle",
                        lambda *_: (tokenizer, model, torch.device("cpu")))


@pytest.mark.parametrize("limit", [16, 3, 1])
def test_scores_keep_row_order(monkeypatch, limit):
    bundle(monkeypatch, limit)
    assert encoder.model_scores(FRAME, "checkpoint", SETTINGS).tolist() == LENGTHS.tolist()


@pytest.mark.parametrize("limit, message", [(0, "out of memory"), (4, "shape mismatch")])
def test_unrecoverable_errors_surface(monkeypatch, limit, message):
    bundle(monkeypatch, limit, message)
    with pytest.raises(RuntimeError, match=message):
        encoder.model_scores(FRAME, "checkpoint", SETTINGS)


@pytest.mark.parametrize("rng", [None, np.random.default_rng(1)])
def test_batches_cover_every_row(rng):
    batches = encoder.length_batches(FRAME, 5, rng)
    assert sorted(position for batch in batches for position in batch) == list(range(23))
    assert max(map(len, batches)) <= 5
    assert all(np.ptp(LENGTHS[batch]) < 5 for batch in batches)


def test_batch_members_change_between_epochs():
    first, second = ({frozenset(batch) for batch in encoder.length_batches(
        FRAME.assign(text="x"), 5, np.random.default_rng(seed))} for seed in (1, 2))
    assert first != second


def test_no_rows_give_no_batches():
    assert encoder.length_batches(FRAME.head(0), 5) == []
