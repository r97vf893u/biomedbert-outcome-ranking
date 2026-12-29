from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import torch
from transformers import BertConfig, BertForSequenceClassification

from src import train
from src.config import ModelSettings

SETTINGS = ModelSettings(name="tiny", device="cpu", batch_size=4, eval_batch_size=8,
                         learning_rate=1e-3, epochs=3, patience=3)
CONFIG = BertConfig(vocab_size=64, hidden_size=16, num_hidden_layers=1, num_attention_heads=2,
                    intermediate_size=16, num_labels=1)


class LengthTokenizer:
    def __init__(self):
        self.saves = 0

    def __call__(self, outcomes, sentences, **options):
        return {"input_ids": torch.tensor([[len(outcome), len(sentence)]
                                           for outcome, sentence in zip(outcomes, sentences)])}

    def save_pretrained(self, path):
        self.saves += 1


def rows(count):
    return pd.DataFrame({"outcome_text": ["o" * (1 + index % 5) for index in range(count)],
                         "text": ["s" * (1 + index) for index in range(count)],
                         "label": [index % 2 for index in range(count)]})


@pytest.fixture
def tokenizer(monkeypatch):
    stub = LengthTokenizer()
    monkeypatch.setattr(train, "AutoTokenizer", SimpleNamespace(from_pretrained=lambda name: stub))
    monkeypatch.setattr(train, "AutoModelForSequenceClassification", SimpleNamespace(
        from_pretrained=lambda name, **options: BertForSequenceClassification(CONFIG)))
    return stub


def curve(destination):
    return pd.read_csv(destination / "training_curve.csv")


def counted_epochs(monkeypatch, failure=None):
    calls, original = [], train.epoch_pass

    def epoch_pass(*args):
        calls.append(1)
        if len(calls) == failure:
            raise InterruptedError
        return original(*args)

    monkeypatch.setattr(train, "epoch_pass", epoch_pass)
    return calls


@pytest.mark.parametrize("positives", [1, 5, 9])
def test_loss_weighs_both_classes_equally(positives):
    labels = np.arange(10) < positives
    logits, targets = torch.linspace(-2, 3, 10), torch.tensor(labels, dtype=torch.float32)
    loss = train.balanced_loss(labels, torch.device("cpu"))
    values = logits.numpy()
    expected = (np.logaddexp(0, -values[labels]).mean() + np.logaddexp(0, values[~labels]).mean())
    total = 3 * loss(logits[:3], targets[:3]).item() + 7 * loss(logits[3:], targets[3:]).item()
    assert total / 10 == pytest.approx(expected / 2, rel=1e-5)


def test_resumed_run_matches_an_unbroken_one(tokenizer, monkeypatch, tmp_path):
    train.fine_tune(rows(16), rows(8), tmp_path / "whole", SETTINGS)
    with monkeypatch.context() as patch:
        counted_epochs(patch, failure=2)
        with pytest.raises(InterruptedError):
            train.fine_tune(rows(16), rows(8), tmp_path / "broken", SETTINGS)
    calls = counted_epochs(monkeypatch)
    train.fine_tune(rows(16), rows(8), tmp_path / "broken", SETTINGS)
    assert len(calls) == 2
    pd.testing.assert_frame_equal(curve(tmp_path / "broken"), curve(tmp_path / "whole"))


@pytest.mark.parametrize("text, epochs", [("s", 0), ("changed", 3)])
def test_only_changed_rows_train_again(tokenizer, monkeypatch, tmp_path, text, epochs):
    train.fine_tune(rows(16), rows(8), tmp_path, SETTINGS)
    calls = counted_epochs(monkeypatch)
    changed = rows(16)
    changed.loc[0, "text"] = text
    train.fine_tune(changed, rows(8), tmp_path, SETTINGS)
    assert len(calls) == epochs


def test_missing_checkpoint_trains_again(tokenizer, monkeypatch, tmp_path):
    train.fine_tune(rows(16), rows(8), tmp_path, SETTINGS)
    (tmp_path / "best").rename(tmp_path / "moved")
    calls = counted_epochs(monkeypatch)
    assert train.fine_tune(rows(16), rows(8), tmp_path, SETTINGS).exists()
    assert len(calls) == 3


def test_validation_loss_ignores_batch_size(tokenizer, tmp_path):
    for size in (8, 3):
        settings = ModelSettings(**{**vars(SETTINGS), "eval_batch_size": size})
        train.fine_tune(rows(16), rows(8), tmp_path / str(size), settings)
    whole, split = (curve(tmp_path / size)["validation_loss"].tolist() for size in ("8", "3"))
    assert split == pytest.approx(whole, rel=1e-5)


@pytest.mark.parametrize("losses, patience, epochs, saves", [
    ([0.5, 0.3, 0.4], 3, 3, 2), ([0.5, 0.5, 0.1], 1, 2, 1)])
def test_lowest_validation_loss_is_kept(tokenizer, monkeypatch, tmp_path, losses, patience, epochs,
                                        saves):
    remaining = iter(losses)
    monkeypatch.setattr(train, "validation_loss", lambda *_: next(remaining))
    settings = ModelSettings(**{**vars(SETTINGS), "patience": patience})
    assert train.fine_tune(rows(16), rows(8), tmp_path, settings).exists()
    assert len(curve(tmp_path)) == epochs
    assert tokenizer.saves == saves


def test_nan_loss_saves_nothing(tokenizer, monkeypatch, tmp_path):
    monkeypatch.setattr(train, "validation_loss", lambda *_: float("nan"))
    with pytest.raises(FloatingPointError):
        train.fine_tune(rows(16), rows(8), tmp_path, SETTINGS)
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize("training, held", [
    (rows(16).assign(label=0), rows(8)), (rows(16).assign(label=1), rows(8)),
    (rows(16), rows(8).assign(label=0)), (rows(0), rows(8)), (rows(16), rows(0))])
def test_unusable_rows_are_an_error(tokenizer, tmp_path, training, held):
    with pytest.raises(ValueError):
        train.fine_tune(training, held, tmp_path, SETTINGS)
