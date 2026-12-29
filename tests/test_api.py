import asyncio

import pytest
from fastapi import HTTPException
from pydantic import ValidationError

from api import main

ABSTRACT = (" The first complete sentence.\n The second complete sentence. Too short. "
            "The third complete sentence.")


def test_alignment_order_and_offsets(monkeypatch):
    texts = []

    def scores(frame, *_):
        texts.extend(frame["outcome_text"])
        return [0.1, 0.9, 0.5]

    monkeypatch.setattr(main, "model_scores", scores)
    found = main.align(main.AlignmentRequest(outcome=" Pain ", description="At rest",
                                             abstract=ABSTRACT, top_k=2))
    assert [(item.rank, item.text) for item in found] == [
        (1, "The second complete sentence."), (2, "The third complete sentence.")]
    assert all(ABSTRACT[item.char_start:item.char_end] == item.text for item in found)
    assert set(texts) == {"Pain. At rest"}


@pytest.mark.parametrize("abstract", ["  ", "Too short."])
def test_unusable_abstract_is_rejected(abstract):
    with pytest.raises(HTTPException) as error:
        main.align(main.AlignmentRequest(outcome="Pain", abstract=abstract))
    assert error.value.status_code == 422


@pytest.mark.parametrize("fields", [
    {"outcome": "  "}, {"abstract": ""}, {"abstract": "x" * 20001}, {"top_k": 0}])
def test_invalid_requests(fields):
    with pytest.raises(ValidationError):
        main.AlignmentRequest(**{"outcome": "Pain", "abstract": ABSTRACT, **fields})


def test_service_needs_a_checkpoint(monkeypatch, tmp_path):
    monkeypatch.setattr(main, "CHECKPOINT", tmp_path / "absent")

    async def start():
        async with main.lifespan(main.app):
            pass

    with pytest.raises(FileNotFoundError):
        asyncio.run(start())
