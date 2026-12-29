"""Service that ranks the sentences of an abstract against one registered outcome."""

from contextlib import asynccontextmanager
from dataclasses import replace
from threading import Lock
from typing import Annotated

import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, StringConstraints

from src.config import MODEL, PAIRS, PATHS
from src.encoder import bundle_reset, encoder_bundle, model_scores
from src.pairs import outcome_text
from src.sentences import sentence_bounds

CHECKPOINT = PATHS.checkpoints / "best"
SERVING = replace(MODEL, workers=0)
SCORING = Lock()


class AlignmentRequest(BaseModel):
    outcome: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1,
                                              max_length=2000)]
    description: Annotated[str, StringConstraints(strip_whitespace=True, max_length=10000)] = ""
    abstract: str = Field(min_length=1, max_length=20000)
    top_k: int = Field(default=5, ge=1, le=50)


class AlignedSentence(BaseModel):
    rank: int
    score: float
    char_start: int
    char_end: int
    text: str


@asynccontextmanager
async def lifespan(service: FastAPI):
    """Hold the checkpoint for the life of the service, which cannot start without one."""
    if not CHECKPOINT.exists():
        raise FileNotFoundError(f"trained checkpoint missing at {CHECKPOINT}")
    encoder_bundle(str(CHECKPOINT), SERVING.device)
    yield
    bundle_reset()


app = FastAPI(title="Outcome alignment", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    """Service state, reachable only after the checkpoint loads."""
    return {"status": "ok", "model": MODEL.name}


@app.post("/align")
def align(request: AlignmentRequest) -> list[AlignedSentence]:
    """Sentences of the abstract ordered by how strongly they report the given outcome."""
    bounds = [(start, end) for start, end in sentence_bounds(request.abstract)
              if end - start >= PAIRS.min_sentence_chars]
    if not bounds:
        raise HTTPException(status_code=422, detail="No sentence reaches the minimum length of "
                                                    f"{PAIRS.min_sentence_chars} characters")
    registered = pd.DataFrame({"outcome_measure": [request.outcome],
                               "outcome_description": [request.description]})
    frame = pd.DataFrame(bounds, columns=["char_start", "char_end"]).assign(
        text=[request.abstract[start:end] for start, end in bounds],
        outcome_text=outcome_text(registered).iloc[0])
    with SCORING:
        frame["score"] = model_scores(frame, CHECKPOINT, SERVING)
    ordered = frame.nlargest(request.top_k, "score").drop(columns="outcome_text")
    return [AlignedSentence(rank=rank, **row)
            for rank, row in enumerate(ordered.to_dict("records"), start=1)]
