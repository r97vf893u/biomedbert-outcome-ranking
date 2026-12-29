"""Retrying network session and file writes that survive an interruption."""

import os
from contextlib import contextmanager
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

from src.config import NETWORK, NetworkSettings


def network_session(settings: NetworkSettings = NETWORK) -> requests.Session:
    """Session that waits and retries on rate limits, server faults, and lost connections."""
    policy = Retry(total=settings.retries, backoff_factor=settings.backoff,
                   status_forcelist=(429, 500, 502, 503, 504), allowed_methods=None)
    session = requests.Session()
    session.mount("https://", HTTPAdapter(max_retries=policy))
    return session


@contextmanager
def complete_write(path: Path):
    """Temporary path that replaces the target only after the whole write succeeds."""
    partial = path.with_name(f"{path.name}.partial")
    yield partial
    os.replace(partial, path)
