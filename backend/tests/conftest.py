"""pytest setup: backend/ on the import path, no model loading, fresh SSE state per test."""

import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
os.environ.setdefault("API_LOAD_MODELS", "0")

from fastapi.testclient import TestClient  # noqa: E402


@pytest.fixture
def client():
    from main import app
    return TestClient(app)      # no "with": the lifespan (DB init, model loading) does not run


@pytest.fixture(autouse=True)
def reset_sse_state():
    try:                        # sse-starlette keeps a global event bound to the first event loop
        from sse_starlette.sse import AppStatus
        AppStatus.should_exit_event = None
    except Exception:
        pass
    yield