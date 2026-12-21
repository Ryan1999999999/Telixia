"""Session 3 deliverable path (app/services/rag_engine.py).

The engine itself lives in src/telixia/services/rag_engine.py; this module re-exports it.
"""

from ..core.config import REPO_ROOT  # noqa: F401  (puts src/ on the import path, loads .env)
from telixia.services.rag_engine import RagEngine, query_rag  # noqa: E402,F401

__all__ = ["query_rag", "RagEngine"]
