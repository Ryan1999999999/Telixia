"""Path required by the session 3 brief: app/services/rag_engine.py

The engine itself lives in src/telixia/services/rag_engine.py (with the rest of the package);
this file only re-exports it, so both import paths work:

    from app.services.rag_engine import query_rag
    python app/services/rag_engine.py "Le forfait 500 Go 5G+ est-il disponible sans engagement ?"
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "src") not in sys.path:
    sys.path.insert(0, str(ROOT / "src"))

from telixia.services.rag_engine import RagEngine, query_rag  # noqa: E402,F401

__all__ = ["query_rag", "RagEngine"]

if __name__ == "__main__":
    import asyncio
    import os
    import warnings

    from telixia.services.rag_engine import _cli

    warnings.filterwarnings("ignore")
    os.environ.setdefault("TQDM_DISABLE", "1")
    asyncio.run(_cli(" ".join(sys.argv[1:]) or "Le forfait 500 Go 5G+ est-il disponible sans engagement ?"))