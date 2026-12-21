"""Quick check of the free LLM endpoint: which models answer right now?

    python scripts/llm_check.py                      # tests LLM_MODEL from .env + two fallbacks
    python scripts/llm_check.py some/model other/one # tests the models you name

Uses the project's own LLMClient (same provider, key and settings as the API), sends a tiny
prompt and prints OK + time, or the error. The API key is read from .env and never printed.
"""

from __future__ import annotations

import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

try:
    from dotenv import load_dotenv
    load_dotenv(ROOT / ".env")
except ImportError:
    pass

from telixia.generation.llm import LLMClient  # noqa: E402

FALLBACKS = ["mistralai/mistral-large-3-675b-instruct-2512",
             "nvidia/nemotron-3.5-super-vl-120b-a12b"]


def check(model: str) -> None:
    t0 = time.perf_counter()
    try:
        client = LLMClient(model=model)
        text = client.complete([{"role": "user", "content": "Réponds seulement: OK"}])
        print(f"  OK    {model:<50} {time.perf_counter() - t0:5.1f} s  -> {text.strip()[:40]!r}")
    except Exception as e:                                   # 410, 404, 429, 400...
        print(f"  FAIL  {model:<50} {type(e).__name__}: {str(e)[:120]}")


if __name__ == "__main__":
    print(f"provider: {os.getenv('LLM_PROVIDER')}  |  model in .env: {os.getenv('LLM_MODEL')}")
    models = sys.argv[1:] or [m for m in [os.getenv("LLM_MODEL"), *FALLBACKS] if m]
    for m in dict.fromkeys(models):                          # no duplicates, order kept
        check(m)
