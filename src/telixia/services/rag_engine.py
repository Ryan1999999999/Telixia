"""Telixia RAG engine: the single entry point the application calls (session 3, step 7).

    from telixia.services.rag_engine import query_rag

    async for event in query_rag("Le forfait 500 Go 5G+ est-il disponible sans engagement ?"):
        ...

query_rag(query) is an async generator of events (plain dicts, easy to send as JSON / SSE):
    {"type": "status", "stage": "retrieving"}             retrieval + reranking started
    {"type": "token",  "text": "Non, le forfait..."}       a piece of the answer (streamed)
    {"type": "done",   "answer": ..., "sources": [...],    end: numbered sources, compliance
     "check": {...}, "timings": {...}, "cached": false}    check, latency of every stage
    {"type": "error",  "message": "..."}                   something failed (quota, network...)

Design:
  * models are loaded ONCE (BGE-M3, cross-encoder, Qdrant client, LLM client) and reused;
    the first call loads them in a worker thread so the event loop is never blocked;
  * the pipeline is synchronous (PyTorch, HTTP clients): it runs in a worker thread and its
    pieces are handed to the event loop through an asyncio.Queue, so the app stays responsive;
  * one question is processed at a time (asyncio.Lock): the CPU models and the free LLM API
    quota are shared resources;
  * optional answer cache (RAG_CACHE=1 in .env): a question already answered with the same
    configuration is replayed instantly and flagged "cached": true. Useful for live demos on
    the free API (20-80 s queue). Only verified answers (citations OK or correct refusal) are cached.

Run it from the command line:
    python -m telixia.services.rag_engine "Quelle est la duree d'engagement de la Livebox Fibre ?"
"""

from __future__ import annotations

import asyncio
import json
import os
import threading
import time
from pathlib import Path
from typing import AsyncGenerator

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

ROOT = Path(__file__).resolve().parents[3]
CACHE_FILE = ROOT / "data" / "cache" / "answers_cache.json"
CACHEABLE = ("ok", "refusal")


def _normalize(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip(" ?!.")


class RagEngine:
    """Holds the loaded pipeline. Use RagEngine.get(): one shared instance per process."""

    _instance: "RagEngine | None" = None
    _init_lock = threading.Lock()

    def __init__(self, cache: bool | None = None):
        from ..generation.pipeline import RagPipeline

        t0 = time.perf_counter()
        self.pipeline = RagPipeline()
        self.load_seconds = time.perf_counter() - t0
        self.cache_enabled = os.getenv("RAG_CACHE", "0") == "1" if cache is None else cache
        self._lock = asyncio.Lock()
        self._cache = self._load_cache() if self.cache_enabled else {}

    @classmethod
    def get(cls) -> "RagEngine":
        with cls._init_lock:                      # two first requests must not load the models twice
            if cls._instance is None:
                cls._instance = cls()
            return cls._instance

    # ------------------------------------------------------------------ cache
    @property
    def config_id(self) -> str:
        p = self.pipeline
        return f"{p.llm.provider}:{p.llm.model}|{getattr(p.reranker, 'model_name', '?')}|{'+'.join(p.lanes)}|{p.candidates}"

    def _key(self, question: str) -> str:
        return f"{self.config_id}||{_normalize(question)}"

    def _load_cache(self) -> dict:
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ main API
    async def stream(self, query: str) -> AsyncGenerator[dict, None]:
        question = (query or "").strip()
        if not question:
            yield {"type": "error", "message": "empty question"}
            return

        if self.cache_enabled and self._key(question) in self._cache:
            hit = self._cache[self._key(question)]
            yield {"type": "token", "text": hit["answer"]}
            yield {**hit, "type": "done", "cached": True}
            return

        async with self._lock:
            yield {"type": "status", "stage": "retrieving"}
            loop = asyncio.get_running_loop()
            queue: asyncio.Queue = asyncio.Queue()

            def worker() -> None:                  # runs the synchronous pipeline off the event loop
                try:
                    for piece in self.pipeline.stream(question):
                        loop.call_soon_threadsafe(queue.put_nowait, ("token", piece))
                    loop.call_soon_threadsafe(queue.put_nowait, ("done", self.pipeline.last))
                except Exception as e:             # quota, network, Qdrant down...
                    loop.call_soon_threadsafe(queue.put_nowait, ("error", e))

            threading.Thread(target=worker, daemon=True, name="telixia-rag").start()
            while True:
                kind, value = await queue.get()
                if kind == "token":
                    yield {"type": "token", "text": value}
                elif kind == "error":
                    yield {"type": "error", "message": f"{type(value).__name__}: {str(value)[:500]}"}
                    return
                else:
                    result = value
                    break

        done = {
            "type": "done",
            "question": question,
            "answer": result.answer,
            "language": result.language,
            "sources": [{k: s.get(k) for k in ("n", "title", "section", "page", "source_url", "doc_id",
                                                  "rerank_score")} for s in result.sources],
            "check": result.check,
            "timings": {k: round(v, 1) for k, v in result.timings.items()},
            "config": self.config_id,
            "cached": False,
        }
        if self.cache_enabled and result.check.get("status") in CACHEABLE:
            self._cache[self._key(question)] = {k: v for k, v in done.items() if k != "type"}
            self._save_cache()
        yield done


async def query_rag(query: str) -> AsyncGenerator[dict, None]:
    """Streams the answer to `query` as events (see the module docstring)."""
    engine = await asyncio.to_thread(RagEngine.get)     # first call: ~20 s model loading, off the loop
    async for event in engine.stream(query):
        yield event


async def _cli(question: str) -> None:
    t0 = time.perf_counter()
    print(f"QUESTION : {question}\nANSWER   : ", end="", flush=True)
    async for event in query_rag(question):
        if event["type"] == "token":
            print(event["text"], end="", flush=True)
        elif event["type"] == "error":
            print(f"\nERROR    : {event['message']}")
        elif event["type"] == "done":
            print("\n\nSOURCES")
            for s in event["sources"]:
                mark = "*" if s["n"] in event["check"].get("cited", []) else " "
                print(f" {mark}[{s['n']}] {s['title']} | {s['section']} (page {s['page']})")
            t = event["timings"]
            print(f"\nCHECK    : {event['check'].get('status')} | cached: {event['cached']}"
                  + ("" if event["cached"] else f" | first token {t.get('ttft', 0):.0f} ms | total {t.get('total', 0):.0f} ms")
                  + f" | wall clock {time.perf_counter() - t0:.1f} s (model loading included)")


if __name__ == "__main__":
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    os.environ.setdefault("TQDM_DISABLE", "1")
    asyncio.run(_cli(" ".join(sys.argv[1:]) or "Le forfait 500 Go 5G+ est-il disponible sans engagement ?"))