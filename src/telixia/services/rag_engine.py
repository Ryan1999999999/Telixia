"""Telixia RAG engine: the single entry point the application calls (sessions 3 and 4).

    from telixia.services.rag_engine import query_rag

    async for event in query_rag("Le forfait 500 Go 5G+ est-il disponible sans engagement ?"):
        ...

query_rag(query, top_k=5, where=None) is an async generator of events (plain dicts):
    {"type": "status",  "message": "..."}                    retrieval + reranking started
    {"type": "sources", "chunks": [...]}                     sources found (before the LLM starts)
    {"type": "token",   "content": "Non, le forfait..."}     a piece of the answer (streamed)
    {"type": "done",    "answer", "sources", "check",        end: compliance check, latency of
     "timings", "usage", "llm", "cached"}                    every stage, tokens used
    {"type": "error",   "message": "..."}                    something failed (quota, network...)

Design:
  * models are loaded ONCE (BGE-M3, cross-encoder, Qdrant client, LLM client) and reused;
  * the pipeline is synchronous (PyTorch, HTTP clients): it runs in a worker thread and hands its
    pieces to the event loop through an asyncio.Queue, so the event loop is never blocked;
  * one question at a time (asyncio.Lock): CPU models and the free LLM quota are shared. The lock
    is released by the worker when it really finishes, so a cancelled request never overlaps the next;
  * cancellation: if the client disconnects, the worker stops at the next token (backpressure);
  * optional cache (RAG_CACHE=1): a verified answer (citations OK or correct refusal) to the same
    question with the same settings is replayed instantly, flagged "cached": true;
  * each source carries its full section text ("text", control characters removed) for the
    frontend's source drawer, plus a 300-character "snippet" (session 5).

Command line:
    python -m telixia.services.rag_engine "Quelle est la duree d'engagement de la Livebox Fibre ?"
"""

from __future__ import annotations

import asyncio
import json
import os
import re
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
SNIPPET_CHARS = 300


def _normalize(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip(" ?!.")


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")      # PDF leftovers such as \u0007 (bullets)


def _public_source(s: dict, cited: list[int]) -> dict:
    """Source as sent to clients: metadata, a short snippet and the full section text (for the drawer)."""
    text = " ".join(_CONTROL.sub(" ", s.get("text") or "").split())
    return {"n": s.get("n"), "cited": s.get("n") in cited, "doc_id": s.get("doc_id"),
            "parent_id": s.get("parent_id"),
            "title": s.get("title"), "section": s.get("section"), "page": s.get("page"),
            "source_url": s.get("source_url"), "rerank_score": s.get("rerank_score"),
            "chunk_ids": [str(c) for c in s.get("chunk_ids", [])],
            "snippet": text[:SNIPPET_CHARS] or None,
            "text": text or None}


def _usage_dict(usage) -> dict | None:
    if usage is None:
        return None
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    return {"prompt_tokens": get("prompt_tokens"), "completion_tokens": get("completion_tokens")}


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

    @classmethod
    def loaded(cls) -> bool:
        return cls._instance is not None

    # ------------------------------------------------------------------ cache
    @property
    def config_id(self) -> str:
        p = self.pipeline
        return f"{p.llm.provider}:{p.llm.model}|{getattr(p.reranker, 'model_name', '?')}|{'+'.join(p.lanes)}|{p.candidates}"

    def _key(self, question: str, top_k: int, where: dict | None) -> str:
        flt = json.dumps(where or {}, sort_keys=True)
        return f"{self.config_id}|k{top_k}|{flt}||{_normalize(question)}"

    def _load_cache(self) -> dict:
        try:
            return json.loads(CACHE_FILE.read_text(encoding="utf-8"))
        except (FileNotFoundError, json.JSONDecodeError):
            return {}

    def _save_cache(self) -> None:
        CACHE_FILE.parent.mkdir(parents=True, exist_ok=True)
        CACHE_FILE.write_text(json.dumps(self._cache, ensure_ascii=False, indent=1), encoding="utf-8")

    # ------------------------------------------------------------------ main API
    async def stream(self, query: str, top_k: int = 5, where: dict | None = None) -> AsyncGenerator[dict, None]:
        question = (query or "").strip()
        if not question:
            yield {"type": "error", "message": "empty question"}
            return
        key = self._key(question, top_k, where)

        if self.cache_enabled and key in self._cache:
            hit = self._cache[key]
            yield {"type": "sources", "chunks": hit["sources"]}
            yield {"type": "token", "content": hit["answer"]}
            yield {**hit, "type": "done", "cached": True}
            return

        await self._lock.acquire()                # released by the worker when it really ends
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()

        def put(item) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker() -> None:
            try:
                gen = self.pipeline.stream(question, where=where, top_k=top_k,
                                           on_sources=lambda srcs: put(("sources", srcs)))
                for piece in gen:
                    if stop.is_set():             # client gone: stop reading the LLM stream
                        gen.close()
                        put(("cancelled", None))
                        return
                    put(("token", piece))
                put(("done", self.pipeline.last))
            except Exception as e:                # quota, network, Qdrant down...
                put(("error", e))
            finally:
                loop.call_soon_threadsafe(self._lock.release)

        try:
            yield {"type": "status", "message": "Recherche dans les documents Orange..."}
            threading.Thread(target=worker, daemon=True, name="telixia-rag").start()
        except BaseException:
            self._lock.release()                  # the worker never started
            raise

        try:
            while True:
                kind, value = await queue.get()
                if kind == "sources":
                    yield {"type": "sources", "chunks": [_public_source(s, []) for s in value]}
                elif kind == "token":
                    yield {"type": "token", "content": value}
                elif kind == "error":
                    yield {"type": "error", "message": f"{type(value).__name__}: {str(value)[:500]}"}
                    return
                elif kind == "cancelled":
                    return
                else:
                    result = value
                    break
        finally:
            stop.set()                            # no-op if finished; stops the worker if cancelled

        cited = result.check.get("cited", [])
        llm = self.pipeline.llm
        done = {
            "type": "done",
            "question": question,
            "answer": result.answer,
            "language": result.language,
            "sources": [_public_source(s, cited) for s in result.sources],
            "check": result.check,
            "timings": {k: round(v, 1) for k, v in result.timings.items()},
            "usage": _usage_dict(result.usage),
            "llm": {"provider": llm.provider, "model": llm.model},
            "config": self.config_id,
            "cached": False,
        }
        if self.cache_enabled and result.check.get("status") in CACHEABLE:
            self._cache[key] = {k: v for k, v in done.items() if k != "type"}
            self._save_cache()
        yield done


async def query_rag(query: str, top_k: int = 5, where: dict | None = None) -> AsyncGenerator[dict, None]:
    """Streams the answer to `query` as events (see the module docstring)."""
    engine = await asyncio.to_thread(RagEngine.get)     # first call: ~20 s model loading, off the loop
    async for event in engine.stream(query, top_k=top_k, where=where):
        yield event


async def _cli(question: str) -> None:
    t0 = time.perf_counter()
    print(f"QUESTION : {question}\nANSWER   : ", end="", flush=True)
    async for event in query_rag(question):
        if event["type"] == "token":
            print(event["content"], end="", flush=True)
        elif event["type"] == "error":
            print(f"\nERROR    : {event['message']}")
        elif event["type"] == "done":
            print("\n\nSOURCES")
            for s in event["sources"]:
                print(f" {'*' if s['cited'] else ' '}[{s['n']}] {s['title']} | {s['section']} (page {s['page']})")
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
