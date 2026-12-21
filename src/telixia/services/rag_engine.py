"""Telixia RAG engine: the single entry point the application calls (sessions 3, 4 and 5).

    from telixia.services.rag_engine import query_rag

    async for event in query_rag("Le forfait 500 Go 5G+ est-il disponible sans engagement ?"):
        ...

query_rag(query, top_k=5, where=None) is an async generator of events (plain dicts):
    {"type": "status",  "message": "..."}                    retrieval started / deeper analysis
    {"type": "sources", "chunks": [...]}                     sources found (before the LLM starts)
    {"type": "token",   "content": "Non, le forfait..."}     a piece of the answer (streamed)
    {"type": "done",    "answer", "sources", "check",        end: compliance check, latency of
     "timings", "usage", "llm", "reasoning", "cached"}       every stage, tokens, reasoning level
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
    frontend's source drawer, plus a 300-character "snippet" (session 5);
  * adaptive reasoning (session 5, RAG_ROUTING=1): the hidden reasoning of the LLM is slow, so it
    is only used when the question needs it:
      - a comparison / synthesis question ("comparez", "différences", "toutes les offres"...)
        goes straight to the DEEP level (LLM_REASONING_DEEP, default "low");
      - any other question uses the FAST level (LLM_REASONING_FAST, default "none");
      - escalation: if the FAST answer is the refusal sentence although relevant sources exist
        (best rerank score >= RAG_ESCALATE_MIN_SCORE), the question is asked again at the DEEP
        level. The FAST refusal is never shown: while a FAST answer still looks like the start of
        the refusal sentence, its tokens are held back (a real answer diverges after a few words).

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
import unicodedata
from collections.abc import AsyncGenerator
from pathlib import Path

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

from ..generation.prompts import REFUSAL_EN, REFUSAL_FR

ROOT = Path(__file__).resolve().parents[3]
CACHE_FILE = ROOT / "data" / "cache" / "answers_cache.json"
CACHEABLE = ("ok", "refusal")
SNIPPET_CHARS = 300

# ------------------------------------------------------------------ adaptive reasoning settings
ROUTING = os.getenv("RAG_ROUTING", "1") == "1"
FAST = os.getenv("LLM_REASONING_FAST", "none")
DEEP = os.getenv("LLM_REASONING_DEEP", "low")
ESCALATE_MIN_SCORE = float(os.getenv("RAG_ESCALATE_MIN_SCORE", "0.0"))

# Questions that ask to compare, list or summarise several offers: the answer has to be built
# from several sources, which is what the model's reasoning is for. Matched on the question
# lower-cased and WITHOUT accents, and tolerant to frequent typos ("moin cher", "differences").
_DEEP_QUESTION = re.compile(
    r"compar|differen|\bversus\b|\bvs\b|meilleur|moins? cher|le plus (bas|cher|avantageu|economique)|"
    r"plus avantageu|avantages?\b|inconvenient|resum|synthes|\btou(te)?s les\b|"
    r"quel(le)?s? (sont les )?offres|\bliste\b|"
    r"\bbest\b|cheapest|lowest|summar|pros and cons|\ball (the )?(plans|offers)\b|which (plan|offer)",
)

_REFUSALS = [" ".join(r.casefold().replace("’", "'").split()) for r in (REFUSAL_FR, REFUSAL_EN)]


def _normalize(question: str) -> str:
    return " ".join(question.casefold().split()).rstrip(" ?!.")


def _plain(text: str) -> str:
    """Lower case, accents removed: "Différences" -> "differences"."""
    decomposed = unicodedata.normalize("NFKD", text.casefold())
    return "".join(ch for ch in decomposed if not unicodedata.combining(ch))


def needs_deep_reasoning(question: str) -> bool:
    """True for comparison / synthesis questions (see _DEEP_QUESTION)."""
    return bool(_DEEP_QUESTION.search(_plain(question)))


def could_be_refusal(text: str) -> bool:
    """True while `text` is still compatible with one of the fixed refusal sentences
    (a prefix of it, or the whole sentence). A real answer stops matching after a few words."""
    t = " ".join(text.casefold().replace("’", "'").replace("*", "").split())
    if not t:
        return True
    for ref in _REFUSALS:
        n = min(len(t), len(ref))
        if t[:n] == ref[:n]:
            return True
    return False


_CONTROL = re.compile(r"[\x00-\x08\x0b-\x1f\x7f]")  # PDF leftovers such as \u0007 (bullets)


def _public_source(s: dict, cited: list[int]) -> dict:
    """Source as sent to clients: metadata, a short snippet and the full section text (for the drawer)."""
    text = " ".join(_CONTROL.sub(" ", s.get("text") or "").split())
    return {
        "n": s.get("n"),
        "cited": s.get("n") in cited,
        "doc_id": s.get("doc_id"),
        "parent_id": s.get("parent_id"),
        "title": s.get("title"),
        "section": s.get("section"),
        "page": s.get("page"),
        "source_url": s.get("source_url"),
        "rerank_score": s.get("rerank_score"),
        "chunk_ids": [str(c) for c in s.get("chunk_ids", [])],
        "snippet": text[:SNIPPET_CHARS] or None,
        "text": text or None,
    }


def _usage_dict(usage) -> dict | None:
    if usage is None:
        return None
    get = (lambda k: usage.get(k)) if isinstance(usage, dict) else (lambda k: getattr(usage, k, None))
    return {"prompt_tokens": get("prompt_tokens"), "completion_tokens": get("completion_tokens")}


class RagEngine:
    """Holds the loaded pipeline. Use RagEngine.get(): one shared instance per process."""

    _instance: RagEngine | None = None
    _init_lock = threading.Lock()

    def __init__(self, cache: bool | None = None):
        from ..generation.pipeline import RagPipeline

        t0 = time.perf_counter()
        self.pipeline = RagPipeline()
        self.load_seconds = time.perf_counter() - t0
        self.cache_enabled = os.getenv("RAG_CACHE", "0") == "1" if cache is None else cache
        self._lock = asyncio.Lock()
        self._cache = self._load_cache() if self.cache_enabled else {}
        self.default_reasoning = getattr(self.pipeline.llm, "reasoning_effort", "")

    @classmethod
    def get(cls) -> RagEngine:
        with cls._init_lock:  # two first requests must not load the models twice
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
        routing = f"route:{FAST}/{DEEP}" if ROUTING else f"fixed:{self.default_reasoning or '-'}"
        return (
            f"{p.llm.provider}:{p.llm.model}|{getattr(p.reranker, 'model_name', '?')}|"
            f"{'+'.join(p.lanes)}|{p.candidates}|{routing}"
        )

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

        await self._lock.acquire()  # released by the worker when it really ends
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue = asyncio.Queue()
        stop = threading.Event()
        llm = self.pipeline.llm

        def put(item) -> None:
            loop.call_soon_threadsafe(queue.put_nowait, item)

        def worker() -> None:
            if ROUTING:
                deep = needs_deep_reasoning(question)
                level, reason = (DEEP, "question") if deep else (FAST, "fast")
            else:
                level, reason = self.default_reasoning, "fixed"
            attempt = 0
            try:
                while True:
                    llm.reasoning_effort = level  # read by the LLM client at each call
                    # Hold the FAST answer back while it may still be the refusal sentence.
                    hold = ROUTING and level == FAST and attempt == 0
                    held: list[str] = []
                    best = {"score": None}

                    def on_sources(srcs, first=(attempt == 0), best=best):
                        scores = [s.get("rerank_score") for s in srcs if s.get("rerank_score") is not None]
                        best["score"] = max(scores) if scores else None
                        if first:
                            put(("sources", srcs))

                    gen = self.pipeline.stream(question, where=where, top_k=top_k, on_sources=on_sources)
                    for piece in gen:
                        if stop.is_set():  # client gone: stop reading the LLM stream
                            gen.close()
                            put(("cancelled", None))
                            return
                        if not hold:
                            put(("token", piece))
                            continue
                        held.append(piece)
                        if not could_be_refusal("".join(held)):
                            hold = False  # a real answer: release what was held
                            put(("token", "".join(held)))
                            held = []

                    result = self.pipeline.last
                    if result is None:  # pragma: no cover  (the pipeline always sets it)
                        raise RuntimeError("the pipeline produced no answer")
                    if hold:  # the whole FAST answer looked like a refusal
                        relevant = best["score"] is not None and best["score"] >= ESCALATE_MIN_SCORE
                        if result.check.get("status") == "refusal" and relevant:
                            level, reason, attempt = DEEP, "escalated", attempt + 1
                            put(("status", "Analyse approfondie des sources..."))
                            continue
                        if held:
                            put(("token", "".join(held)))
                    put(("done", (result, level, reason)))
                    return
            except Exception as e:  # quota, network, Qdrant down...
                put(("error", e))
            finally:
                llm.reasoning_effort = self.default_reasoning
                loop.call_soon_threadsafe(self._lock.release)

        try:
            yield {"type": "status", "message": "Recherche dans les documents Orange..."}
            threading.Thread(target=worker, daemon=True, name="telixia-rag").start()
        except BaseException:
            self._lock.release()  # the worker never started
            raise

        try:
            while True:
                kind, value = await queue.get()
                if kind == "sources":
                    yield {"type": "sources", "chunks": [_public_source(s, []) for s in value]}
                elif kind == "token":
                    yield {"type": "token", "content": value}
                elif kind == "status":
                    yield {"type": "status", "message": value}
                elif kind == "error":
                    yield {"type": "error", "message": f"{type(value).__name__}: {str(value)[:500]}"}
                    return
                elif kind == "cancelled":
                    return
                else:
                    result, level, reason = value
                    break
        finally:
            stop.set()  # no-op if finished; stops the worker if cancelled

        cited = result.check.get("cited", [])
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
            "reasoning": {"level": level or "default", "reason": reason},
            "config": self.config_id,
            "cached": False,
        }
        if self.cache_enabled and result.check.get("status") in CACHEABLE:
            self._cache[key] = {k: v for k, v in done.items() if k != "type"}
            self._save_cache()
        yield done


async def query_rag(query: str, top_k: int = 5, where: dict | None = None) -> AsyncGenerator[dict, None]:
    """Streams the answer to `query` as events (see the module docstring)."""
    engine = await asyncio.to_thread(RagEngine.get)  # first call: ~20 s model loading, off the loop
    async for event in engine.stream(query, top_k=top_k, where=where):
        yield event


async def _cli(question: str) -> None:
    t0 = time.perf_counter()
    print(f"QUESTION : {question}\nANSWER   : ", end="", flush=True)
    async for event in query_rag(question):
        if event["type"] == "token":
            print(event["content"], end="", flush=True)
        elif event["type"] == "status" and "approfondie" in event["message"]:
            print(f"[{event['message']}] ", end="", flush=True)
        elif event["type"] == "error":
            print(f"\nERROR    : {event['message']}")
        elif event["type"] == "done":
            print("\n\nSOURCES")
            for s in event["sources"]:
                print(f" {'*' if s['cited'] else ' '}[{s['n']}] {s['title']} | {s['section']} (page {s['page']})")
            t = event["timings"]
            r = event.get("reasoning") or {}
            print(
                f"\nCHECK    : {event['check'].get('status')} | cached: {event['cached']}"
                f" | reasoning: {r.get('level')} ({r.get('reason')})"
                + (
                    ""
                    if event["cached"]
                    else f" | first token {t.get('ttft', 0):.0f} ms | total {t.get('total', 0):.0f} ms"
                )
                + f" | wall clock {time.perf_counter() - t0:.1f} s (model loading included)"
            )


if __name__ == "__main__":
    import sys
    import warnings

    warnings.filterwarnings("ignore")
    os.environ.setdefault("TQDM_DISABLE", "1")
    asyncio.run(_cli(" ".join(sys.argv[1:]) or "Le forfait 500 Go 5G+ est-il disponible sans engagement ?"))
