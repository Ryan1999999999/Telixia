"""Unit tests: Pydantic v2 DTOs, Reciprocal Rank Fusion, confidence calibration, chat service logic
and the RAG engine's adaptive reasoning. No network, no model, no database (doubles in conftest.py).
"""

from __future__ import annotations

import asyncio
import math
from types import SimpleNamespace

import pytest
from pydantic import TypeAdapter, ValidationError

from app.schemas.chat import CitationDTO, QueryRequest, StreamEvent, TokenEvent
from tests.conftest import engine_events

# ====================================================================== 1. DTOs (Pydantic v2)


class TestQueryRequest:
    def test_valid_request_gets_defaults(self):
        req = QueryRequest(prompt="  Prix de la Livebox Fibre ?  ")
        assert req.prompt == "Prix de la Livebox Fibre ?"  # whitespace stripped
        assert req.top_k == 5
        assert len(req.session_id) == 36  # generated UUID

    @pytest.mark.parametrize("prompt", ["", "   ", "ab", "?!...", "x" * 2001])
    def test_invalid_prompts_are_rejected(self, prompt):
        with pytest.raises(ValidationError):
            QueryRequest(prompt=prompt)

    @pytest.mark.parametrize("top_k", [1, 5, 10])
    def test_top_k_inside_bounds(self, top_k):
        assert QueryRequest(prompt="Question valide", top_k=top_k).top_k == top_k

    @pytest.mark.parametrize("top_k", [0, -1, 11, 20])
    def test_top_k_outside_bounds(self, top_k):
        # 10 = context budget: 10 parent sections of up to 1024 tokens already fill the LLM prompt
        with pytest.raises(ValidationError):
            QueryRequest(prompt="Question valide", top_k=top_k)

    def test_unknown_fields_are_forbidden(self):
        with pytest.raises(ValidationError):
            QueryRequest(prompt="Question valide", temperature=2)

    def test_session_id_pattern(self):
        with pytest.raises(ValidationError):
            QueryRequest(prompt="Question valide", session_id="a b;DROP")

    def test_filters_are_typed(self):
        assert QueryRequest(prompt="Question", filters={"doc_type": "RC"}).filters.doc_type == "RC"
        with pytest.raises(ValidationError):
            QueryRequest(prompt="Question", filters={"doc_type": "PDF"})


class TestCitationAndEvents:
    def test_citation_is_frozen(self):
        c = CitationDTO(n=1, cited=True, rerank_score=9.0, confidence=0.9)
        with pytest.raises(ValidationError):
            c.confidence = 0.1

    @pytest.mark.parametrize("confidence", [-0.1, 1.5])
    def test_confidence_must_be_a_probability_like_value(self, confidence):
        with pytest.raises(ValidationError):
            CitationDTO(n=1, cited=True, confidence=confidence)

    def test_stream_event_is_a_discriminated_union(self):
        event = TypeAdapter(StreamEvent).validate_python({"type": "token", "content": "Bonjour"})
        assert isinstance(event, TokenEvent)
        with pytest.raises(ValidationError):
            TypeAdapter(StreamEvent).validate_python({"type": "unknown", "content": "x"})


# ====================================================================== 2. Reciprocal Rank Fusion


class TestRRF:
    """The REAL fusion function of the pipeline (not a re-implementation inside the test)."""

    @pytest.fixture
    def rrf(self):
        from telixia.retrieval.fusion import rrf

        return rrf

    def test_document_good_in_both_lanes_wins(self, rrf):
        ranked = rrf({"dense": ["d1", "d2", "d3"], "bm25": ["d1", "d3", "d4"]}, k=60)
        assert [d for d, _, _ in ranked] == ["d1", "d3", "d2", "d4"]
        _doc, score, ranks = ranked[0]
        assert math.isclose(score, 2 / 61)
        assert ranks == {"dense": 1, "bm25": 1}

    def test_agreement_beats_a_single_first_place(self, rrf):
        # d2 is 2nd in both lanes, d1 is 1st in one lane only: with k = 60, agreement wins
        ranked = rrf({"dense": ["d1", "d2"], "bm25": ["d3", "d2"]}, k=60)
        assert ranked[0][0] == "d2"

    def test_duplicates_keep_their_best_rank_and_limit(self, rrf):
        ranked = rrf({"dense": ["d1", "d1", "d2"]}, k=60, limit=1)
        assert len(ranked) == 1 and ranked[0][2] == {"dense": 1}

    def test_empty_input(self, rrf):
        assert rrf({}) == []


# ====================================================================== 3. Confidence calibration


class TestConfidence:
    def test_sigmoid_around_the_calibrated_center(self):
        from app.services.chat_service import CONF_CENTER, _confidence

        assert _confidence(None) is None
        assert _confidence(CONF_CENTER) == 0.5
        assert _confidence(10.58) > 0.85 > _confidence(7.01)  # green vs not green (calibration set)
        assert _confidence(-5.0) < 0.01
        scores = [-3, 0, 3, 6, 9, 12]
        values = [_confidence(s) for s in scores]
        assert values == sorted(values)  # monotonic

    def test_citation_carries_the_confidence(self):
        from app.services.chat_service import _citation

        c = _citation({"n": 1, "cited": True, "rerank_score": 6.0})
        assert c.confidence == 0.5 and c.rerank_score == 6.0


# ====================================================================== 4. Chat service (engine mocked)


async def collect(gen):
    return [e async for e in gen]


class TestChatService:
    async def test_events_are_typed_and_enriched(self, mock_rag_engine, fake_db):
        from app.services.chat_service import chat_events, wait_for_pending_saves

        req = QueryRequest(prompt="Prix Mobicarte ?", session_id="s-1", top_k=3, filters={"doc_type": "RC"})
        events = await collect(chat_events(req))

        assert [e.type for e in events] == ["status", "sources", "status", "token", "token", "done"]
        assert events[0].step == "retrieval" and events[2].step == "generation"
        assert events[1].citations[0].confidence is not None
        done = events[-1]
        assert done.answer == "9,99 € [1]." and done.check.status == "ok"
        assert done.total_latency_ms == done.latency_ms and done.ttft_ms is not None
        assert done.usage.completion_tokens == 30 and done.reasoning.reason == "fast"
        assert "unknown" not in done.timings.model_dump()  # unknown stages are dropped
        assert mock_rag_engine.calls == [{"query": "Prix Mobicarte ?", "top_k": 3, "where": {"doc_type": "RC"}}]

        await wait_for_pending_saves()  # background persistence
        kinds = [type(o).__name__ for o in fake_db.added]
        assert kinds == ["ChatSession", "ChatMessage", "ChatMessage", "LlmCall"]
        answer = fake_db.added[2]
        assert answer.role == "assistant" and len(answer.cited_chunks) == 1

    async def test_cached_answer_is_not_billed(self, mock_rag_engine, fake_db):
        from app.services.chat_service import chat_events, wait_for_pending_saves

        mock_rag_engine.script["events"] = engine_events(cached=True)
        fake_db.get.return_value = object()  # the session already exists
        events = await collect(chat_events(QueryRequest(prompt="Prix Mobicarte ?")))
        assert events[-1].cached is True
        await wait_for_pending_saves()
        assert [type(o).__name__ for o in fake_db.added] == ["ChatMessage", "ChatMessage"]  # no LlmCall

    async def test_engine_error_becomes_an_error_event(self, mock_rag_engine, fake_db):
        from app.services.chat_service import chat_events

        mock_rag_engine.script["events"] = engine_events(fail=True)
        events = await collect(chat_events(QueryRequest(prompt="Prix Mobicarte ?")))
        assert [e.type for e in events] == ["status", "error"]
        assert fake_db.added == []

    async def test_database_failure_never_breaks_the_answer(self, mock_rag_engine, fake_db, caplog):
        from app.services.chat_service import chat_events, wait_for_pending_saves

        fake_db.flush.side_effect = RuntimeError("database down")
        events = await collect(chat_events(QueryRequest(prompt="Prix Mobicarte ?")))
        assert events[-1].type == "done"
        await wait_for_pending_saves()
        assert "could not save exchange" in caplog.text


# ====================================================================== 5. RAG engine: adaptive reasoning


class FakePipeline:
    """Stands in for RagPipeline: scripted answers per reasoning level, no model, no LLM."""

    def __init__(self, answers: dict[str, str], best_score: float = 8.0) -> None:
        self.llm = SimpleNamespace(provider="fake", model="fake-1", reasoning_effort="none")
        self.reranker = SimpleNamespace(model_name="fake-reranker")
        self.lanes, self.candidates = ("dense",), 10
        self.answers, self.best_score = answers, best_score
        self.calls: list[str] = []
        self.last = None

    def stream(self, question, where=None, top_k=5, on_sources=None):
        from telixia.generation.prompts import REFUSAL_FR

        level = self.llm.reasoning_effort
        self.calls.append(level)
        sources = [
            {
                "n": 1,
                "doc_id": "d",
                "title": "T",
                "section": "S",
                "page": 1,
                "rerank_score": self.best_score,
                "chunk_ids": ["c"],
                "text": "Prix : 9,99 €",
            }
        ]
        if on_sources:
            on_sources(sources)
        answer = self.answers[level]
        yield from answer.split(" ")[:1] + [" " + w for w in answer.split(" ")[1:]]
        refusal = answer == REFUSAL_FR
        self.last = SimpleNamespace(
            answer=answer,
            language="fr",
            sources=sources,
            usage=None,
            check={"status": "refusal" if refusal else "ok", "cited": [] if refusal else [1], "invalid": []},
            timings={"total": 1.0},
        )


def make_engine(monkeypatch, pipeline):
    import telixia.services.rag_engine as re_mod

    monkeypatch.setattr(re_mod, "ROUTING", True)
    monkeypatch.setattr(re_mod, "FAST", "none")
    monkeypatch.setattr(re_mod, "DEEP", "low")
    monkeypatch.setattr(re_mod, "ESCALATE_MIN_SCORE", 0.0)
    engine = object.__new__(re_mod.RagEngine)  # no model loading
    engine.pipeline, engine.cache_enabled, engine._cache = pipeline, False, {}
    engine._lock, engine.default_reasoning = asyncio.Lock(), "none"
    return engine


async def run(engine, question):
    events = [e async for e in engine.stream(question)]
    text = "".join(e["content"] for e in events if e["type"] == "token")
    return events, text


class TestAdaptiveReasoning:
    async def test_factual_question_stays_fast(self, monkeypatch):
        pipeline = FakePipeline({"none": "La Mobicarte coûte 9,99 € [1]."})
        events, text = await run(make_engine(monkeypatch, pipeline), "Prix de la Mobicarte ?")
        assert pipeline.calls == ["none"] and text == "La Mobicarte coûte 9,99 € [1]."
        assert events[-1]["reasoning"] == {"level": "none", "reason": "fast"}
        assert pipeline.llm.reasoning_effort == "none"  # restored after the answer

    async def test_comparison_question_goes_deep(self, monkeypatch):
        pipeline = FakePipeline({"low": "La Livebox Max coûte 65,99 € [1]."})
        events, _ = await run(make_engine(monkeypatch, pipeline), "Comparez les offres Livebox")
        assert pipeline.calls == ["low"]
        assert events[-1]["reasoning"] == {"level": "low", "reason": "question"}

    async def test_refusal_with_relevant_sources_escalates(self, monkeypatch):
        from telixia.generation.prompts import REFUSAL_FR

        pipeline = FakePipeline({"none": REFUSAL_FR, "low": "Le forfait coûte 9,99 € [1]."}, best_score=5.0)
        events, text = await run(make_engine(monkeypatch, pipeline), "Prix du forfait ?")
        assert pipeline.calls == ["none", "low"]
        assert "Je ne trouve pas" not in text  # the fast refusal is never shown
        assert text == "Le forfait coûte 9,99 € [1]."
        assert any(e["type"] == "status" and "approfondie" in e["message"] for e in events)
        assert events[-1]["reasoning"] == {"level": "low", "reason": "escalated"}

    async def test_refusal_without_relevant_sources_is_kept(self, monkeypatch):
        from telixia.generation.prompts import REFUSAL_FR

        pipeline = FakePipeline({"none": REFUSAL_FR}, best_score=-4.0)
        events, text = await run(make_engine(monkeypatch, pipeline), "Prix du forfait SFR ?")
        assert pipeline.calls == ["none"] and text == REFUSAL_FR
        assert events[-1]["check"]["status"] == "refusal"

    async def test_empty_question_is_an_error(self, monkeypatch):
        events, _ = await run(make_engine(monkeypatch, FakePipeline({})), "   ")
        assert events == [{"type": "error", "message": "empty question"}]


def test_session3_deliverable_path_reexports_the_engine():
    import telixia.services.rag_engine as engine
    from app.services import rag_engine

    assert rag_engine.query_rag is engine.query_rag and rag_engine.RagEngine is engine.RagEngine
