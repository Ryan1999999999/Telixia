# Telixia — Telecom Intelligence Copilot

[![CI](https://github.com/Ryan1999999999/Telixia/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Ryan1999999999/Telixia/actions/workflows/ci.yml)

Governed RAG copilot on Orange's contractual documents: streamed answers, every claim cited, measured performance.
Frontend guide: [frontend/README.md](frontend/README.md).

## Backlog: planned extensions (after the core)
- **Arabizi / Tunisian Derja mode**: LLM query rewriting (Arabizi -> French) before retrieval,
  evaluated on 10 Arabizi questions (Recall@5 with vs. without rewriting).

## Team & responsibilities

Solo project: **Rayen Sghairi** (M2 AI & Big Data / BI).

| Area | Responsible | Status |
|---|---|---|
| Framing, data sourcing, documentation | Rayen Sghairi | done (S1) |
| Infrastructure (Docker Compose, PostgreSQL, Qdrant) | Rayen Sghairi | done (S2) |
| Ingestion, chunking, embeddings | Rayen Sghairi | done (S2) |
| Retrieval (hybrid, reranker, evaluation) | Rayen Sghairi | S3 |
| Text-to-SQL, KPI layer | Rayen Sghairi | S4 |
| API, router, UI, CI/CD | Rayen Sghairi | S5-S7 |

## Ingestion (standalone)

    python scripts/ingest.py            # downloads the corpus if missing, builds chunks if stale, indexes
    python scripts/search_test.py --demo

Result: 147 documents -> 1,592 parents -> 3,749 chunks (612 tables), 936 boilerplate blocks
and 1,071 boilerplate lines removed. Deterministic: same corpus, same chunk ids.

## Quality & CI (session 6)

The test suite is **hermetic**: no database, no Qdrant, no model, no LLM call, no secret. Every external I/O is a
deterministic test double (`backend/tests/conftest.py`), so the suite is fast, free and reproducible.

```powershell
cd backend
python -m pytest -v                                  # 89 tests, < 3 s
python -m pytest --cov=app --cov-config=../pyproject.toml --cov-report=term-missing   # coverage (gate: 80 %)
cd ..
ruff check .                                         # lint (rules in pyproject.toml)
ruff format --check .                                # formatting
mypy backend/app backend/main.py                     # static typing (pydantic plugin)
```

| Level | File | What it checks |
|---|---|---|
| Unit | `tests/test_rag_pipeline.py` | Pydantic DTOs (bounds, frozen, discriminated union), real RRF fusion, confidence calibration, chat service + persistence, adaptive reasoning (routing, escalation) with a fake pipeline |
| Unit | `tests/test_routing.py` | deep-reasoning detection, refusal-prefix detection |
| Unit | `tests/test_database.py` | session dependency rollback, schema creation, DB probe |
| Integration | `tests/test_api_endpoints.py` | every endpoint through `httpx.AsyncClient` + `ASGITransport` (in memory): health, 422/404/500/503 errors, SSE protocol (event order, JSON payloads), documents, history, OpenAPI |
| Semantic (not in CI) | `eval/` | golden dataset + Ragas (faithfulness, relevancy, recall) — needs the real LLM, run before a release |

**CI** (`.github/workflows/ci.yml`, on every push and pull request): Ruff lint + format and Mypy in parallel, then Pytest
with a coverage gate, plus a frontend job (ESLint, TypeScript, Next.js build). The CI installs only
`backend/requirements-ci.txt` (no torch, no models). With branch protection on `main`, a red check blocks the merge.
