"""Step 3.6 (part 2): Ragas evaluation of the saved answers (eval/runs/answers.jsonl).

    python eval/ragas_eval.py --smoke     # 1 question only: checks the judge works
    python eval/ragas_eval.py             # all in-scope questions, resumes where it stopped

Metrics (Ragas 0.4, collections API, LLM-as-judge):
    faithfulness       share of the answer's claims supported by the retrieved contexts
                       (did the LLM invent anything?)
    answer_relevancy   does the answer address the question? (the judge writes questions from
                       the answer; their embeddings are compared with the real question)
    context_recall     share of the reference answer's claims found in the retrieved contexts
                       (did retrieval bring what was needed?)

The judge is a DIFFERENT model from the generator (a model grading its own answers tends to
over-rate them). Settings in .env (defaults shown):
    JUDGE_PROVIDER=nvidia
    JUDGE_MODEL=nvidia/nemotron-3.5-super-vl-120b-a12b
    JUDGE_MAX_TOKENS=4096
Embeddings for answer_relevancy: the local BGE-M3 (no API call).

Out-of-scope questions are not scored by Ragas (a refusal has no claims): their refusal rate
is computed in part 1. Every score is saved as soon as it is computed (eval/runs/ragas_scores.jsonl),
so a quota error loses nothing. Report: docs/ragas_s3.md
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import sys
import time
import warnings
from datetime import datetime
from pathlib import Path
from statistics import mean, median

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

# uuid-utils ships a compiled DLL that Windows Smart App Control may block:
# fall back to the pure-Python stand-in in eval/_shims (same uuid7 function).
try:
    import uuid_utils.compat  # noqa: F401
except ImportError:
    for _name in [n for n in sys.modules if n.startswith("uuid_utils")]:
        del sys.modules[_name]
    sys.path.insert(0, str(ROOT / "eval" / "_shims"))

ANSWERS = ROOT / "eval" / "runs" / "answers.jsonl"
SCORES = ROOT / "eval" / "runs" / "ragas_scores.jsonl"
REPORT = ROOT / "docs" / "ragas_s3.md"
METRICS = ("faithfulness", "answer_relevancy", "context_recall")
BASE_URLS = {
    "nvidia": ("NVIDIA_API_KEY", "https://integrate.api.nvidia.com/v1"),
    "groq": ("GROQ_API_KEY", "https://api.groq.com/openai/v1"),
    "gemini": ("GEMINI_API_KEY", "https://generativelanguage.googleapis.com/v1beta/openai/"),
}

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


# ---------------------------------------------------------------- judge + embeddings
def make_judge():
    from openai import AsyncOpenAI
    from ragas.llms import llm_factory

    provider = os.getenv("JUDGE_PROVIDER", "nvidia")
    model = os.getenv("JUDGE_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    key_name, base_url = BASE_URLS[provider]
    if not os.getenv(key_name):
        raise RuntimeError(f"{key_name} missing in .env")
    client = AsyncOpenAI(api_key=os.getenv(key_name), base_url=base_url, max_retries=6, timeout=180)
    max_tokens = int(os.getenv("JUDGE_MAX_TOKENS", "4096"))
    try:
        llm = llm_factory(model, client=client, max_tokens=max_tokens)
    except TypeError:  # this version takes no extra settings
        llm = llm_factory(model, client=client)
    return llm, f"{provider}:{model}"


def make_embeddings():
    """Local BGE-M3 dense vectors, wrapped in the Ragas embeddings interface."""
    from telixia.core.config import get_settings
    from telixia.core.embeddings import Embedder

    try:
        from ragas.embeddings.base import BaseRagasEmbedding
    except ImportError:
        from ragas.embeddings import BaseRagasEmbedding

    embedder = Embedder(get_settings().embedding_model)

    class BGEM3(BaseRagasEmbedding):
        def embed_text(self, text: str, **kwargs) -> list[float]:
            return self.embed_texts([text])[0]

        def embed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
            return [[float(x) for x in e.dense] for e in embedder.encode(list(texts), batch_size=8)]

        async def aembed_text(self, text: str, **kwargs) -> list[float]:
            return self.embed_text(text)

        async def aembed_texts(self, texts: list[str], **kwargs) -> list[list[float]]:
            return self.embed_texts(texts)

    return BGEM3()


def make_metrics(llm, embeddings) -> dict:
    from ragas.metrics.collections import AnswerRelevancy, ContextRecall, Faithfulness

    return {
        "faithfulness": Faithfulness(llm=llm),
        "answer_relevancy": AnswerRelevancy(llm=llm, embeddings=embeddings),
        "context_recall": ContextRecall(llm=llm),
    }


async def score_one(metric_name: str, scorer, row: dict) -> float:
    if metric_name == "faithfulness":
        res = await scorer.ascore(
            user_input=row["question"], response=row["answer"], retrieved_contexts=row["contexts"]
        )
    elif metric_name == "answer_relevancy":
        res = await scorer.ascore(user_input=row["question"], response=row["answer"])
    else:
        res = await scorer.ascore(
            user_input=row["question"], retrieved_contexts=row["contexts"], reference=row["ground_truth"]
        )
    value = getattr(res, "value", res)
    return float(value)


# ---------------------------------------------------------------- report
def fmt(v) -> str:
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.2f}"


def p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(0.95 * (len(s) - 1)))] if s else 0.0


def write_report(answers: list[dict], scores: dict, judge: str) -> None:
    in_scope = [a for a in answers if a["category"] != "out_of_scope"]
    oos = [a for a in answers if a["category"] == "out_of_scope"]

    def avg(metric, rows):
        vals = [scores.get((r["id"], metric)) for r in rows]
        vals = [v for v in vals if v is not None and not math.isnan(v)]
        return (mean(vals), len(vals)) if vals else (None, 0)

    reading = "_To complete: what do the scores say, which questions fail and why?_"
    if REPORT.exists():
        prev = REPORT.read_text(encoding="utf-8")
        if "## Reading" in prev and "_To complete" not in prev:
            reading = prev.split("## Reading", 1)[1].strip()

    gen = answers[0].get("llm", "?") if answers else "?"
    lines = [
        "# Ragas evaluation (session 3)",
        "",
        f"Date: {datetime.now():%Y-%m-%d %H:%M} | generator: `{gen}` | judge: `{judge}` | "
        f"embeddings (answer relevancy): local BGE-M3 | {len(in_scope)} in-scope questions "
        f"+ {len(oos)} out-of-scope",
        "",
        "## Averages",
        "",
        "| Metric | All | " + " | ".join(sorted({r["category"] for r in in_scope})) + " |",
        "|---|---|" + "---|" * len({r["category"] for r in in_scope}),
    ]
    cats = sorted({r["category"] for r in in_scope})
    for m in METRICS:
        overall, n = avg(m, in_scope)
        cells = [fmt(avg(m, [r for r in in_scope if r["category"] == c])[0]) for c in cats]
        lines.append(f"| {m} | {fmt(overall)} (n={n}) | " + " | ".join(cells) + " |")

    hit = sum(r["retrieval_hit"] for r in in_scope)
    cited = sum(r["check"]["status"] == "ok" for r in in_scope)
    refused = sum(r["check"]["status"] == "refusal" for r in oos)
    lines += [
        "",
        "## Metrics without judge",
        "",
        "| Metric | Value |",
        "|---|---|",
        f"| Retrieval hit (a ground-truth chunk was retrieved) | {hit}/{len(in_scope)} |",
        f"| Answers with valid citations | {cited}/{len(in_scope)} |",
        f"| Out-of-scope questions refused | {refused}/{len(oos)} |",
    ]
    for stage in ("encode", "dense", "rerank", "ttft", "total"):
        vals = [r["timings"][stage] for r in answers if stage in r.get("timings", {})]
        if vals:
            lines.append(f"| Latency {stage} (median / p95) | {median(vals):.0f} / {p95(vals):.0f} ms |")

    lines += [
        "",
        "## Per question",
        "",
        "| # | Category | Question | Faithfulness | Answer relevancy | Context recall | Retrieval hit | Check |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for r in answers:
        q = r["question"] if len(r["question"]) <= 60 else r["question"][:57] + "..."
        vals = [fmt(scores.get((r["id"], m))) for m in METRICS] if r["category"] != "out_of_scope" else ["n/a"] * 3
        lines.append(
            f"| {r['id']} | {r['category']} | {q} | "
            + " | ".join(vals)
            + f" | {'yes' if r['retrieval_hit'] else 'no'} | {r['check']['status']} |"
        )
    lines += ["", "## Reading", "", reading, ""]
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------- main
async def run(args) -> None:
    answers = read_jsonl(ANSWERS)
    if not answers:
        sys.exit("No answers: run python eval/generate_answers.py first")
    done = {(s["id"], s["metric"]): s["value"] for s in read_jsonl(SCORES) if s.get("value") is not None}
    in_scope = [a for a in answers if a["category"] != "out_of_scope" and a["check"]["status"] != "truncated"]
    todo = [(a, m) for a in in_scope for m in METRICS if (a["id"], m) not in done]
    if args.smoke:
        todo = [(in_scope[0], m) for m in METRICS]
    print(
        f"{len(in_scope)} in-scope answers x {len(METRICS)} metrics | already scored {len(done)} | to score {len(todo)}"
    )

    judge_name = (
        os.getenv("JUDGE_PROVIDER", "nvidia") + ":" + os.getenv("JUDGE_MODEL", "nvidia/nemotron-3.5-super-vl-120b-a12b")
    )
    if todo:
        llm, judge_name = make_judge()
        print(f"Judge: {judge_name} | loading BGE-M3 for answer relevancy...")
        metrics = make_metrics(llm, make_embeddings())
        SCORES.parent.mkdir(parents=True, exist_ok=True)
        errors = 0
        with SCORES.open("a", encoding="utf-8") as f:
            for k, (row, m) in enumerate(todo, 1):
                t0 = time.perf_counter()
                try:
                    value = await score_one(m, metrics[m], row)
                    err = None
                except Exception as e:
                    value, err = None, f"{type(e).__name__}: {str(e)[:300]}"
                    errors += 1
                secs = time.perf_counter() - t0
                if value is not None:
                    if (row["id"], m) not in done:  # --smoke may re-score a saved pair
                        f.write(
                            json.dumps(
                                {
                                    "id": row["id"],
                                    "metric": m,
                                    "value": value,
                                    "judge": judge_name,
                                    "seconds": round(secs, 1),
                                }
                            )
                            + "\n"
                        )
                        f.flush()
                    done[(row["id"], m)] = value
                print(
                    f"[{k}/{len(todo)}] {row['id']:<4} {m:<17} "
                    + (f"{value:.2f}" if value is not None else "ERROR")
                    + f"  ({secs:.0f}s)"
                    + (f"\n      {err}" if err else "")
                )
                if errors >= 3 and not args.smoke:
                    print(" -> 3 errors: stopping. Fix the cause (see message), then rerun to resume.")
                    break

    write_report(answers, done, judge_name)
    print(f"\nReport: {REPORT.relative_to(ROOT)}")
    for m in METRICS:
        vals = [done[(a["id"], m)] for a in in_scope if (a["id"], m) in done and not math.isnan(done[(a["id"], m)])]
        if vals:
            print(f"  {m:<17} mean {mean(vals):.2f}  (n={len(vals)})")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true", help="score only the first question (wiring test)")
    asyncio.run(run(ap.parse_args()))


if __name__ == "__main__":
    main()
