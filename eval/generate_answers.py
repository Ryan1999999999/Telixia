"""Step 3.6 (part 1): runs the full RAG pipeline on the golden benchmark and saves the outputs.

    python eval/generate_answers.py                 # resumes where it stopped
    python eval/generate_answers.py --force         # regenerates everything

For each question of data/benchmark_golden.json it stores, in eval/runs/answers.jsonl:
    answer, contexts (texts sent to the LLM), retrieved chunk ids, citation check, latency.
One line is written per question, so a quota error or Ctrl+C loses nothing: rerun to resume.

It also computes the metrics that need no LLM judge:
    retrieval hit        a ground-truth chunk is among the retrieved chunks (context recall by id)
    citation check       answers whose [n] citations all point to real sources
    refusal accuracy     out-of-scope questions refused, in-scope questions answered
    latency              median / p95 per stage
The LLM-judged metrics (faithfulness, answer relevancy, context recall) come in part 2.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import warnings
from pathlib import Path
from statistics import median

os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

GOLDEN = ROOT / "data" / "benchmark_golden.json"
OUT = ROOT / "eval" / "runs" / "answers.jsonl"


def p95(values: list[float]) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, round(0.95 * (len(s) - 1)))] if s else 0.0


def load_done(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    with path.open(encoding="utf-8") as f:
        return {r["question"]: r for r in map(json.loads, f) if r.get("answer") is not None}


def summary(rows: list[dict]) -> None:
    in_scope = [r for r in rows if r["category"] != "out_of_scope"]
    oos = [r for r in rows if r["category"] == "out_of_scope"]
    hit = [r for r in in_scope if r["retrieval_hit"]]
    cited_ok = [r for r in in_scope if r["check"]["status"] == "ok"]
    answered = [r for r in in_scope if r["check"]["status"] != "refusal"]
    refused = [r for r in oos if r["check"]["status"] == "refusal"]
    print("\n" + "=" * 70)
    print(f"Questions: {len(rows)} ({len(in_scope)} in scope, {len(oos)} out of scope)")
    if in_scope:
        print(
            f"Retrieval hit (ground-truth chunk retrieved): {len(hit)}/{len(in_scope)} = {len(hit) / len(in_scope):.0%}"
        )
        print(
            f"Answered with valid citations:               {len(cited_ok)}/{len(in_scope)} = {len(cited_ok) / len(in_scope):.0%}"
        )
        print(f"In-scope answered (not wrongly refused):     {len(answered)}/{len(in_scope)}")
    if oos:
        print(f"Out-of-scope correctly refused:              {len(refused)}/{len(oos)}")
    for stage in ("encode", "dense", "rerank", "ttft", "total"):
        vals = [r["timings"][stage] for r in rows if stage in r.get("timings", {})]
        if vals:
            print(f"Latency {stage:<7} median {median(vals):>8.0f} ms   p95 {p95(vals):>8.0f} ms")
    problems = [r for r in in_scope if r["check"]["status"] != "ok" or not r["retrieval_hit"]]
    if problems:
        print("\nTo look at:")
        for r in problems:
            print(
                f"  {r['id']:<4} retrieval_hit={r['retrieval_hit']!s:<5} check={r['check']['status']:<17} "
                f"{r['question'][:55]}"
            )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true", help="regenerate every answer")
    args = ap.parse_args()

    golden = json.loads(GOLDEN.read_text(encoding="utf-8"))
    not_validated = [g["id"] for g in golden if not g.get("validated")]
    if not_validated:
        print(f"WARNING: not validated yet: {', '.join(not_validated)} (python eval/review_golden.py)")
    OUT.parent.mkdir(parents=True, exist_ok=True)
    if args.force and OUT.exists():
        OUT.unlink()
    done = load_done(OUT)
    todo = [g for g in golden if g["question"] not in done]
    print(f"{len(golden)} questions | already done {len(golden) - len(todo)} | to run {len(todo)}")

    if todo:
        from telixia.generation.pipeline import RagPipeline

        t0 = time.perf_counter()
        rag = RagPipeline()
        print(f"Pipeline ready in {time.perf_counter() - t0:.0f}s | LLM {rag.llm.provider}:{rag.llm.model}\n")
        with OUT.open("a", encoding="utf-8") as f:
            for k, g in enumerate(todo, 1):
                try:
                    r = rag.ask(g["question"])
                except Exception as e:  # quota, network: keep what is done
                    print(f"{g['id']:<4} ERROR: {str(e)[:250]}\n -> stopped; rerun later to resume.")
                    break
                retrieved = [cid for s in r.sources for cid in s["chunk_ids"]]
                row = {
                    "id": g["id"],
                    "question": g["question"],
                    "category": g["category"],
                    "lang": g["lang"],
                    "ground_truth": g["ground_truth"],
                    "ground_truth_contexts": g["ground_truth_contexts"],
                    "answer": r.answer,
                    "contexts": [f"{s['title']} | {s['section']}\n{s['text']}" for s in r.sources],
                    "retrieved_chunk_ids": retrieved,
                    "retrieval_hit": bool(set(retrieved) & set(g["ground_truth_contexts"])),
                    "check": r.check,
                    "timings": {k2: round(v, 1) for k2, v in r.timings.items()},
                    "llm": f"{rag.llm.provider}:{rag.llm.model}",
                }
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
                f.flush()
                done[g["question"]] = row
                print(
                    f"[{k}/{len(todo)}] {g['id']:<4} hit={row['retrieval_hit']!s:<5} "
                    f"check={r.check['status']:<9} ttft {r.timings.get('ttft', 0) / 1000:5.1f}s | "
                    f"{r.answer[:70].replace(chr(10), ' ')}"
                )

    order = {g["question"]: i for i, g in enumerate(golden)}
    summary(sorted(done.values(), key=lambda r: order.get(r["question"], 999)))
    print(f"\nSaved {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
