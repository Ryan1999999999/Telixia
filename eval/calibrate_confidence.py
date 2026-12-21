"""Calibrates the 0..1 confidence shown in the UI (session 5).

    python eval/calibrate_confidence.py

The reranker (mmarco cross-encoder) returns raw logits (~ -10..11). The API turns them into a
confidence with   confidence = sigmoid((score - CENTER) / SCALE)   and the UI colours it
(green > 0.85, amber 0.70..0.85, red < 0.70). This script measures CENTER and SCALE on real data
instead of guessing them:

  * in-scope questions: the gold questions of eval/gold/retrieval_s2.csv that have an expected
    document (their best source SHOULD look reliable);
  * out-of-scope questions: gold rows without an expected document + a few extra questions
    Telixia must refuse (their best source should look unreliable).

For each question it runs retrieval + reranking ONLY (no LLM call, no quota used), keeps the best
rerank score, then fits a 1-D logistic regression  P(in scope | score)  on those scores:
CENTER = score where P = 0.5, SCALE = how fast P changes around it.

Results: printed table + eval/runs/calibration.json. With ~20 questions this is a small sample:
the values are a reasoned starting point, not a statistical guarantee.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
import time
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")

try:
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except ImportError:
    pass

GOLD = ROOT / "eval" / "gold" / "retrieval_s2.csv"
OUT = ROOT / "eval" / "runs" / "calibration.json"

# Current values in backend/app/services/chat_service.py (starting guesses).
OLD_CENTER, OLD_SCALE = 6.0, 1.5
GREEN, AMBER = 0.85, 0.70

# Questions Telixia must refuse: other operators, off-topic, chit-chat.
EXTRA_OUT_OF_SCOPE = [
    "Quel est le prix du forfait SFR 100 Go ?",
    "Combien coûte la Freebox Pop ?",
    "Quelle est l'offre Bouygues Telecom la moins chère ?",
    "Quel temps fera-t-il demain à Paris ?",
    "How can I go to Paris from Tunis?",
    "Donne-moi une recette de couscous.",
    "Hello, how are you?",
    "Qui a gagné la coupe du monde 2018 ?",
]


def sigmoid(x: float) -> float:
    return 1 / (1 + math.exp(-x))


def confidence(score: float, center: float, scale: float) -> float:
    return sigmoid((score - center) / scale)


def fit_logistic(
    xs: list[float], ys: list[int], l2: float = 0.05, steps: int = 20000, lr: float = 0.05
) -> tuple[float, float]:
    """1-D logistic regression y ~ sigmoid(a*x + b), small L2 penalty on `a` so that it stays
    finite even when the two groups are perfectly separated. Returns (center, scale)."""
    a, b = 1.0, 0.0
    n = len(xs)
    for _ in range(steps):
        ga = gb = 0.0
        for x, y in zip(xs, ys, strict=False):
            p = sigmoid(a * x + b)
            ga += (p - y) * x
            gb += p - y
        a -= lr * (ga / n + l2 * a)
        b -= lr * (gb / n)
    return -b / a, 1 / a


def load_questions() -> list[dict]:
    rows = []
    with GOLD.open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            expected = (r.get("expected_title") or "").strip()
            rows.append(
                {
                    "question": r["question"].strip(),
                    "in_scope": bool(expected),
                    "expected_title": expected or None,
                    "category": r.get("category"),
                    "origin": "gold",
                }
            )
    rows += [
        {"question": q, "in_scope": False, "expected_title": None, "category": "extra_out_of_scope", "origin": "extra"}
        for q in EXTRA_OUT_OF_SCOPE
    ]
    return rows


def main() -> None:
    from telixia.generation.pipeline import RagPipeline

    questions = load_questions()
    print(
        f"{sum(q['in_scope'] for q in questions)} in-scope + "
        f"{sum(not q['in_scope'] for q in questions)} out-of-scope questions. Loading models..."
    )
    t0 = time.perf_counter()
    pipeline = RagPipeline()
    print(f"models loaded in {time.perf_counter() - t0:.1f} s (retrieval + reranking only, no LLM call)\n")

    for q in questions:
        sources, _ = pipeline.retrieve(q["question"], top_k=5)
        best = max(sources, key=lambda s: s.get("rerank_score") or -99) if sources else None
        q["best_score"] = round(float(best["rerank_score"]), 3) if best else -99.0
        q["best_title"] = best.get("title") if best else None
        q["expected_found"] = any(s.get("title") == q["expected_title"] for s in sources) if q["in_scope"] else None

    xs = [q["best_score"] for q in questions]
    ys = [1 if q["in_scope"] else 0 for q in questions]
    center, scale = fit_logistic(xs, ys)

    print(f"{'scope':<5} {'best':>6} {'old':>5} {'new':>5}  question")
    for q in sorted(questions, key=lambda q: q["best_score"], reverse=True):
        old = confidence(q["best_score"], OLD_CENTER, OLD_SCALE)
        new = confidence(q["best_score"], center, scale)
        q["confidence_old"], q["confidence_new"] = round(old, 3), round(new, 3)
        flag = "" if q["expected_found"] in (None, True) else "  (expected doc NOT retrieved)"
        print(
            f"{'IN' if q['in_scope'] else 'OUT':<5} {q['best_score']:>6.2f} {old:>5.2f} {new:>5.2f}  "
            f"{q['question'][:70]}{flag}"
        )

    ins = [q for q in questions if q["in_scope"]]
    outs = [q for q in questions if not q["in_scope"]]

    def summary(key: str) -> str:
        green = sum(q[key] > GREEN for q in ins)
        red_out = sum(q[key] < AMBER for q in outs)
        return f"in-scope shown green: {green}/{len(ins)} | out-of-scope shown red: {red_out}/{len(outs)}"

    print(
        f"\nin-scope best scores : min {min(q['best_score'] for q in ins):.2f}, "
        f"median {sorted(q['best_score'] for q in ins)[len(ins) // 2]:.2f}"
    )
    print(
        f"out-of-scope best    : max {max(q['best_score'] for q in outs):.2f}, "
        f"median {sorted(q['best_score'] for q in outs)[len(outs) // 2]:.2f}"
    )
    print(f"\nOLD  CENTER={OLD_CENTER:.2f} SCALE={OLD_SCALE:.2f}  ->  {summary('confidence_old')}")
    print(f"NEW  CENTER={center:.2f} SCALE={scale:.2f}  ->  {summary('confidence_new')}")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(
            {
                "center": round(center, 2),
                "scale": round(scale, 2),
                "old": {"center": OLD_CENTER, "scale": OLD_SCALE},
                "thresholds": {"green": GREEN, "amber": AMBER},
                "questions": questions,
            },
            ensure_ascii=False,
            indent=1,
        ),
        encoding="utf-8",
    )
    print(f"\nsaved: {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
