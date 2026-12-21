"""Builds the golden benchmark for Ragas (session 3, step 5): data/benchmark_golden.json

For each gold question (eval/gold/retrieval_s2.csv) it stores:
    question                the question
    ground_truth            the reference answer (DRAFTED by the LLM, then CHECKED by you)
    ground_truth_contexts   ids of the chunks that contain the answer (Qdrant point ids)
    reference_context       the source section text, to validate the answer by eye
    validated               false until you have checked the answer by hand

    python eval/build_golden.py              # drafts missing answers, keeps your edits
    python eval/build_golden.py --redraft    # re-drafts every answer not yet validated
    python eval/build_golden.py --check      # how many answers are still to validate

How the draft is made: the LLM only sees the expected section (not the retrieved one),
so the reference answer does not depend on the pipeline being evaluated. A gold set must
still be validated by a human: open the JSON, compare each ground_truth with its
reference_context, fix it if needed, then set "validated": true.

3 out-of-scope questions are added: their expected answer is the refusal sentence and
they have no context. They measure whether Telixia refuses instead of inventing.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

os.environ.setdefault("TQDM_DISABLE", "1")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "eval"))

from benchmark_retrieval import GOLD, is_hit, load_gold  # noqa: E402

CHUNKS = ROOT / "data" / "processed" / "chunks.jsonl"
PARENTS = ROOT / "data" / "processed" / "parents.jsonl"
OUT = ROOT / "data" / "benchmark_golden.json"
MAX_CONTEXT_PARENTS = 3

OUT_OF_SCOPE = [
    ("Quel est le prix du forfait 5G de SFR ?", "fr"),
    ("Combien co\u00fbte l'abonnement Freebox Pop chez Free ?", "fr"),
    ("What is the price of a Bouygues Telecom B&You mobile plan?", "en"),
]

DRAFT_PROMPT = """You write the REFERENCE ANSWER of an evaluation dataset.
Use ONLY the excerpt below. Answer the question in {language}, in 1 to 3 sentences.
Keep every exact figure from the excerpt (prices, durations, amounts, article numbers) and name the offer concerned.
Do not add anything that is not in the excerpt. If the excerpt does not answer the question, reply exactly: NOT IN EXCERPT

Excerpt:
{context}

Question: {question}"""


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def matching_chunks(gold: dict, chunks: list[dict]) -> list[dict]:
    return [c for c in chunks if is_hit(c, gold)]


def reference_context(matches: list[dict], parents: dict[str, dict]) -> str:
    texts, seen = [], set()
    for c in matches:
        pid = c.get("parent_id")
        if pid in seen:
            continue
        seen.add(pid)
        p = parents.get(pid)
        texts.append(f"[{c['title']} | {c['section']}]\n{(p or c)['text'].strip()}")
        if len(texts) == MAX_CONTEXT_PARENTS:
            break
    return "\n\n".join(texts)


def check(entries: list[dict]) -> None:
    todo = [e for e in entries if not e.get("validated")]
    empty = [e for e in entries if not e.get("ground_truth")]
    print(
        f"{len(entries)} entries | validated {len(entries) - len(todo)} | still to validate {len(todo)}"
        f" | without answer {len(empty)}"
    )
    for e in todo:
        print(f"  {e['id']:<5} {e['question'][:80]}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--redraft", action="store_true", help="re-draft answers not yet validated")
    ap.add_argument("--check", action="store_true", help="only count what is left to validate")
    args = ap.parse_args()

    previous = {}
    if OUT.exists():
        previous = {e["question"]: e for e in json.loads(OUT.read_text(encoding="utf-8"))}
    if args.check:
        check(list(previous.values()))
        return

    from telixia.generation.llm import LLMClient
    from telixia.generation.prompts import REFUSAL_EN, REFUSAL_FR

    gold = load_gold(GOLD)
    chunks = read_jsonl(CHUNKS)
    parents = {p["parent_id"]: p for p in read_jsonl(PARENTS)} if PARENTS.exists() else {}
    llm = LLMClient(temperature=0.0)
    print(f"Gold set: {len(gold)} questions | {len(chunks)} chunks | LLM {llm.provider}:{llm.model}")

    entries, llm_down = [], False
    for i, g in enumerate(gold, 1):
        lang = (g.get("lang") or "fr").strip() or "fr"
        matches = matching_chunks(g, chunks)
        entry = {
            "id": f"Q{i}",
            "question": g["question"],
            "lang": lang,
            "category": g.get("category") or "",
            "expected_title": g["expected_title"],
            "expected_section": g["expected_section"],
            "ground_truth": "",
            "ground_truth_contexts": [c["id"] for c in matches],
            "ground_truth_chunk_keys": [c["chunk_id"] for c in matches],
            "reference_context": reference_context(matches, parents),
            "validated": False,
            "drafted_by": "",
        }
        old = previous.get(g["question"])
        keep = old and old.get("ground_truth") and (old.get("validated") or not args.redraft)
        if keep:
            entry.update({k: old[k] for k in ("ground_truth", "validated", "drafted_by") if k in old})
            print(f"{entry['id']:<4} kept ({'validated' if old.get('validated') else 'draft'})")
        elif not matches:
            print(
                f"{entry['id']:<4} WARNING: no chunk matches '{g['expected_title']}' / "
                f"'{g['expected_section']}' -> check the gold set"
            )
        elif llm_down:
            print(f"{entry['id']:<4} skipped (LLM quota reached): rerun later to draft it")
        else:
            prompt = DRAFT_PROMPT.format(
                language="English" if lang == "en" else "French",
                context=entry["reference_context"],
                question=g["question"],
            )
            try:
                answer = llm.complete([{"role": "user", "content": prompt}]).strip()
            except Exception as e:  # quota, network...: keep what is done, go on
                print(f"{entry['id']:<4} LLM ERROR: {str(e)[:300]}")
                print("     -> stopping the drafts; everything done so far is saved. Rerun later.")
                llm_down = True
                entries.append(entry)
                continue
            entry["ground_truth"] = "" if answer.upper().startswith("NOT IN EXCERPT") else answer
            entry["drafted_by"] = f"{llm.provider}:{llm.model}"
            flag = "" if entry["ground_truth"] else "   <- NOT IN EXCERPT: write it by hand"
            print(f"{entry['id']:<4} {len(matches)} chunks | {entry['ground_truth'][:90]}{flag}")
        entries.append(entry)

    for j, (q, lang) in enumerate(OUT_OF_SCOPE, len(gold) + 1):
        old = previous.get(q, {})
        entries.append(
            {
                "id": f"Q{j}",
                "question": q,
                "lang": lang,
                "category": "out_of_scope",
                "expected_title": "",
                "expected_section": "",
                "ground_truth": REFUSAL_EN if lang == "en" else REFUSAL_FR,
                "ground_truth_contexts": [],
                "ground_truth_chunk_keys": [],
                "reference_context": "",
                "validated": old.get("validated", True),
                "drafted_by": "fixed refusal sentence",
            }
        )

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nSaved {OUT.relative_to(ROOT)}")
    check(entries)


if __name__ == "__main__":
    main()
