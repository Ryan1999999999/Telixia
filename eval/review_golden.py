"""Interactive review of data/benchmark_golden.json (no manual JSON editing).

    python eval/review_golden.py          # reviews the answers not yet validated
    python eval/review_golden.py --all    # reviews every answer again

For each question it shows the drafted answer, the contract text it must come from, and
an automatic check: every number of the answer (price, duration, speed, date) must
appear in the contract text. Then you choose:
    v = validate as is     e = edit the answer (type the corrected text)
    s = skip for now       q = save and quit
The file is saved after every decision.
"""

from __future__ import annotations

import argparse
import json
import re
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
GOLDEN = ROOT / "data" / "benchmark_golden.json"
NUMBER = re.compile(r"\d+(?:[.,]\d+)*")


def numbers(text: str) -> set[str]:
    """'42,99 EUR', '24 mois', '03/02/2026' -> {'42.99', '24', '03', '02', '2026'}"""
    return {n.replace(",", ".") for n in NUMBER.findall(text or "")}


def number_check(answer: str, context: str) -> tuple[list[str], list[str]]:
    found_in_context = numbers(context)
    nums = sorted(numbers(answer))
    return [n for n in nums if n in found_in_context], [n for n in nums if n not in found_in_context]


def highlight(context: str, nums: list[str]) -> str:
    """Marks the answer's numbers in the contract text with >> << so they are easy to spot."""
    out = context
    for n in sorted(nums, key=len, reverse=True):
        for variant in {n, n.replace(".", ",")}:
            out = re.sub(rf"(?<![\d.,]){re.escape(variant)}(?![\d]|[.,]\d)", f">>{variant}<<", out)
    return out


def save(entries: list[dict]) -> None:
    GOLDEN.write_text(json.dumps(entries, ensure_ascii=False, indent=2), encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true", help="review validated answers too")
    args = ap.parse_args()
    entries = json.loads(GOLDEN.read_text(encoding="utf-8"))
    todo = [e for e in entries if e.get("category") != "out_of_scope" and (args.all or not e.get("validated"))]
    print(f"{len(todo)} answer(s) to review\n")

    for k, e in enumerate(todo, 1):
        while True:
            ok, missing = number_check(e["ground_truth"], e["reference_context"])
            print("=" * 100)
            print(
                f"[{k}/{len(todo)}] {e['id']}  ({e['category']}, {e['lang']})  expected: "
                f"{e['expected_title']} / {e['expected_section']}"
            )
            print(f"QUESTION : {e['question']}")
            print("ANSWER   : " + textwrap.fill(e["ground_truth"], 100, subsequent_indent=" " * 11))
            print("-" * 100 + "\nCONTRACT TEXT (numbers of the answer marked >> <<):")
            print(textwrap.indent(highlight(e["reference_context"], ok)[:3000], "  "))
            print("-" * 100)
            if missing:
                print(f"CHECK    : WARNING, these numbers are NOT in the contract text: {', '.join(missing)}")
            elif ok:
                print(f"CHECK    : OK, all numbers found in the contract text ({', '.join(ok)})")
            else:
                print("CHECK    : no number in the answer, read it carefully")
            if "**" in e["ground_truth"] or "[" in e["ground_truth"]:
                print("CHECK    : remove the markdown (**) or citation brackets [..] from the answer")
            choice = input("v = validate | e = edit | s = skip | q = quit > ").strip().lower()
            if choice == "v":
                e["validated"] = True
                e["ground_truth"] = e["ground_truth"].replace("**", "").strip()
                save(entries)
                break
            if choice == "e":
                new = input("Corrected answer (one line, Enter to keep the old one):\n> ").strip()
                if new:
                    e["ground_truth"], e["validated"] = new, False
                    e["drafted_by"] = (e.get("drafted_by") or "") + " + edited by hand"
                    save(entries)
                continue  # show it again, then validate
            if choice == "s":
                break
            if choice == "q":
                save(entries)
                left = sum(1 for x in entries if not x.get("validated"))
                print(f"Saved. {left} answer(s) still to validate.")
                return
    save(entries)
    left = sum(1 for x in entries if not x.get("validated"))
    print(f"\nDone. {left} answer(s) still to validate.")


if __name__ == "__main__":
    main()
