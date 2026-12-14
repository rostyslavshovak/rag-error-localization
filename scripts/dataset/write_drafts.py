"""Merge data/selection.jsonl with the question wording into data/drafts.jsonl for scripts/dataset/apply_review.py.

Run from the repo root: python scripts/dataset/write_drafts.py. data/question_wording_by_anchor.jsonl holds one {"anchor", "question"}
per line, keyed by anchor fact so that a rerun of select_facts.py keeps the wording of unchanged questions.
"""

import csv
import json
import sys
from pathlib import Path


def shown(value: float) -> str:
    text = f"{abs(value):,.0f}" if value.is_integer() else f"{abs(value):,}"
    return f"(-{text})" if value < 0 else text


def draft(entry: dict, wording: dict[str, str], rows: dict[str, dict[str, str]]) -> dict:
    """Draft row of one taken selection entry."""
    d = {"qid": entry["qid"], "question": wording[entry["anchor"]], "fact_ids": entry["fact_ids"]}
    if "options" in entry:
        d |= {"answer_type": "choice", "options": entry["options"], "answer_choice": entry["answer_choice"], "reference_fact_ids": entry["reference_fact_ids"]}
    if "reference" in entry:
        first, second = (float(rows[f]["value"]) for f in entry["fact_ids"])
        word = {6: "million", 9: "billion"}[int(rows[entry["fact_ids"][0]]["scale"])]
        a, b = (second, first) if entry["direction"] == "increase" else (first, second)
        d |= {"reference": entry["reference"], "reference_text": f"{shown(a)} - {shown(b)} = ${shown(entry['reference'][0]['value'])} {word}"}
    return d


def main() -> int:
    with Path("data/facts.csv").open(encoding="utf-8") as f:
        rows = {r["fact_id"]: r for r in csv.DictReader(f)}
    wording = {w["anchor"]: w["question"] for w in map(json.loads, Path("data/question_wording_by_anchor.jsonl").read_text(encoding="utf-8").splitlines())}
    takes = [e for e in map(json.loads, Path("data/selection.jsonl").read_text(encoding="utf-8").splitlines()) if e["status"] == "take"]
    missing = [e["qid"] for e in takes if e["anchor"] not in wording]
    if missing:
        raise SystemExit(f"no wording for {missing}. Write it in data/question_wording_by_anchor.jsonl from the facts.csv metadata (rule 2)")
    drafts = [draft(e, wording, rows) for e in takes]
    Path("data/drafts.jsonl").write_text("".join(json.dumps(d, ensure_ascii=False) + "\n" for d in drafts), encoding="utf-8")
    print(len(drafts), "drafts in data/drafts.jsonl")
    return 0


if __name__ == "__main__":
    sys.exit(main())
