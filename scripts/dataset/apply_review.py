"""Apply the review decisions to data/drafts.jsonl. Writes data/questions.jsonl (pilot plus 80 rows) and data/review_log.md.

Run from the repo root: python scripts/dataset/apply_review.py. data/review_decisions.json maps an anchor fact_id to
{"accept": [chunk prefix], "reject": {chunk prefix: reason}, "rename": [question, reason], "note": text}. Every untagged candidate
needs a decision (protocol steps 5 and 6), and every decision must match a candidate.
"""

import json
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path

# mkr is not installed: the project has no build system
sys.path.insert(0, str(Path.cwd()))
from mkr.data import Chunk, load_chunks, load_facts, load_questions, review_data  # noqa: E402


def _jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def review_card(card: dict, decision: dict, by_id: dict[str, Chunk]) -> tuple[dict, list[str], list[str]]:
    """Question row of one card with the accepted untagged chunks, its review log lines, and its errors."""
    qid = card["qid"]
    accept, reject = set(decision.get("accept", [])), decision.get("reject", {})
    used: set[str] = set()
    lines, errors = [], []
    for f in card["facts"]:
        where = f"{f['period']} {f['dims'].rpartition('=')[2]}".strip()
        for r in f["rows"]:
            if r["tagged"]:
                continue
            prefix = r["cid"][:8]
            if prefix in accept:
                r["take"] = True
                lines.append(f"- `{prefix}` ({by_id[r['cid']].doc}, fact {where}): accepted")
            elif prefix in reject:
                r["take"] = False
                lines.append(f"- `{prefix}` ({by_id[r['cid']].doc}, fact {where}): rejected, {reject[prefix]}")
            else:
                errors.append(f"{qid}: untagged candidate {prefix} has no decision")
            used.add(prefix)
    if stale := (accept | set(reject)) - used:
        errors.append(f"{qid}: decisions {sorted(stale)} match no candidate")
    row = card["row"] | {"facts": [{"fact_id": f["fact_id"], "chunk_ids": [r["cid"] for r in f["rows"] if r["tagged"] or r.get("take")]} for f in card["facts"]]}
    return row, lines, errors


def log_entry(qid: str, cell: str, draft: dict, decision: dict, row: dict, lines: Sequence[str]) -> list[str]:
    out = [f"## {qid} · {cell}\n", f"Draft from the metadata: {draft['question']}\n"]
    if "rename" in decision:
        out.append(f"Final wording: {decision['rename'][0]}\n\nReason: {decision['rename'][1]}.\n")
    out.append(f"Reference: {row['reference_text']}.\n")
    if "note" in decision:
        out.append(f"Note: {decision['note']}.\n")
    out.append("\n".join(lines) + "\n" if lines else "No untagged candidates.\n")
    return out


def main() -> int:
    drafts = _jsonl(Path("data/drafts.jsonl"))
    decisions = json.loads(Path("data/review_decisions.json").read_text(encoding="utf-8"))
    selection = _jsonl(Path("data/selection.jsonl"))
    anchor = {e["qid"]: e["anchor"] for e in selection if e["status"] == "take"}
    cell = {e["qid"]: e["cell"] for e in selection if e["status"] == "take"}
    if orphans := sorted(set(decisions) - set(anchor.values())):
        raise SystemExit(f"{len(orphans)} review decisions name an anchor that the selection does not take, for example {orphans[0]}. Delete them from data/review_decisions.json")
    by_id = load_chunks(Path("data/chunks.jsonl"))
    pilot = load_questions(Path("data/pilot/questions.jsonl"), by_id)

    final = [d | {"question": decisions.get(anchor[d["qid"]], {}).get("rename", [d["question"]])[0]} for d in drafts]
    cards = review_data(final, by_id, load_facts(Path("data/facts.jsonl")), pilot)["cards"]

    rows, log, errors = [], [], []
    for draft, card in zip(drafts, cards, strict=True):
        qid = card["qid"]
        decision = decisions.get(anchor[qid], {})
        row, lines, card_errors = review_card(card, decision, by_id)
        rows.append(row)
        errors += card_errors
        log += log_entry(qid, cell[qid], draft, decision, row, lines)
    if errors:
        raise SystemExit("\n".join(errors))

    out = [q.model_dump() for q in pilot] + rows
    Path("data/questions.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in out), encoding="utf-8")
    # Pools for the 80 only: re-embedding the pilot would move its C_ret ranks, because pools are not byte-stable.
    Path("data/questions_main.jsonl").write_text("".join(json.dumps(q, ensure_ascii=False) + "\n" for q in rows), encoding="utf-8")
    skips = [e for e in selection if e["status"] == "skip"]
    # select_facts.py treats the file as optional, so read it only when a skip needs its note
    review_skips = _jsonl(Path("data/review_skips.jsonl")) if skips else []
    head = [
        "# Review log of the 80 main questions\n",
        "`scripts/dataset/apply_review.py` writes this file. Thesis appendix 2 gives the rules of the selection and the review.\n",
        f"Selection skips: {', '.join(f'{k} {v}' for k, v in sorted(Counter(e['code'] for e in skips).items()))}. The full list stands in `data/selection.jsonl`.\n",
        "Review skips:\n",
        *[f"- `{e['anchor']}`: {e['code']}, {s['note']}" for e in skips for s in review_skips if e["anchor"] == s["key"]],
        "",
    ]
    Path("data/review_log.md").write_text("\n".join(head) + "\n" + "\n".join(log), encoding="utf-8")
    print(f"{len(out)} questions in data/questions.jsonl, {sum('rename' in decisions.get(anchor[r['qid']], {}) for r in rows)} renamed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
