"""Reliability checks of table 4.6 from the run journal: python scripts/checks/reliability.py (from the repo root, no network).

1. Class of one repeat against the class of the majority of three repeats (experiments 4 and 5): 897 of 900 for each generator.
   Each question has three answers with the retrieved context and three with the reference context, so 3 x 3 = 9 pairs per question.
2. Classes of the questions under the relative tolerance 0.5 %, 1 % and 2 % of the scoring rule, and without the limit of the last
   stated digit: the same class for every question and generator.
3. Correct answers with and without the evidence in the context over the whole journal, without the answers with no context and with a
   conflicting evidence: 2244 of 2327 and 11 of 859. The 95 % intervals come from a bootstrap over questions (2000 draws, seed 42),
   because the answers to one question are not independent.
Every printed number is checked against the thesis value with assert.
"""

import itertools
import math
import random
import sys
from collections import defaultdict
from collections.abc import Mapping, Sequence
from pathlib import Path

# mkr is not installed: the project has no build system
sys.path.insert(0, str(Path.cwd()))
import mkr.analyze as analyze  # noqa: E402
import mkr.data as data  # noqa: E402
from mkr.analyze import Score, classify_journal, latest_rows, outcome  # noqa: E402
from mkr.data import Quantity, Question, RefValue, has_evidence, load_chunks, load_questions, read_journal  # noqa: E402

SEED, DRAWS = 42, 2000


def correct(row: dict, q: Question) -> int | None:
    score = outcome(row, q)
    return None if score is None else int(score is Score.CORRECT)


def own_class(y_ret: int, e_ret: int, y_gold: int) -> str:
    """The localization rule: the retrieved and the reference context, and the evidence flag of the retrieved one."""
    if y_ret:
        return "OK" if e_ret else "OK_MASKED"
    if not y_gold:
        return "GEN" if e_ret else "JOINT"
    return "CTX" if e_ret else "RET"


def repeats(latest: Mapping[str, dict], by_qid: Mapping[str, Question]) -> dict[str, tuple[int, int]]:
    """Per generator: repeat pairs whose class equals the majority class, and all repeat pairs."""
    votes: dict[tuple[str, str], dict[str, list[int]]] = defaultdict(lambda: defaultdict(list))
    retrieved: dict[tuple[str, str], list[str]] = {}
    for r in latest.values():
        if r["exp"] in ("E4", "E5") and r["qid"] in by_qid:
            if (y := correct(r, by_qid[r["qid"]])) is not None:
                votes[r["qid"], r["generator"]][r["condition"]].append(y)
            if r["condition"] == "ret":
                retrieved[r["qid"], r["generator"]] = r["chunk_ids"]
    result = {}
    for g in "AB":
        same = total = 0
        for (qid, gen), v in votes.items():
            if gen != g:
                continue
            e = int(has_evidence(by_qid[qid], retrieved[qid, gen]))
            majority = own_class(int(sum(v["ret"]) * 2 > len(v["ret"])), e, int(sum(v["gold"]) * 2 > len(v["gold"])))
            for y_ret, y_gold in itertools.product(v["ret"], v["gold"]):
                total += 1
                same += own_class(y_ret, e, y_gold) == majority
        result[g] = (same, total)
    return result


def classes(rows: Sequence[dict], questions: Sequence[Question]) -> dict[tuple[str, str], str]:
    return {(c.qid, c.generator): c.cls for c in classify_journal(rows, questions)}


def tolerances(rows: Sequence[dict], questions: Sequence[Question]) -> dict[str, int]:
    """Number of questions whose class changes under each variant of the scoring rule."""
    base, eps, matches = classes(rows, questions), data.EPS, analyze.matches

    def relative_only(q: Quantity, ref: RefValue) -> bool:
        # The rule without the limit of the last stated digit: the relative tolerance alone
        if ref.unit == "%" or q.unit == "%" or not math.isfinite(q.mantissa):
            return matches(q, ref)
        scales = [q.scale] if q.scale is not None else [1.0, ref.scale]
        return any(abs(q.mantissa * s - ref.base) <= eps * ref.base for s in scales)

    changed = {}
    for label, variant_eps, variant_matches in (("0.5 %", 0.005, matches), ("1 %", eps, matches), ("2 %", 0.02, matches), ("1 %, no last-digit limit", eps, relative_only)):
        # data.matches reads EPS and analyze calls matches through module globals, so the patch reaches the scorer
        data.EPS, analyze.matches = variant_eps, variant_matches
        try:
            changed[label] = sum(1 for key, cls in classes(rows, questions).items() if cls != base[key])
        finally:
            data.EPS, analyze.matches = eps, matches
    return changed


def gate(latest: Mapping[str, dict], by_qid: Mapping[str, Question]) -> dict[int, tuple[int, int, float, float]]:
    """(correct, n, low, high) by evidence flag. The bootstrap draws questions, then takes every answer of the drawn questions."""
    by_question: dict[str, list[tuple[int, int]]] = {}
    for r in latest.values():
        q = by_qid.get(r["qid"])
        if q is None or r["condition"] in ("none", "conflicting") or r["reused_from"] is not None:
            continue
        if (y := correct(r, q)) is not None:
            by_question.setdefault(r["qid"], []).append((int(has_evidence(q, r["chunk_ids"])), y))
    qids = sorted(by_question)
    rng = random.Random(f"{SEED}:gate:intact contexts")
    result = {}
    for e in (1, 0):
        pairs = [pair for qid in qids for pair in by_question[qid] if pair[0] == e]
        shares = []
        for _ in range(DRAWS):
            sample = [pair for qid in rng.choices(qids, k=len(qids)) for pair in by_question[qid] if pair[0] == e]
            if sample:
                shares.append(sum(y for _, y in sample) / len(sample))
        shares.sort()
        result[e] = (sum(y for _, y in pairs), len(pairs), shares[int(0.025 * len(shares))], shares[int(0.975 * len(shares)) - 1])
    return result


def main() -> int:
    by_id = load_chunks(Path("data/chunks.jsonl"))
    questions = load_questions(Path("data/questions.jsonl"), by_id)
    by_qid = {q.qid: q for q in questions}
    rows, _ = read_journal(Path("runs.jsonl"))
    latest = latest_rows(rows)

    same = repeats(latest, by_qid)
    for g, (k, n) in same.items():
        print(f"1. generator {g}: class of one repeat pair equals the class of the majority in {k} of {n} pairs")
    assert same == {"A": (897, 900), "B": (897, 900)}, same

    changed = tolerances(rows, questions)
    n_classes = len(classes(rows, questions))
    for label, n in changed.items():
        print(f"2. tolerance {label}: {n} of {n_classes} question classes change")
    assert not any(changed.values()), changed

    flag = gate(latest, by_qid)
    (k1, n1, lo1, hi1), (k0, n0, lo0, hi0) = flag[1], flag[0]
    print(f"3. evidence in the context: correct {k1} of {n1} = {100 * k1 / n1:.1f} % [{100 * lo1:.1f}; {100 * hi1:.1f}], "
          f"wrong {n1 - k1} of {n1} = {100 * (n1 - k1) / n1:.1f} % [{100 * (1 - hi1):.1f}; {100 * (1 - lo1):.1f}]")
    print(f"   no evidence in the context: correct {k0} of {n0} = {100 * k0 / n0:.1f} % [{100 * lo0:.1f}; {100 * hi0:.1f}]")
    assert (k1, n1, k0, n0) == (2244, 2327, 11, 859), flag
    assert [round(100 * x, 1) for x in (lo1, hi1, lo0, hi0)] == [94.3, 98.2, 0.1, 3.1], flag
    print("All values match table 4.6.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
