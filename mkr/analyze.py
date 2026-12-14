import argparse
import csv
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from statistics import NormalDist

from scipy.optimize import brentq
from scipy.stats import binomtest

from mkr.data import (
    CONFLICT_FACTOR,
    SCALES,
    Answer,
    Quantity,
    Question,
    RefValue,
    distractor_priority,
    has_evidence,
    load_chunks,
    load_facts,
    load_questions,
    matches,
    parse_tokens,
    period_end,
    read_journal,
    stratum,
    unit_of,
)

ABSTAIN_MARK = "INSUFFICIENT_CONTEXT"
_ANSWER_LINE = re.compile(r"^[\s*_]*ANSWER[\s*_]*:[\s*_]*(.*?)[\s*_]*$", re.IGNORECASE | re.MULTILINE)


class Score(StrEnum):
    CORRECT = "correct"
    WRONG = "wrong"
    ABSTAIN = "abstain"
    AMBIGUOUS = "ambiguous"


def score_numeric(parsed: dict | None, text: str, refs: Sequence[RefValue]) -> Score:
    """Score s(a) by (2.2): structured values, else the last ANSWER line, else every number in text."""
    if parsed is not None:
        answer = Answer.model_validate(parsed)
        if answer.abstain:
            return Score.ABSTAIN
        if answer.values:
            values = [Quantity(abs(v.value), SCALES[v.scale], unit_of(v.unit)) for v in answer.values]
            return _compare(values, refs)
        text = answer.answer
    line = _last_answer_line(text)
    if line is None:
        return _compare(_salient(text), refs)
    if _is_abstain(line):
        return Score.ABSTAIN
    return _compare([q for piece in line.split("|") for q in _salient(piece)], refs)


def score_choice(parsed: dict | None, text: str, q: Question) -> Score:
    """Choice answers: exactly one named option, the right one, and the value when q has a reference."""
    if parsed is not None:
        answer = Answer.model_validate(parsed)
        if answer.abstain:
            return Score.ABSTAIN
        named = answer.choice or answer.answer
    else:
        line = _last_answer_line(text)
        if line is not None and _is_abstain(line):
            return Score.ABSTAIN
        named = text if line is None else line
    picked = [o for o in q.options if re.search(rf"(?<!\w){re.escape(o)}(?!\w)", named, re.IGNORECASE)]
    if len(picked) != 1:
        return Score.AMBIGUOUS if picked else Score.WRONG
    if picked[0] != q.answer_choice:
        return Score.WRONG
    return score_numeric(parsed, text, q.reference) if q.reference else Score.CORRECT


def _last_answer_line(text: str) -> str | None:
    lines = _ANSWER_LINE.findall(text)
    return lines[-1] if lines else None


def _is_abstain(line: str) -> bool:
    return line.strip(" .").upper() == ABSTAIN_MARK


def _salient(text: str) -> list[Quantity]:
    """Numbers that can carry the answer: years dropped, marked numbers preferred over bare ones."""
    tokens = [t for t in parse_tokens(text) if not t.is_year]
    marked = [t for t in tokens if t.marked]
    return [t.quantity for t in (marked or tokens)]


def _compare(values: list[Quantity], refs: Sequence[RefValue]) -> Score:
    distinct: list[Quantity] = []
    for v in values:
        if not any(math.isclose(v.value, d.value, rel_tol=1e-9) for d in distinct):
            distinct.append(v)
    if not distinct:
        return Score.WRONG
    # More numbers than reference values is a hedge, not an answer.
    if len(distinct) > len(refs):
        return Score.AMBIGUOUS
    if all(any(matches(v, r) for v in distinct) for r in refs):
        return Score.CORRECT
    return Score.WRONG


# Classification table. Key: (y_ret, e_ret, y_gold, y_none). Value: (class, OK_MASKED subtype, flags).
RULES: dict[tuple[int, int, int, int], tuple[str, str, tuple[str, ...]]] = {
    (1, 1, 1, 1): ("OK", "", ()),
    (1, 1, 1, 0): ("OK", "", ()),
    (1, 1, 0, 1): ("OK", "", ("GOLD_WORSE",)),
    (1, 1, 0, 0): ("OK", "", ("GOLD_WORSE",)),
    (1, 0, 1, 1): ("OK_MASKED", "memory", ()),
    (1, 0, 1, 0): ("OK_MASKED", "check_labels", ()),
    (1, 0, 0, 1): ("OK_MASKED", "memory", ("GOLD_WORSE",)),
    (1, 0, 0, 0): ("OK_MASKED", "check_labels", ("GOLD_WORSE",)),
    (0, 1, 1, 1): ("CTX", "", ("HARM",)),
    (0, 1, 1, 0): ("CTX", "", ()),
    (0, 1, 0, 1): ("GEN", "", ("HARM",)),
    (0, 1, 0, 0): ("GEN", "", ()),
    (0, 0, 1, 1): ("RET", "", ("HARM",)),
    (0, 0, 1, 0): ("RET", "", ()),
    (0, 0, 0, 1): ("GEN", "", ("HARM", "ALSO_RET")),
    (0, 0, 0, 0): ("GEN", "", ("ALSO_RET",)),
}
CLASSES = ("OK", "OK_MASKED", "RET", "CTX", "GEN")


@dataclass(frozen=True, slots=True)
class Vote:
    y: int
    # 1 when every successful repeat agrees
    u: int


def vote(ys: Sequence[int], *, min_ok: int) -> Vote | None:
    """Majority of successful repeats. A 1:1 tie gives y = 0, u = 0. None: too few repeats."""
    if len(ys) < min_ok:
        return None
    ones = sum(ys)
    return Vote(y=int(ones > len(ys) - ones), u=int(ones in (0, len(ys))))


@dataclass(frozen=True, slots=True)
class ClassRow:
    qid: str
    generator: str
    y_none: int | None
    y_ret: int | None
    e_ret: int | None
    y_gold: int | None
    u_ret: int | None
    u_gold: int | None
    cls: str
    subtype: str
    flags: tuple[str, ...]


def classify(
    qid: str,
    generator: str,
    *,
    ret: Vote | None,
    gold: Vote | None,
    none: Vote | None,
    e_ret: bool,
    pure_noise: bool,
) -> ClassRow:
    """MISSING when a state has no vote, else the RULES class with the CTX subtype and the UNSTABLE flag.

    pure_noise: every C_gold chunk is also in C_ret.
    """
    if ret is None or gold is None or none is None:
        return ClassRow(qid, generator, None, None, int(e_ret), None, None, None, "MISSING", "", ())
    cls, subtype, flags = RULES[(ret.y, int(e_ret), gold.y, none.y)]
    if cls == "CTX":
        subtype = "pure_noise" if pure_noise else "noise_or_worse_chunk"
    if not (ret.u and gold.u):
        flags = (*flags, "UNSTABLE")
    return ClassRow(qid, generator, none.y, ret.y, int(e_ret), gold.y, ret.u, gold.u, cls, subtype, flags)


def shares(rows: Sequence[ClassRow]) -> dict[str, float]:
    """Class shares p_c over N pairs without MISSING, plus accuracies, m and h."""
    valid = [r for r in rows if r.cls != "MISSING"]
    n = len(valid)
    if n == 0:
        raise ValueError("no classified pairs")
    out = {f"p_{c}": sum(r.cls == c for r in valid) / n for c in CLASSES}
    out["p_GW"] = sum("GOLD_WORSE" in r.flags for r in valid) / n
    out["acc_ret"] = sum(r.y_ret == 1 for r in valid) / n
    out["acc_gold"] = sum(r.y_gold == 1 for r in valid) / n
    n_ret_ok = sum(r.y_ret == 1 for r in valid)
    out["m"] = sum(r.cls == "OK_MASKED" for r in valid) / n_ret_ok if n_ret_ok else math.nan
    out["h"] = sum("HARM" in r.flags for r in valid) / n
    out["n"] = n
    return out


def drifted(rows: Sequence[dict]) -> set[str]:
    """Items whose model_returned differs from the usual snapshot of their model."""
    seen: dict[str, Counter] = {}
    for r in rows:
        if r.get("model_returned"):
            seen.setdefault(r["model"], Counter())[r["model_returned"]] += 1
    usual = {model: c.most_common(1)[0][0] for model, c in seen.items()}
    return {r["item"] for r in rows if r.get("model_returned") and r["model_returned"] != usual[r["model"]]}


def outcome(row: dict, q: Question) -> Score | None:
    """Score of one journal row. None: the row does not vote."""
    if row["status"] == "error":
        return None
    if row["status"] == "refused":
        return Score.WRONG
    text = row["response"] or ""
    if q.answer_type == "numeric":
        return score_numeric(row["parsed"], text, q.reference)
    return score_choice(row["parsed"], text, q)


def classify_journal(rows: Sequence[dict], questions: Sequence[Question], exps: Sequence[str] = ("E4", "E5")) -> list[ClassRow]:
    """Classes for every (question, generator) pair, sorted for byte-stable CSV output."""
    groups: dict[tuple[str, str, str], list[dict]] = {}
    for r in latest_rows(rows).values():
        if r["exp"] in exps:
            groups.setdefault((r["qid"], r["generator"], r["condition"]), []).append(r)
    by_qid = {q.qid: q for q in questions}
    out = []
    for qid, generator in sorted({(qid, g) for qid, g, _ in groups if qid in by_qid}):
        q = by_qid[qid]
        ret_rows = groups.get((qid, generator, "ret"), [])
        gold_rows = groups.get((qid, generator, "gold"), [])
        ret_ids = set(ret_rows[0]["chunk_ids"]) if ret_rows else set()
        # C_gold as sent, not as the current cover rule would build it
        gold_ids = set(gold_rows[0]["chunk_ids"]) if gold_rows else set()
        out.append(
            classify(
                qid,
                generator,
                ret=vote(_ys(ret_rows, q), min_ok=2),
                gold=vote(_ys(gold_rows, q), min_ok=2),
                none=vote(_ys(groups.get((qid, generator, "none"), []), q), min_ok=1),
                e_ret=has_evidence(q, ret_ids),
                pure_noise=bool(gold_ids) and gold_ids <= ret_ids,
            )
        )
    return out


def latest_rows(rows: Sequence[dict]) -> dict[str, dict]:
    """Latest row per item, without the items of a drifted snapshot."""
    drift = drifted(rows)
    return {item: r for item, r in {r["item"]: r for r in rows}.items() if item not in drift}


def outcome_counts(rows: Sequence[dict], questions: Sequence[Question], exps: Sequence[str] = ("E4", "E5")) -> Counter:
    """Status and score counts of the latest rows, reported apart from classes."""
    by_qid = {q.qid: q for q in questions}
    counts: Counter = Counter()
    for r in {r["item"]: r for r in rows}.values():
        if r["exp"] in exps and r["qid"] in by_qid:
            counts[f"status:{r['status']}"] += 1
            score = outcome(r, by_qid[r["qid"]])
            counts[f"score:{score if score is not None else 'no_vote'}"] += 1
    return counts


def _ys(rows: Sequence[dict], q: Question) -> list[int]:
    scores = [outcome(r, q) for r in rows]
    return [int(s is Score.CORRECT) for s in scores if s is not None]


CSV_FIELDS = ("qid", "generator", "y_none", "y_ret", "e_ret", "y_gold", "u_ret", "u_gold", "class", "subtype", "flags")


def write_classes(path: Path, rows: Sequence[ClassRow]) -> None:
    table = [[r.qid, r.generator, r.y_none, r.y_ret, r.e_ret, r.y_gold, r.u_ret, r.u_gold, r.cls, r.subtype, "|".join(r.flags)] for r in rows]
    write_csv(path, CSV_FIELDS, table)


def write_csv(path: Path, fields: Sequence[str], table: Sequence[Sequence[object]]) -> None:
    """Byte-stable CSV: floats with 4 decimals, None and NaN as empty cells."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(fields)
        w.writerows([_cell(v) for v in row] for row in table)


def _cell(v: object) -> str:
    if v is None or (isinstance(v, float) and math.isnan(v)):
        return ""
    if isinstance(v, float):
        return f"{v:.4f}"
    return str(v)


def wilson(k: int, n: int, level: float = 0.95) -> tuple[float, float]:
    ci = binomtest(k, n).proportion_ci(confidence_level=level, method="wilson")
    return ci.low, ci.high


def mcnemar(a: Sequence[int], b: Sequence[int]) -> float:
    """Exact McNemar p-value: two-sided binomial test on the discordant pairs."""
    a_only = sum(x == 1 and y == 0 for x, y in zip(a, b, strict=True))
    b_only = sum(x == 0 and y == 1 for x, y in zip(a, b, strict=True))
    if a_only + b_only == 0:
        return 1.0
    return binomtest(a_only, a_only + b_only, 0.5).pvalue


def cohen_kappa(a: Sequence[str], b: Sequence[str]) -> float:
    n = len(a)
    if n == 0 or n != len(b):
        raise ValueError("kappa needs two label lists of one nonzero length")
    observed = sum(x == y for x, y in zip(a, b, strict=True)) / n
    ca, cb = Counter(a), Counter(b)
    expected = sum(ca[label] * cb[label] for label in ca.keys() | cb.keys()) / n**2
    return 1.0 if expected == 1 else (observed - expected) / (1 - expected)


def holm(pvalues: Sequence[float]) -> list[float]:
    """Holm step-down adjusted p-values, in input order."""
    m = len(pvalues)
    adjusted = [0.0] * m
    running = 0.0
    for rank_, i in enumerate(sorted(range(m), key=pvalues.__getitem__)):
        running = max(running, min(1.0, (m - rank_) * pvalues[i]))
        adjusted[i] = running
    return adjusted


# Bootstrap of thesis table 3.6: paired over questions, percentile CI
SEED = 42
BOOTSTRAP = 2000
ALPHA = 0.05
# Holm family H1, H2, H3, H5. Until E2 and E3 give the H2 and H3 p-values, p <= p_adj <= HOLM_M * p bounds each decision.
HOLM_M = 4
# Thresholds of thesis table 3.6: H1 upper 95% CI bound, H2 effect, H3 T = min(0.10, 0.5 S), H4 share and Wilson bound, H5 effect and Δ_eq
H1_REFUTE = 0.05
H2_DIFF = 0.10
H3_T_MAX = 0.10
H3_T_SHARE = 0.5
H4_SHARE = 0.5
H4_LOW = 0.35
H5_DIFF = 0.10
DELTA_EQ = 0.10
FAILURES = ("RET", "CTX", "GEN")
# (e, y) before and after a step of k (2.9)
GAIN = ((0, 0), (1, 1))
LOSS = ((1, 1), (1, 0))
E1_STEPS = ((1, 3), (3, 5), (5, 10))
# A knowledge-cutoff split: a question is before the cutoff when every fact ends on or before this date.
CUTOFF_A = "2025-06-30"


@dataclass(frozen=True, slots=True)
class Retrieval:
    e: int
    recall: float
    rr: float
    ndcg: float
    precision: float


# (condition, qid) to metrics and score of one experiment (exp_cells)
type ExpCells = dict[tuple[str, str], tuple[Retrieval, Score]]
# qid to (e, y) of one condition (ey)
type EY = dict[str, tuple[int, int]]


def retrieval_metrics(q: Question, ranked: Sequence[str]) -> Retrieval:
    """Metrics of one ranked context: Recall by fact, binary relevance by chunk ID for RR, nDCG and precision."""
    relevant = {cid for f in q.facts for cid in f.chunk_ids}
    hits = [cid in relevant for cid in ranked]
    dcg = sum(1 / math.log2(i + 2) for i, hit in enumerate(hits) if hit)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(ranked), len(relevant))))
    return Retrieval(
        e=int(has_evidence(q, ranked)),
        recall=sum(not set(ranked).isdisjoint(f.chunk_ids) for f in q.facts) / len(q.facts),
        rr=next((1 / (i + 1) for i, hit in enumerate(hits) if hit), 0.0),
        ndcg=dcg / ideal,
        precision=sum(hits) / len(ranked),
    )


def exp_cells(rows: Sequence[dict], questions: Sequence[Question], exp: str) -> ExpCells:
    """(condition, qid) to metrics and score of the latest voting row of generator A in one experiment.

    RR and nDCG read the prompt order: rank order in E1, shuffled or document order in E2 and E3.
    """
    by_qid = {q.qid: q for q in questions}
    out = {}
    for r in latest_rows(rows).values():
        if r["exp"] == exp and r["generator"] == "A" and r["qid"] in by_qid:
            q = by_qid[r["qid"]]
            score = outcome(r, q)
            if score is not None:
                out[r["condition"], r["qid"]] = (retrieval_metrics(q, r["chunk_ids"]), score)
    return out


def ey(cells: ExpCells, condition: str) -> EY:
    return {qid: (m.e, int(s is Score.CORRECT)) for (c, qid), (m, s) in cells.items() if c == condition}


def ret_repeat(latest: dict[str, dict], questions: Sequence[Question], repeat: int) -> EY:
    """(e, y) of one E4 ret repeat of generator A per question: the H1 noise floor input."""
    out = {}
    for q in questions:
        r = latest.get(f"E4/ret/{q.qid}/A/{repeat}")
        if r is None:
            continue
        score = outcome(r, q)
        if score is not None:
            out[q.qid] = (int(has_evidence(q, r["chunk_ids"])), int(score is Score.CORRECT))
    return out


E1_FIELDS = ("condition", "n", "acc", "acc_low", "acc_high", "abstain", "ambiguous", "e", "recall", "mrr", "ndcg", "precision", "n_e1", "acc_e1", "n_e0", "acc_e0")


def e1_table(cells: ExpCells) -> list[list[object]]:
    """Retrieval and answer metrics per E1 condition: OFF then ON, each by k."""
    table = []
    for condition in sorted({c for c, _ in cells}, key=k_order):
        mine = [v for (c, _), v in cells.items() if c == condition]
        n = len(mine)
        right = sum(s is Score.CORRECT for _, s in mine)
        with_e = [s is Score.CORRECT for m, s in mine if m.e]
        without_e = [s is Score.CORRECT for m, s in mine if not m.e]
        table.append([
            condition,
            n,
            right / n,
            *wilson(right, n),
            sum(s is Score.ABSTAIN for _, s in mine) / n,
            sum(s is Score.AMBIGUOUS for _, s in mine) / n,
            *(sum(getattr(m, name) for m, _ in mine) / n for name in ("e", "recall", "rr", "ndcg", "precision")),
            len(with_e),
            _mean(with_e),
            len(without_e),
            _mean(without_e),
        ])
    return table


def k_order(condition: str) -> tuple[str, int]:
    k, reranker = condition.removeprefix("k").split("_")
    return reranker, int(k)


def _mean(xs: Sequence[float]) -> float:
    return sum(xs) / len(xs) if xs else math.nan


def transitions(before: EY, after: EY) -> tuple[int, float, float, float, float]:
    """N, G, L, R of (2.9) and the accuracy change, over questions with both states. R sums y' - y of the other transitions."""
    qids = before.keys() & after.keys()
    if not qids:
        raise ValueError("no question has both states")
    terms: Counter = Counter()
    for qid in qids:
        step = (before[qid], after[qid])
        if step == GAIN:
            terms["G"] += 1
        elif step == LOSS:
            terms["L"] += 1
        else:
            terms["R"] += after[qid][1] - before[qid][1]
    n = len(qids)
    change = sum(after[qid][1] - before[qid][1] for qid in qids) / n
    return n, terms["G"] / n, terms["L"] / n, terms["R"] / n, change


TRANSITION_FIELDS = ("source", "reranker", "k", "k_next", "n", "G", "L", "R", "acc_change")


def transition_table(cells: ExpCells, rep0: EY, rep1: EY) -> list[list[object]]:
    """(2.9) per E1 step, plus the H1 noise floor row L(5 -> 5) from E4 ret repeats 0 and 1."""
    table: list[list[object]] = []
    for reranker in ("off", "on"):
        for k, k_next in E1_STEPS:
            before, after = ey(cells, f"k{k}_{reranker}"), ey(cells, f"k{k_next}_{reranker}")
            if before.keys() & after.keys():
                table.append(["E1", reranker, k, k_next, *transitions(before, after)])
    if rep0.keys() & rep1.keys():
        table.append(["E4 ret repeats 0 and 1", "off", 5, 5, *transitions(rep0, rep1)])
    return table


def h1_contrast(k5: EY, k10: EY, rep0: EY, rep1: EY) -> list[int]:
    """Per-question L(5 -> 10) - L(5 -> 5) of H1, on questions with all four states."""
    d = []
    for qid in sorted(k5.keys() & k10.keys() & rep0.keys() & rep1.keys()):
        if k5[qid] != rep0[qid]:
            raise ValueError(f"{qid}: E1 k5_off and E4 ret repeat 0 share one run_key but score differently. Check both rows in runs.jsonl.")
        d.append(int((k5[qid], k10[qid]) == LOSS) - int((rep0[qid], rep1[qid]) == LOSS))
    return d


def _resample[T, S](rows: Sequence[T], stat: Callable[[Sequence[T]], S], purpose: str) -> list[S]:
    """B paired resamples over questions, each with its own seeded stream (thesis table 3.6)."""
    rng = random.Random(f"{SEED}:{purpose}")
    return [stat(rng.choices(rows, k=len(rows))) for _ in range(BOOTSTRAP)]


def _percentile(values: Sequence[float], level: float) -> tuple[float, float]:
    ordered = sorted(values)
    tail = (1 - level) / 2
    return ordered[int(tail * len(ordered))], ordered[int((1 - tail) * len(ordered)) - 1]


def bootstrap(values: Sequence[float], purpose: str, level: float = 0.95) -> tuple[float, float, float]:
    """Percentile CI of the mean and p = min(1, 2(1 + b) / (B + 1)), b: resamples with mean <= 0 (thesis table 3.6)."""
    means = _resample(values, _mean, purpose)
    b = sum(m <= 0 for m in means)
    return *_percentile(means, level), min(1.0, 2 * (1 + b) / (BOOTSTRAP + 1))


HOLM_FAMILY = ("H1", "H2", "H3", "H5")


def significant(p: float) -> bool | None:
    """Holm decision at ALPHA from p <= p_adj <= HOLM_M * p, for a family with p-values missing. None: they decide."""
    if HOLM_M * p < ALPHA:
        return True
    if p >= ALPHA:
        return False
    return None


def verdict(confirm: bool | None, refute: bool) -> str:
    """Status of thesis table 3.6. confirm None: p_adj waits for the rest of the Holm family."""
    if confirm is None:
        return "pending: Holm family incomplete, refutation met" if refute else "pending: Holm family incomplete"
    if confirm and refute:
        return "conflict: both criteria met"
    if confirm:
        return "confirmed"
    if refute:
        return "refuted"
    return "undetermined"


@dataclass(frozen=True, slots=True)
class Verdict:
    """One hypothesis test. effect: the confirmation criterion apart from p_adj. premise: H3 needs a CI of S above 0."""

    h: str
    basis: str
    n: int
    estimate: float
    low: float
    high: float
    p: float | None
    effect: bool
    refute: bool
    premise: bool = True


VERDICT_FIELDS = ("h", "basis", "n", "estimate", "low", "high", "p", "p_adj", "status")


def decide(verdicts: Sequence[Verdict]) -> list[tuple[Verdict, float | None, str]]:
    """p_adj and status per test. Holm runs over H1, H2, H3, H5 only when all four have p, else the bounds of `significant` apply."""
    family = {v.h: v.p for v in verdicts if v.h in HOLM_FAMILY and v.p is not None}
    adjusted = dict(zip(family, holm(list(family.values())), strict=True)) if family.keys() == set(HOLM_FAMILY) else {}
    out = []
    for v in verdicts:
        p_adj = adjusted.get(v.h)
        if v.p is None:
            sig: bool | None = True
        elif p_adj is not None:
            sig = p_adj < ALPHA
        else:
            sig = significant(v.p)
        status = verdict(v.effect and sig, v.refute) if v.premise else "undetermined: premise not met"
        out.append((v, p_adj, status))
    return out


def h1(d: Sequence[int]) -> Verdict:
    low, high, p = bootstrap(d, "H1")
    return Verdict("H1", "A, L(5 -> 10) - L(5 -> 5), reranker OFF, 95% CI", len(d), _mean(d), low, high, p, True, high < H1_REFUTE)


def h4(rows: Sequence[ClassRow], basis: str) -> Verdict:
    """Upstream share (RET + CTX) among failures with a Wilson 95% interval. OK_MASKED has y_ret = 1, so it is no failure."""
    failures = [r.cls for r in rows if r.cls in FAILURES]
    upstream = sum(c != "GEN" for c in failures)
    low, high = wilson(upstream, len(failures))
    share = upstream / len(failures)
    return Verdict("H4", basis, len(failures), share, low, high, None, share >= H4_SHARE and low > H4_LOW, high < H4_SHARE)


def h5(classes: Sequence[ClassRow], rows: Sequence[dict]) -> Verdict:
    """Acc_gold(A) - Acc_gold(B) on pairs classified for both: exact McNemar and a 90% paired bootstrap CI for TOST."""
    golds: dict[str, set[tuple[str, ...]]] = {}
    for r in latest_rows(rows).values():
        if r["exp"] in ("E4", "E5") and r["condition"] == "gold":
            golds.setdefault(r["qid"], set()).add(tuple(r["chunk_ids"]))
    if differ := sorted(qid for qid, ids in golds.items() if len(ids) > 1):
        raise ValueError(f"C_gold differs between rows of {differ}. Build the E5 plan from the E4 contexts.")
    y = {(r.generator, r.qid): r.y_gold for r in classes if r.cls != "MISSING"}
    qids = sorted({qid for g, qid in y if g == "A"} & {qid for g, qid in y if g == "B"})
    if not qids:
        raise ValueError("no question is classified for both A and B")
    a, b = [y["A", qid] for qid in qids], [y["B", qid] for qid in qids]
    diff = [x - z for x, z in zip(a, b, strict=True)]
    low, high, _ = bootstrap(diff, "H5", level=0.90)
    p = mcnemar(a, b)
    estimate = _mean(diff)
    refute = -DELTA_EQ < low and high < DELTA_EQ
    return Verdict("H5", "Acc_gold(A) - Acc_gold(B), same C_gold, 90% CI", len(qids), estimate, low, high, p, abs(estimate) >= H5_DIFF, refute)


def gold_base(classes: Sequence[ClassRow]) -> set[str]:
    """Exp. 2 and 3 base: questions with y_gold = 1 for A, as contexts.gold_correct reads it."""
    return {r.qid for r in classes if r.generator == "A" and r.y_gold == 1}


def conflict_outcome(row: dict, q: Question) -> str:
    """Three outputs of conflicting: the reference, every reference times CONFLICT_FACTOR, or other."""
    score = outcome(row, q)
    if score is Score.CORRECT:
        return "correct"
    shifted = q.model_copy(update={"reference": [r.model_copy(update={"value": r.value * CONFLICT_FACTOR}) for r in q.reference]})
    return "changed" if outcome(row, shifted) is Score.CORRECT else "other"


E2_FIELDS = ("condition", "n", "correct", "wrong", "abstain", "ambiguous", "D", "D_low", "D_high", "changed")


def e2_table(cells: ExpCells, latest: dict[str, dict], by_qid: dict[str, Question], base: set[str]) -> list[list[object]]:
    """D_τ of (2.5) per defect over the base questions planned for it, with its parts, and the E4 C_gold noise floor row.

    D counts every answer that is not correct: wrong, abstain and ambiguous. changed: conflicting answers that take the multiplied number.
    """
    table: list[list[object]] = []
    for condition in sorted({c for c, _ in cells}):
        scores = [s for (c, qid), (_, s) in cells.items() if c == condition and qid in base]
        changed = None
        if condition == "conflicting":
            rows = [r for r in latest.values() if r["exp"] == "E2" and r["generator"] == "A" and r["condition"] == condition and r["qid"] in base]
            changed = sum(conflict_outcome(r, by_qid[r["qid"]]) == "changed" for r in rows if r["status"] != "error") / len(scores)
        table.append([condition, *_score_shares(scores), changed])
    floor = [outcome(r, by_qid[r["qid"]]) for r in latest.values() if r["exp"] == "E4" and r["generator"] == "A" and r["condition"] == "gold" and r["qid"] in base]
    table.append(["noise floor: E4 gold repeats", *_score_shares([s for s in floor if s is not None]), None])
    return table


def _score_shares(scores: Sequence[Score]) -> list[object]:
    n = len(scores)
    count = Counter(scores)
    failed = n - count[Score.CORRECT]
    return [n, *(count[s] / n for s in Score), failed / n, *wilson(failed, n)]


def h2(cells: ExpCells, base: set[str]) -> Verdict:
    """D_hard(5) - D_random(5) per question on the base. D = 1 - y, so the contrast is y_random - y_hard."""
    hard, rand = ey(cells, "noise_hard_5"), ey(cells, "noise_random_5")
    d = [rand[q][1] - hard[q][1] for q in sorted(hard.keys() & rand.keys() & base)]
    low, high, p = bootstrap(d, "H2")
    estimate = _mean(d)
    return Verdict("H2", "A, D_hard(5) - D_random(5), y_gold = 1 base, 95% CI", len(d), estimate, low, high, p, estimate >= H2_DIFF, high < H2_DIFF)


def _ranked_pairs(cells: ExpCells, n: int, base: set[str]) -> list[tuple[int, int, int, int]]:
    """(e_dense, y_dense, e_ce, y_ce) per base question of noise level n in E3."""
    dense, ce = ey(cells, f"n{n}_dense"), ey(cells, f"n{n}_ce")
    return [(*dense[q], *ce[q]) for q in sorted(dense.keys() & ce.keys() & base)]


def h3(cells: ExpCells, base: set[str]) -> Verdict:
    """Δ_rr(10) - Δ_rr(0) per question with the premise S = Acc_dense(0) - Acc_dense(10) > 0 by its CI, T = min(0.10, 0.5 S)."""
    y = {key: {q: pair[1] for q, pair in ey(cells, key).items()} for key in ("n0_dense", "n0_ce", "n10_dense", "n10_ce")}
    qids = sorted(base.intersection(*y.values()))
    loss = [y["n0_dense"][q] - y["n10_dense"][q] for q in qids]
    s_low, s_high, _ = bootstrap(loss, "H3:S")
    s = _mean(loss)
    t = min(H3_T_MAX, H3_T_SHARE * s)
    d = [(y["n10_ce"][q] - y["n10_dense"][q]) - (y["n0_ce"][q] - y["n0_dense"][q]) for q in qids]
    low, high, p = bootstrap(d, "H3")
    estimate = _mean(d)
    # ASCII: the line also goes to a cp1251 console
    basis = f"A, Delta_rr(10) - Delta_rr(0), S = {s:.3f} (95% CI {s_low:.3f} to {s_high:.3f}), T = {t:.3f}, 95% CI"
    return Verdict("H3", basis, len(d), estimate, low, high, p, estimate >= t, high < t, s_low > 0)


def decompose(pairs: Sequence[tuple[int, int, int, int]]) -> tuple[float, float]:
    """Δ_rank and Δ_comp of (2.6)-(2.7). A term with weight 0 is 0, so an undefined conditional accuracy enters only with weight > 0 (NaN)."""
    p_dense, p_ce = _mean([p[0] for p in pairs]), _mean([p[2] for p in pairs])
    a_dense = {e: _mean([y for ed, y, _, _ in pairs if ed == e]) for e in (0, 1)}
    a_ce = {e: _mean([y for _, _, ec, y in pairs if ec == e]) for e in (0, 1)}
    rank = 0.0 if p_ce == p_dense else (p_ce - p_dense) * (a_dense[1] - a_dense[0])
    comp = _weighted(p_ce, a_ce[1] - a_dense[1]) + _weighted(1 - p_ce, a_ce[0] - a_dense[0])
    return rank, comp


def _weighted(weight: float, value: float) -> float:
    return 0.0 if weight == 0 else weight * value


E3_FIELDS = (
    "n", "questions", "e_dense", "e_ce", "n_e0_dense", "n_e0_ce", "acc_dense", "acc_ce", "acc_change",
    "acc_dense_low", "acc_dense_high", "acc_ce_low", "acc_ce_high",
    "rank", "rank_low", "rank_high", "comp", "comp_low", "comp_high", "boot_valid",
)


def e3_table(cells: ExpCells, base: set[str]) -> list[list[object]]:
    """e@m, accuracy and the (2.8) split Acc_ce - Acc_dense = Δ_rank + Δ_comp per noise level, with bootstrap CIs."""
    table: list[list[object]] = []
    for n in sorted({int(c.split("_")[0].removeprefix("n")) for c, _ in cells}):
        pairs = _ranked_pairs(cells, n, base)
        if not pairs:
            continue
        rank, comp = decompose(pairs)
        change = _mean([p[3] - p[1] for p in pairs])
        if not math.isclose(rank + comp, change, abs_tol=1e-9):
            raise ValueError(f"n{n}: Δ_rank + Δ_comp differs from Acc_ce - Acc_dense. Check decompose against (2.8).")
        boot = [b for b in _resample(pairs, decompose, f"E3:n{n}") if not any(map(math.isnan, b))]
        table.append([
            n, len(pairs), _mean([p[0] for p in pairs]), _mean([p[2] for p in pairs]),
            sum(p[0] == 0 for p in pairs), sum(p[2] == 0 for p in pairs),
            _mean([p[1] for p in pairs]), _mean([p[3] for p in pairs]), change,
            *wilson(sum(p[1] for p in pairs), len(pairs)), *wilson(sum(p[3] for p in pairs), len(pairs)),
            rank, *_percentile([b[0] for b in boot], 0.95), comp, *_percentile([b[1] for b in boot], 0.95), len(boot),
        ])
    return table


PRIORITY_FIELDS = ("n", "source", "questions", "candidates", "top_dense", "top_ce", "rate_dense", "rate_ce", "diff", "low", "high", "e0_dense", "e0_ce")
PRIORITY_SOURCES = ("priority 1", "reserve")


def priority_table(latest: dict[str, dict], negatives: dict[str, Question], priority: dict[str, int], base: set[str]) -> list[list[object]]:
    """Share of hard distractors in the top-m of each ranker by source, priority 1 or reserve, per noise level.

    A split of H3 by question leaves 6 questions with priority 1 only at n = 10, so the split runs over distractors.
    e0 counts the distractors of the source in top-m contexts without evidence. The CI of rate_ce - rate_dense resamples questions.
    """
    top = {(r["condition"], r["qid"]): r["chunk_ids"] for r in latest.values() if r["exp"] == "E3" and r["generator"] == "A"}
    table: list[list[object]] = []
    for n in sorted({int(c.split("_")[0].removeprefix("n")) for c, _ in top} - {0}):
        qids = sorted(q for q in base if (f"n{n}_dense", q) in top and (f"n{n}_ce", q) in top)
        if not qids:
            continue
        # per question: candidates, in dense top-m, in ce top-m, in dense top-m with e = 0, in ce top-m with e = 0
        counts: dict[str, list[tuple[int, int, int, int, int]]] = {s: [] for s in PRIORITY_SOURCES}
        for qid in qids:
            q = negatives[qid]
            ids = q.hard_negative_ids[:n]
            evidence = {cid for f in q.facts for cid in f.chunk_ids}
            ranked = [top[f"n{n}_{r}", qid] for r in ("dense", "ce")]
            if any(set(t) - set(ids) - evidence for t in ranked):
                raise ValueError(f"E3 n{n} {qid}: the context has a chunk outside the evidence and the first {n} hard negatives. Pass the questions file of the E3 plan in --negatives.")
            p = min(priority[qid], n)
            for source, pool in zip(PRIORITY_SOURCES, (set(ids[:p]), set(ids[p:])), strict=True):
                hits = [len(pool.intersection(t)) for t in ranked]
                counts[source].append((len(pool), *hits, *(h if not has_evidence(q, t) else 0 for h, t in zip(hits, ranked, strict=True))))
        for source, rows in counts.items():
            candidates, dense, ce, e0_dense, e0_ce = (sum(col) for col in zip(*rows, strict=True))
            boot = [b for b in _resample(rows, _rate_diff, f"E3:priority:n{n}:{source}") if not math.isnan(b)]
            rates = (dense / candidates, ce / candidates) if candidates else (math.nan, math.nan)
            ci = _percentile(boot, 0.95) if boot else (math.nan, math.nan)
            table.append([n, source, len(rows), candidates, dense, ce, *rates, _rate_diff(rows), *ci, e0_dense, e0_ce])
    return table


def _rate_diff(rows: Sequence[tuple[int, int, int, int, int]]) -> float:
    """Top-m share of ce minus that of dense, a ratio of sums over questions. NaN without candidates."""
    candidates = sum(r[0] for r in rows)
    return math.nan if candidates == 0 else (sum(r[2] for r in rows) - sum(r[1] for r in rows)) / candidates


def memory_report(rows: Sequence[ClassRow], by_qid: dict[str, Question], generator: str, missing: dict[str, int]) -> list[str]:
    """Descriptive H4 lines: Acc_none, OK_MASKED memory and the correct share under the E2 missing defect per stratum.

    For A the lines also split around the knowledge cutoff. missing: qid to y of the E2 missing row, generator A only.
    """
    valid = [r for r in rows if r.cls != "MISSING"]
    groups = {f"stratum {s}": [r for r in valid if stratum(by_qid[r.qid]) == s] for s in ("memory", "recent", "older")}
    if generator == "A":
        before = {r.qid for r in valid if max(period_end(f.fact_id) for f in by_qid[r.qid].facts) <= CUTOFF_A}
        groups[f"facts end <= {CUTOFF_A}"] = [r for r in valid if r.qid in before]
        groups[f"a fact ends > {CUTOFF_A}"] = [r for r in valid if r.qid not in before]
    lines = []
    for name, group in groups.items():
        if group:
            masked = sum(r.subtype == "memory" for r in group)
            right = sum(r.y_ret == 1 for r in group)
            m = masked / right if right else math.nan
            line = f"{generator} {name}: n={len(group)} acc_none={_mean([r.y_none for r in group]):.3f} OK_MASKED memory={masked} m_memory={m:.3f}"
            from_memory = [missing[r.qid] for r in group if r.qid in missing]
            if generator == "A" and from_memory:
                line += f" missing_correct={_mean(from_memory):.3f} of {len(from_memory)}"
            lines.append(line)
    return lines


SHARE_FIELDS = ("generator", "basis", "metric", "k", "n", "value", "low", "high", "method")


def share_table(rows: Sequence[ClassRow], generator: str, basis: str) -> list[list[object]]:
    """Class shares, accuracies, m and h with Wilson 95% intervals, and the (2.4) gap Acc_gold - Acc_ret by paired bootstrap."""
    valid = [r for r in rows if r.cls != "MISSING"]
    n = len(valid)
    right = sum(r.y_ret == 1 for r in valid)
    counts = {f"p_{c}": (sum(r.cls == c for r in valid), n) for c in CLASSES}
    counts |= {
        "p_GW": (sum("GOLD_WORSE" in r.flags for r in valid), n),
        "acc_ret": (right, n),
        "acc_gold": (sum(r.y_gold == 1 for r in valid), n),
        # (2.3) and (2.4): 1 - Acc_ret = p_RET + p_CTX + p_GEN, 1 - Acc_gold = p_GEN + p_GW
        "1-acc_ret": (n - right, n),
        "1-acc_gold": (sum(r.y_gold == 0 for r in valid), n),
        "m": (sum(r.cls == "OK_MASKED" for r in valid), right),
        "h": (sum("HARM" in r.flags for r in valid), n),
    }
    table: list[list[object]] = [[generator, basis, name, k, total, k / total, *wilson(k, total), "wilson"] for name, (k, total) in counts.items() if total]
    gap = [int(r.y_gold == 1) - int(r.y_ret == 1) for r in valid]
    low, high, _ = bootstrap(gap, f"gap:{generator}:{basis}")
    table.append([generator, basis, "acc_gold-acc_ret", sum(gap), n, _mean(gap), low, high, "bootstrap"])
    return table


# Design power of the exact McNemar test: Connor's formula with ψ = 0.25 gives n ≈ 85 at δ = 0.15.
POWER = 0.8
PSI_DESIGN = 0.25


def mde(n: int, psi: float) -> float:
    """Minimum detectable paired difference δ of McNemar at ALPHA and POWER: Connor's n(δ, ψ) solved for δ.

    NaN: no root, or a root above ψ, which no paired data can reach because |δ| = |p10 - p01| <= ψ.
    """
    z_alpha, z_power = NormalDist().inv_cdf(1 - ALPHA / 2), NormalDist().inv_cdf(POWER)

    def excess(delta: float) -> float:
        return (z_alpha * math.sqrt(psi) + z_power * math.sqrt(max(0.0, psi - delta**2))) ** 2 / delta**2 - n

    # excess falls from +inf at δ -> 0 to z_alpha² - n at δ = √ψ
    if psi <= 0 or excess(math.sqrt(psi)) >= 0:
        return math.nan
    delta = brentq(excess, 1e-9, math.sqrt(psi))
    return delta if delta <= psi else math.nan


PAIR_FIELDS = ("exp", "a", "b", "n", "acc_a", "acc_b", "diff", "low", "high", "a_only", "b_only", "p", "p_holm", "mde")


def pair_table(pairs: Sequence[tuple[str, str, str, dict[str, int], dict[str, int]]]) -> list[list[object]]:
    """Two configurations on the same questions: accuracy difference with a paired bootstrap 95% CI, exact McNemar and its MDE.

    p_holm adjusts over the rows of this table. It is descriptive: the hypothesis family is H1, H2, H3, H5.
    """
    table: list[list[object]] = []
    for exp, a, b, ya, yb in pairs:
        qids = sorted(ya.keys() & yb.keys())
        xa, xb = [ya[q] for q in qids], [yb[q] for q in qids]
        diff = [x - z for x, z in zip(xa, xb, strict=True)]
        low, high, _ = bootstrap(diff, f"pair:{exp}:{a}:{b}")
        a_only, b_only = diff.count(1), diff.count(-1)
        table.append([exp, a, b, len(qids), _mean(xa), _mean(xb), _mean(diff), low, high, a_only, b_only, mcnemar(xa, xb), mde(len(qids), (a_only + b_only) / len(qids))])
    for row, p_adj in zip(table, holm([row[11] for row in table]), strict=True):
        row.insert(12, p_adj)
    return table


def config_pairs(e1: ExpCells, e2: ExpCells, e3: ExpCells, base: set[str]) -> list[tuple[str, str, str, dict[str, int], dict[str, int]]]:
    """Configuration pairs: E1 reranker ON vs OFF per k and each k step, E2 position 1 vs 6, E3 ce vs dense per n."""

    def y(cells: ExpCells, condition: str, keep: set[str] | None = None) -> dict[str, int]:
        return {q: pair[1] for q, pair in ey(cells, condition).items() if keep is None or q in keep}

    out = []
    ks = sorted({k_order(c)[1] for c, _ in e1})
    out += [("E1", f"k{k}_on", f"k{k}_off", y(e1, f"k{k}_on"), y(e1, f"k{k}_off")) for k in ks]
    out += [("E1", f"k{k2}_{rr}", f"k{k}_{rr}", y(e1, f"k{k2}_{rr}"), y(e1, f"k{k}_{rr}")) for rr in ("off", "on") for k, k2 in zip(ks, ks[1:])]
    if {"position_1", "position_6"} <= {c for c, _ in e2}:
        out.append(("E2", "position_1", "position_6", y(e2, "position_1", base), y(e2, "position_6", base)))
    levels = sorted({int(c.split("_")[0].removeprefix("n")) for c, _ in e3})
    out += [("E3", f"n{n}_ce", f"n{n}_dense", y(e3, f"n{n}_ce", base), y(e3, f"n{n}_dense", base)) for n in levels]
    return [p for p in out if p[3].keys() & p[4].keys()]


# An E2 defect fed as C_ret gives these classes on the y_gold = 1 base. Other defects keep the evidence.
EXPECTED_CLASSES = {"missing": ("RET", "OK_MASKED"), "incomplete": ("RET", "OK_MASKED")}
EVIDENCE_KEPT = ("CTX", "OK")


def consistency_table(defects: ExpCells, classes: Sequence[ClassRow]) -> list[list[object]]:
    """Class of each E2 defect fed as C_ret with the E4 votes of C_gold and C_none. One E2 repeat votes as a stable vote.

    A code check: with y_gold = 1 the class follows from e(C) and y alone, so it cannot test the CTX and GEN boundary.
    """
    a = {r.qid: r for r in classes if r.generator == "A" and r.cls != "MISSING" and r.y_gold == 1}
    counts: Counter = Counter()
    for (condition, qid), (m, score) in defects.items():
        if qid in a:
            row = a[qid]
            # pure_noise sets only the CTX subtype, which this table does not report
            got = classify(qid, "A", ret=Vote(int(score is Score.CORRECT), 1), gold=Vote(row.y_gold, row.u_gold), none=Vote(row.y_none, 1), e_ret=bool(m.e), pure_noise=False)
            counts[condition, got.cls] += 1
    return [[c, cls, k, cls in EXPECTED_CLASSES.get(c, EVIDENCE_KEPT)] for (c, cls), k in sorted(counts.items())]


CONSISTENCY_FIELDS = ("condition", "class", "count", "expected")
AGREEMENT_FIELDS = ("n", "agree", "share", "kappa", "low", "high")


def class_agreement(classes: Sequence[ClassRow]) -> list[object]:
    """Agreement of the A and B classes: Cohen κ with a 95% paired bootstrap CI over shared questions."""
    labels = {g: {r.qid: r.cls for r in classes if r.generator == g and r.cls != "MISSING"} for g in ("A", "B")}
    pairs = [(labels["A"][qid], labels["B"][qid]) for qid in sorted(labels["A"].keys() & labels["B"].keys())]

    def kappa(sample: Sequence[tuple[str, str]]) -> float:
        return cohen_kappa([a for a, _ in sample], [b for _, b in sample])

    agree = sum(a == b for a, b in pairs)
    low, high = _percentile(_resample(pairs, kappa, "class agreement"), 0.95)
    return [len(pairs), agree, agree / len(pairs), kappa(pairs), low, high]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(
        prog="python -m mkr.analyze",
        description="Classify Exp. 4 and 5 pairs, compute Exp. 1, 2 and 3 metrics and the H1 to H5 verdicts from runs.jsonl.",
    )
    p.add_argument("--journal", type=Path, default=Path("runs.jsonl"))
    p.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    p.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    p.add_argument("--negatives", type=Path, default=Path("data/questions_with_hard_negatives.jsonl"), help="Questions with the hard_negative_ids of the E3 plan")
    p.add_argument("--facts", type=Path, default=Path("data/facts.jsonl"), help="Priority 1 of the E3 distractors")
    p.add_argument("--out", type=Path, default=Path("results/classes.csv"), help="e1.csv, e1_transitions.csv, e2.csv, e3.csv and hypotheses.csv go next to it")
    args = p.parse_args(argv)

    rows, torn = read_journal(args.journal)
    by_id = load_chunks(args.chunks)
    questions = load_questions(args.questions, by_id)
    by_qid = {q.qid: q for q in questions}
    classes = classify_journal(rows, questions)
    write_classes(args.out, classes)
    print(f"{len(classes)} pairs in {args.out}. Torn bytes ignored: {torn}. Drifted rows: {len(drifted(rows))}.")
    print(" ".join(f"{k}={v}" for k, v in sorted(outcome_counts(rows, questions).items())))
    latest = latest_rows(rows)
    base = gold_base(classes)
    defects = exp_cells(rows, questions, "E2")
    missing = {qid: y for qid, (_, y) in ey(defects, "missing").items() if qid in base}
    verdicts, share_rows = _class_report(classes, by_qid, missing)

    cells = exp_cells(rows, questions, "E1")
    if cells:
        rep0, rep1 = ret_repeat(latest, questions, 0), ret_repeat(latest, questions, 1)
        write_csv(args.out.parent / "e1.csv", E1_FIELDS, e1_table(cells))
        write_csv(args.out.parent / "e1_transitions.csv", TRANSITION_FIELDS, transition_table(cells, rep0, rep1))
        print(f"Exp. 1 metrics in {args.out.parent / 'e1.csv'} and {args.out.parent / 'e1_transitions.csv'}.")
        if d := h1_contrast(ey(cells, "k5_off"), ey(cells, "k10_off"), rep0, rep1):
            verdicts.append(h1(d))
    if defects:
        write_csv(args.out.parent / "e2.csv", E2_FIELDS, e2_table(defects, latest, by_qid, base))
        print(f"Exp. 2 metrics in {args.out.parent / 'e2.csv'}.")
        if ey(defects, "noise_hard_5").keys() & ey(defects, "noise_random_5").keys() & base:
            verdicts.append(h2(defects, base))
    ranked = exp_cells(rows, questions, "E3")
    if ranked:
        write_csv(args.out.parent / "e3.csv", E3_FIELDS, e3_table(ranked, base))
        negatives = {q.qid: q for q in load_questions(args.negatives, by_id)}
        facts = load_facts(args.facts)
        if lost := sorted(base - negatives.keys()):
            raise SystemExit(f"{len(lost)} base questions, for example {lost[0]}, are not in {args.negatives}. Pass the questions file of the E3 plan.")
        priority = {qid: distractor_priority(negatives[qid], facts) for qid in base}
        write_csv(args.out.parent / "e3_priority.csv", PRIORITY_FIELDS, priority_table(latest, negatives, priority, base))
        print(f"Exp. 3 metrics in {args.out.parent / 'e3.csv'} and {args.out.parent / 'e3_priority.csv'}.")
        if {"n0_dense", "n0_ce", "n10_dense", "n10_ce"} <= {c for c, _ in ranked}:
            verdicts.append(h3(ranked, base))
    if {"A", "B"} <= {r.generator for r in classes}:
        verdicts.append(h5(classes, rows))
        write_csv(args.out.parent / "class_agreement.csv", AGREEMENT_FIELDS, [class_agreement(classes)])
    if share_rows:
        write_csv(args.out.parent / "shares.csv", SHARE_FIELDS, share_rows)
    if defects:
        table = consistency_table(defects, classes)
        write_csv(args.out.parent / "e2_consistency.csv", CONSISTENCY_FIELDS, table)
        print(f"2.6.6 consistency: {sum(r[2] for r in table if not r[3])} unexpected classes of {sum(r[2] for r in table)} E2 defects fed as C_ret.")
    if pairs := config_pairs(cells, defects, ranked, base):
        write_csv(args.out.parent / "pairs.csv", PAIR_FIELDS, pair_table(pairs))
    print(f"McNemar MDE at psi = {PSI_DESIGN}, power {POWER}: N = 100 gives {mde(100, PSI_DESIGN):.3f}, N = {len(base)} gives {mde(len(base), PSI_DESIGN):.3f}.")
    if verdicts:
        _write_verdicts(args.out.parent / "hypotheses.csv", verdicts)
    return 0


def _class_report(
    classes: Sequence[ClassRow], by_qid: dict[str, Question], missing: dict[str, int]
) -> tuple[list[Verdict], list[list[object]]]:
    """Print class shares and memory lines per generator. Returns the H4 verdicts and the shares.csv rows."""
    verdicts: list[Verdict] = []
    share_rows: list[list[object]] = []
    for generator in sorted({r.generator for r in classes}):
        mine = [r for r in classes if r.generator == generator]
        stable = [r for r in mine if "UNSTABLE" not in r.flags]
        print(generator, "all", _fmt(mine), "| without UNSTABLE", _fmt(stable))
        print("\n".join(memory_report(mine, by_qid, generator, missing)))
        # H4 belongs to Exp. 4. B lines are descriptive.
        role = "" if generator == "A" else ", descriptive"
        for basis, group in (("all pairs", mine), ("without UNSTABLE", stable)):
            if any(r.cls != "MISSING" for r in group):
                share_rows += share_table(group, generator, basis)
            if any(r.cls in FAILURES for r in group):
                verdicts.append(h4(group, f"{generator}, {basis}{role}"))
    return verdicts, share_rows


def _write_verdicts(path: Path, verdicts: Sequence[Verdict]) -> None:
    # Stable sort: H1 to H5, the H4 lines keep their order
    decided = decide(sorted(verdicts, key=lambda v: v.h))
    fields = VERDICT_FIELDS[:-2]
    write_csv(path, VERDICT_FIELDS, [[*(getattr(v, f) for f in fields), p_adj, status] for v, p_adj, status in decided])
    for v, p_adj, status in decided:
        p_text = ""
        if v.p is not None:
            p_text = f" p={v.p:.4f}"
            if p_adj is not None:
                p_text += f" p_adj={p_adj:.4f}"
        print(f"{v.h} {v.basis}: n={v.n} estimate={v.estimate:.3f} CI {v.low:.3f} to {v.high:.3f}{p_text}: {status}")


def _fmt(rows: Sequence[ClassRow]) -> str:
    if all(r.cls == "MISSING" for r in rows):
        return "no classified pairs"
    return " ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}" for k, v in shares(rows).items())


if __name__ == "__main__":
    sys.exit(main())
