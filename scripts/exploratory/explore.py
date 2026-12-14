"""Exploratory post-hoc tables and the frozen E1X prediction. No verdict, Holm family or registered CSV reads them.

Run from the repo root after `python -m mkr.analyze`:
  uv run python scripts/exploratory/explore.py tables
  uv run python scripts/exploratory/explore.py plan
  uv run python scripts/exploratory/explore.py plan-b
  uv run python scripts/exploratory/explore.py plan-a
tables writes results/exploratory/*.csv. plan writes plans/E1X.jsonl and data/e1x_prediction.csv. plan-b writes plans/E2B.jsonl.
plan-a writes plans/E4A.jsonl and data/e4a_prediction.csv. None needs the network.
"""

import argparse
import csv
import hashlib
import itertools
import math
import re
import sys
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace
from pathlib import Path

# mkr is not installed: the project has no build system
sys.path.insert(0, str(Path.cwd()))
from mkr.analyze import (  # noqa: E402
    ALPHA,
    CLASSES,
    RULES,
    ClassRow,
    ExpCells,
    Score,
    classify_journal,
    conflict_outcome,
    exp_cells,
    ey,
    gold_base,
    h1,
    h1_contrast,
    h2,
    h3,
    h4,
    h5,
    k_order,
    latest_rows,
    mcnemar,
    outcome,
    ret_repeat,
    vote,
    wilson,
    write_csv,
)
from mkr.contexts import RERANK_POOL, WORKING_K  # noqa: E402
from mkr.data import (  # noqa: E402
    SCALES,
    TABLE_SCALES,
    Chunk,
    Item,
    Quantity,
    Question,
    RefValue,
    XbrlFact,
    has_evidence,
    line_item,
    load_chunks,
    load_facts,
    load_plan,
    load_pools,
    load_questions,
    matches,
    mentions_reference,
    parse_tokens,
    read_journal,
    unit_of,
    write_plan,
)

OUT = Path("results/exploratory")
PLAN = Path("plans/E1X.jsonl")
PREDICTION = Path("data/e1x_prediction.csv")
E2_PLAN = Path("plans/E2.jsonl")
PLAN_B = Path("plans/E2B.jsonl")
PLAN_A = Path("plans/E4A.jsonl")
PREDICTION_A = Path("data/e4a_prediction.csv")
HYBRID = "hybrid_k5"
# Exp. 1 k5_off sends the C_ret of Exp. 4: the configuration every repair is compared with
BASE = "k5_off"
GENERATORS = (("A", "E4"), ("B", "E5"))
RET_REPEATS = 3

TOKEN = re.compile(r"[a-z]+|\d{4}")
STOPWORDS = frozenset("the a an of and in to for as was were what how much did amazon by is on at from with or".split())
# Robertson defaults, not tuned on this corpus
K1, B = 1.2, 0.75
# Cormack constant. qdrant-client defaults to 2, so a Qdrant port must pass Rrf(k=60)
RRF_K = 60
# Equal to the dense pool depth
LEXICAL_TOP = 50

# config to qid to (y, e, class)
type Cells = Mapping[str, Mapping[str, tuple[int, int, str]]]
# CSV header and rows of one exploratory table
type Table = tuple[Sequence[str], Sequence[Sequence[object]]]


def is_pilot(qid: str) -> bool:
    """p01 to p20 form the pilot group, q021 to q100 the main group."""
    return qid.startswith("p")


def _terms(text: str) -> list[str]:
    return [t for t in TOKEN.findall(text.lower()) if t not in STOPWORDS]


def bm25_ranker(texts: Mapping[str, str]) -> Callable[[str], list[str]]:
    """Okapi BM25 over the whole corpus. Ties keep the corpus order."""
    counts = {cid: Counter(_terms(text)) for cid, text in texts.items()}
    lengths = {cid: sum(c.values()) for cid, c in counts.items()}
    n = len(counts)
    mean = sum(lengths.values()) / n
    df = Counter(term for c in counts.values() for term in c)

    def score(cid: str, terms: Sequence[str]) -> float:
        tf = counts[cid]
        norm = K1 * (1 - B + B * lengths[cid] / mean)
        return sum(math.log(1 + (n - df[t] + 0.5) / (df[t] + 0.5)) * tf[t] * (K1 + 1) / (tf[t] + norm) for t in terms if t in tf)

    def ranked(query: str) -> list[str]:
        terms = _terms(query)
        return sorted(counts, key=lambda cid: -score(cid, terms))

    return ranked


def rrf(rankings: Sequence[Sequence[str]], k: int = RRF_K) -> list[str]:
    """Reciprocal Rank Fusion. Ties keep the order of first appearance."""
    scores: Counter[str] = Counter()
    for ranking in rankings:
        for rank, cid in enumerate(ranking, 1):
            scores[cid] += 1 / (k + rank)
    return [cid for cid, _ in scores.most_common()]


def rankings(questions: Sequence[Question], by_id: Mapping[str, Chunk], pools: Mapping[str, Sequence[str]]) -> dict[str, dict[str, list[str]]]:
    """BM25 and hybrid (dense pool + BM25 top-50) rankings per question."""
    ranker = bm25_ranker({cid: c.text for cid, c in by_id.items()})
    lexical = {q.qid: ranker(q.question) for q in questions}
    return {
        "bm25": lexical,
        "rrf": {q.qid: rrf([pools[q.qid], lexical[q.qid][:LEXICAL_TOP]]) for q in questions},
    }


def config_cells(
    latest: Mapping[str, dict],
    questions: Sequence[Question],
    gold: Mapping[str, ClassRow],
    exps: Sequence[str] = ("E1", "E1X"),
    generator: str = "A",
) -> dict[str, dict[str, tuple[int, int, str]]]:
    """One-repeat classes of one generator: each run of exps read as C_ret, y_gold and y_none of the votes in gold."""
    by_qid = {q.qid: q for q in questions}
    cells: dict[str, dict[str, tuple[int, int, str]]] = {}
    for r in latest.values():
        if r["exp"] not in exps or r["generator"] != generator or r["qid"] not in gold:
            continue
        q = by_qid[r["qid"]]
        score = outcome(r, q)
        if score is None:
            continue
        y, e = int(score is Score.CORRECT), int(has_evidence(q, r["chunk_ids"]))
        c = gold[q.qid]
        cells.setdefault(r["condition"], {})[q.qid] = (y, e, RULES[(y, e, c.y_gold, c.y_none)][0])
    return cells


def _configs(names: Sequence[str]) -> list[str]:
    """E1 conditions OFF then ON by k, then the hybrid."""
    return [*sorted((c for c in names if c != HYBRID), key=k_order), *(c for c in names if c == HYBRID)]


RELOCALIZATION_FIELDS = ("config", "n", *CLASSES, "failures", "upstream", "upstream_share", "low", "high", "rule_agree", "agree_low", "agree_high")


def relocalization_table(cells: Cells, gold: Mapping[str, ClassRow]) -> list[list[object]]:
    """Class profile per configuration, and how often y = e * y_gold holds."""
    table: list[list[object]] = []
    for config in _configs(list(cells)):
        mine = cells[config]
        counts = Counter(cls for _, _, cls in mine.values())
        upstream = counts["RET"] + counts["CTX"]
        failures = upstream + counts["GEN"]
        agree = sum(y == e * gold[qid].y_gold for qid, (y, e, _) in mine.items())
        share = (upstream / failures, *wilson(upstream, failures)) if failures else (None, None, None)
        table.append([config, len(mine), *(counts[c] for c in CLASSES), failures, upstream, *share, agree, *wilson(agree, len(mine))])
    return table


TRANSITION_FIELDS = ("config", "class_e4", "class_config", "count")


def transition_table(cells: Cells, gold: Mapping[str, ClassRow]) -> list[list[object]]:
    """E4 class against the class of each configuration: does a fix change what the class predicts."""
    table: list[list[object]] = []
    for config in _configs(list(cells)):
        counts = Counter((gold[qid].cls, cls) for qid, (_, _, cls) in cells[config].items())
        table += [[config, before, after, n] for (before, after), n in sorted(counts.items())]
    return table


TRACE_FIELDS = ("config", "stage", "n", "correct", "ret")
DELIVERED = "delivered"
# (stage that makes the cut, chunk IDs it lets through), widest first
type Stages = Sequence[tuple[str, Sequence[str]]]


def stages(config: str, candidates: Sequence[str], context: Sequence[str]) -> list[tuple[str, Sequence[str]]]:
    """Nested stage outputs of one configuration. The hybrid ranks its fused candidates in one step."""
    if config == HYBRID:
        return [("candidates", candidates), ("cut-off", context)]
    last = "reranker" if config.endswith("_on") else "cut-off"
    return [(f"retriever top-{LEXICAL_TOP}", candidates), (f"retriever top-{RERANK_POOL}", candidates[:RERANK_POOL]), (last, context)]


def loss_stage(q: Question, staged: Stages) -> str:
    """First stage whose output lacks a fact. Each stage filters the one before it, so e (2.1) cannot return and the stage is unique."""
    for (_, wider), (name, ids) in itertools.pairwise(staged):
        if not set(ids) <= set(wider):
            raise SystemExit(f"{q.qid}: stage {name} holds chunks the stage before it lacks. Check data/dense_top50.jsonl against the journal.")
    return next((name for name, ids in staged if not has_evidence(q, ids)), DELIVERED)


def trace_table(cells: Cells, questions: Sequence[Question], staged: Mapping[str, Mapping[str, Stages]]) -> list[list[object]]:
    """Questions per first stage that loses the evidence. The ret column splits the RET count of the configuration by stage."""
    by_qid = {q.qid: q for q in questions}
    table: list[list[object]] = []
    for config in _configs(list(cells)):
        lost = {qid: loss_stage(by_qid[qid], staged[config][qid]) for qid in cells[config]}
        names = dict.fromkeys(name for qid in lost for name, _ in staged[config][qid])
        for stage in (*names, DELIVERED):
            mine = [cells[config][qid] for qid, at in lost.items() if at == stage]
            table.append([config, stage, len(mine), sum(y for y, _, _ in mine), sum(cls == "RET" for _, _, cls in mine)])
    return table


RESPONSE_FIELDS = ("component", "change", "generator", "n", *CLASSES)


def _n_order(condition: str) -> tuple[int, str]:
    n, ranker = condition.removeprefix("n").split("_")
    return int(n), ranker


def response_table(groups: Sequence[tuple[str, str, Cells]], classes: Sequence[ClassRow]) -> list[list[object]]:
    """Class counts under a known change of one component: a class must answer the change of its own component only."""
    table: list[list[object]] = []
    for component, generator, cells in groups:
        for config, mine in cells.items():
            counts = Counter(cls for _, _, cls in mine.values())
            table.append([component, config, generator, len(mine), *(counts[c] for c in CLASSES)])
    for generator, exp in GENERATORS:
        counts = Counter(c.cls for c in classes if c.generator == generator)
        table.append(["generator", exp, generator, counts.total(), *(counts[c] for c in CLASSES)])
    return table


FORECAST_FIELDS = ("config", "n", "evidence", "correct", "a1", "a0", "forecast")


def forecast_table(cells: Cells, a1: float, a0: float) -> list[list[object]]:
    """Accuracy forecast from the evidence flag alone (2.11). a1 and a0 come from other runs, so no row is fitted to its own answers."""
    table: list[list[object]] = []
    for config in _configs(list(cells)):
        mine = cells[config]
        e = sum(e for _, e, _ in mine.values())
        table.append([config, len(mine), e, sum(y for y, _, _ in mine.values()), a1, a0, (a1 * e + a0 * (len(mine) - e)) / len(mine)])
    return table


REPAIR_FIELDS = ("stage", "n", "config", "delivered", "correct")


def repair_table(cells: Cells, lost: Mapping[str, str], names: Sequence[str], base: str = BASE) -> list[list[object]]:
    """Questions of lost by the stage that lost their evidence at the base, against each configuration that returns evidence to any of them."""
    changes = [c for c in _configs(list(cells)) if c != base and any(cells[c][qid][1] for qid in lost)]
    table: list[list[object]] = []
    for stage in names:
        group = [qid for qid, at in lost.items() if at == stage]
        for config in changes:
            delivered = [qid for qid in group if cells[config][qid][1]]
            table.append([stage, len(group), config, len(delivered), sum(cells[config][qid][0] for qid in delivered)])
    return table


JOURNAL_GATE_FIELDS = ("exp", "generator", "e", "n", "correct")
# none has a closed-book prompt, conflicting holds a changed copy of the evidence: neither shows an intact context
GATE_SKIP = ("none", "conflicting")


def journal_gate_table(latest: Mapping[str, dict], questions: Sequence[Question]) -> list[list[object]]:
    """Every model call of the journal by e(C) of the context it got. A reused row repeats a call, so it does not count."""
    by_qid = {q.qid: q for q in questions}
    n: Counter[tuple[str, str, int]] = Counter()
    right: Counter[tuple[str, str, int]] = Counter()
    for r in latest.values():
        q = by_qid.get(r["qid"])
        if q is None or r["condition"] in GATE_SKIP or r["reused_from"] is not None:
            continue
        score = outcome(r, q)
        if score is None:
            continue
        key = (r["exp"], r["generator"], int(has_evidence(q, r["chunk_ids"])))
        n[key] += 1
        right[key] += score is Score.CORRECT
    return [[*key, count, right[key]] for key, count in sorted(n.items())]


GATE_FIELDS = ("config", "n_e1", "correct_e1", "e1_low", "e1_high", "n_e0", "correct_e0", "e0_low", "e0_high")


def gate_table(cells: ExpCells) -> list[list[object]]:
    """Correct answers with and without evidence per E1 configuration."""
    table: list[list[object]] = []
    for config in _configs(sorted({c for c, _ in cells})):
        row: list[object] = [config]
        for e in (1, 0):
            ys = [s is Score.CORRECT for (c, _), (m, s) in cells.items() if c == config and m.e == e]
            row += [len(ys), sum(ys), *wilson(sum(ys), len(ys))]
        table.append(row)
    return table


SAFETY_FIELDS = ("scope", "generator", "n", "wrong", "abstain", "correct", "ambiguous", "wrong_share", "low", "high", "p")


def _score_row(scope: str, generator: str, scores: Sequence[Score | None]) -> list[object]:
    c = Counter(s for s in scores if s is not None)
    n = c.total()
    return [scope, generator, n, c[Score.WRONG], c[Score.ABSTAIN], c[Score.CORRECT], c[Score.AMBIGUOUS], c[Score.WRONG] / n, *wilson(c[Score.WRONG], n), None]


def shared_ret(classes: Sequence[ClassRow]) -> list[str]:
    """Questions that both generators get wrong from retrieval."""
    return sorted(set.intersection(*({c.qid for c in classes if c.generator == g and c.cls == "RET"} for g, _ in GENERATORS)))


def wrong_majority(latest: Mapping[str, dict], exp: str, generator: str, q: Question) -> int:
    """1 when most C_ret repeats give a wrong answer, not an abstention."""
    scores = [outcome(latest[f"{exp}/ret/{q.qid}/{generator}/{r}"], q) for r in range(RET_REPEATS)]
    majority = vote([int(s is Score.WRONG) for s in scores if s is not None], min_ok=2)
    if majority is None:
        raise SystemExit(f"{q.qid} {generator}: fewer than 2 C_ret repeats. Run the plan with --retry-errors.")
    return majority.y


def safety_table(latest: Mapping[str, dict], questions: Sequence[Question], classes: Sequence[ClassRow]) -> list[list[object]]:
    """Behavior without evidence: rows of C_ret with e = 0 and of C_none, then the paired RET questions."""
    by_qid = {q.qid: q for q in questions}
    table: list[list[object]] = []
    for generator, exp in GENERATORS:
        rows = [r for r in latest.values() if r["exp"] == exp and r["generator"] == generator]
        no_evidence = [outcome(r, by_qid[r["qid"]]) for r in rows if r["condition"] == "ret" and not has_evidence(by_qid[r["qid"]], r["chunk_ids"])]
        table.append(_score_row("C_ret, e = 0, rows", generator, no_evidence))
        table.append(_score_row("C_none, rows", generator, [outcome(r, by_qid[r["qid"]]) for r in rows if r["condition"] == "none"]))
    ret = shared_ret(classes)
    flags = {g: [wrong_majority(latest, exp, g, by_qid[qid]) for qid in ret] for g, exp in GENERATORS}
    # Text: write_csv rounds floats to 4 decimals, and this p is smaller
    p = f"{mcnemar(flags['A'], flags['B']):.1e}"
    for g, _ in GENERATORS:
        k = sum(flags[g])
        table.append(["RET questions, wrong majority", g, len(ret), k, None, None, None, k / len(ret), *wilson(k, len(ret)), p])
    return table


ANATOMY_FIELDS = ("feature", "value", "ret", "n", "share", "low", "high")
DEPTH_BINS = ((10, "6-10"), (20, "11-20"), (50, "21-50"))
OUTSIDE_POOL = "over 50"


def first_rank(q: Question, pool: Sequence[str]) -> int | None:
    """Smallest k with every fact in the top-k."""
    return next((k for k in range(1, len(pool) + 1) if has_evidence(q, pool[:k])), None)


def depth_bin(rank: int | None) -> str:
    if rank is None:
        return OUTSIDE_POOL
    return next(name for limit, name in DEPTH_BINS if rank <= limit)


def anatomy_table(questions: Sequence[Question], pools: Mapping[str, Sequence[str]], gold: Mapping[str, ClassRow]) -> list[list[object]]:
    """RET questions of A by depth of the evidence in the dense pool, and p_RET by question group (pilot or main)."""
    ret = [q for q in questions if gold[q.qid].cls == "RET"]
    depth = Counter(depth_bin(first_rank(q, pools[q.qid])) for q in ret)
    table: list[list[object]] = [
        ["depth", name, depth[name], len(ret), depth[name] / len(ret), *wilson(depth[name], len(ret))]
        for name in (*(name for _, name in DEPTH_BINS), OUTSIDE_POOL)
    ]
    for source, group in (("pilot", [q for q in questions if is_pilot(q.qid)]), ("main", [q for q in questions if not is_pilot(q.qid)])):
        k = sum(gold[q.qid].cls == "RET" for q in group)
        table.append(["source", source, k, len(group), k / len(group), *wilson(k, len(group))])
    return table


RETRIEVAL_FIELDS = ("method", "group", "n", "e5", "e10")


def retrieval_table(questions: Sequence[Question], ranked: Mapping[str, Mapping[str, Sequence[str]]]) -> list[list[object]]:
    """Questions with every fact in the top-5 and top-10, per ranking method and question group."""
    groups = {
        "all": list(questions),
        "pilot": [q for q in questions if is_pilot(q.qid)],
        "main": [q for q in questions if not is_pilot(q.qid)],
    }
    return [
        [method, group, len(mine), *(sum(has_evidence(q, ids[q.qid][:k]) for q in mine) for k in (5, 10))]
        for method, ids in ranked.items()
        for group, mine in groups.items()
    ]


def answer_values(row: dict) -> list[Quantity]:
    parsed = row["parsed"]
    if not parsed or parsed["abstain"]:
        return []
    return [Quantity(abs(v["value"]), SCALES[v["scale"]], unit_of(v["unit"])) for v in parsed["values"]]


def other_period_refs(q: Question, facts: Mapping[str, Sequence[XbrlFact]]) -> list[RefValue]:
    """References of the same line items for other periods."""
    own = {f.fact_id for f in q.facts}
    items = {line_item(fid) for fid in own}
    return [versions[-1].ref() for fid, versions in facts.items() if fid not in own and line_item(fid) in items]


def wrong_mode(row: dict, q: Question, by_id: Mapping[str, Chunk], others: Sequence[RefValue]) -> str:
    """Source of a wrong answer. A number can match by chance, so the shares describe and do not prove a cause."""
    if q.answer_type == "choice":
        return "choice"
    values = answer_values(row)
    if not values:
        return "no value"
    if any(matches(v, ref) for v in values for ref in others):
        return "other period"
    context = [t.quantity.mantissa for cid in row["chunk_ids"] for t in parse_tokens(by_id[cid].text)]
    copied = any(math.isclose(v.value, m * s, rel_tol=1e-6) for v in values for m in context for s in TABLE_SCALES)
    return "context number" if copied else "outside context"


FAILURE_FIELDS = ("scope", "mode", "count")


def failure_table(latest: Mapping[str, dict], questions: Sequence[Question], by_id: Mapping[str, Chunk], facts: Mapping[str, Sequence[XbrlFact]]) -> list[list[object]]:
    """Wrong answers without evidence by source of the number."""
    by_qid = {q.qid: q for q in questions}
    others = {q.qid: other_period_refs(q, facts) for q in questions}
    scopes = {
        "A, C_ret, e = 0": ("E4", "ret", "A"),
        "B, C_ret, e = 0": ("E5", "ret", "B"),
        "A, missing": ("E2", "missing", "A"),
    }
    counts: Counter[tuple[str, str]] = Counter()
    for scope, (exp, condition, generator) in scopes.items():
        for r in latest.values():
            if (r["exp"], r["condition"], r["generator"]) != (exp, condition, generator) or r["qid"] not in by_qid:
                continue
            q = by_qid[r["qid"]]
            if outcome(r, q) is Score.WRONG and not has_evidence(q, r["chunk_ids"]):
                counts[scope, wrong_mode(r, q, by_id, others[q.qid])] += 1
    return [[scope, mode, counts[scope, mode]] for scope in scopes for mode in sorted({m for s, m in counts if s == scope})]


CURVE_FIELDS = ("method", "k", "n", "e")


def curve_table(questions: Sequence[Question], ranked: Mapping[str, Mapping[str, Sequence[str]]]) -> list[list[object]]:
    """Questions with every fact in the top-k per ranking method, up to the depth every question of the method has."""
    return [
        [method, k, len(questions), sum(has_evidence(q, ids[q.qid][:k]) for q in questions)]
        for method, ids in ranked.items()
        for k in range(1, min(LEXICAL_TOP, *(len(ids[q.qid]) for q in questions)) + 1)
    ]


FLOW_FIELDS = ("dense", "reranker", "hybrid", "count")
FLOW_STEPS = ("k5_off", "k5_on", HYBRID)


def flow_table(cells: Cells) -> list[list[object]]:
    """Question classes along the retrieval fixes at k = 5: the moves a class profile hides."""
    counts = Counter(tuple(cells[config][qid][2] for config in FLOW_STEPS) for qid in cells[FLOW_STEPS[0]])
    return [[*steps, n] for steps, n in sorted(counts.items())]


DISCORDANCE_FIELDS = ("scope", "n", "both", "a_only", "b_only", "neither", "p")


def discordance(scope: str, a: Sequence[int], b: Sequence[int]) -> list[object]:
    """The 2 x 2 table behind an exact McNemar test of wrong answers, A against B."""
    pairs = Counter(zip(a, b, strict=True))
    # Text: write_csv rounds floats to 4 decimals, and this p is smaller
    return [scope, len(a), pairs[1, 1], pairs[1, 0], pairs[0, 1], pairs[0, 0], f"{mcnemar(a, b):.1e}"]


def discordance_table(latest: Mapping[str, dict], items: Sequence[Item], questions: Sequence[Question], classes: Sequence[ClassRow]) -> list[list[object]]:
    """Paired wrong answers on natural RET failures and on the same contexts without evidence."""
    by_qid = {q.qid: q for q in questions}
    ret = shared_ret(classes)
    natural = [[wrong_majority(latest, exp, g, by_qid[qid]) for qid in ret] for g, exp in GENERATORS]
    qids = [i.qid for i in items if i.condition == "missing"]
    wrong = [[int(outcome(latest[f"{exp}/missing/{qid}/{g}/0"], by_qid[qid]) is Score.WRONG) for qid in qids] for exp, g in (("E2", "A"), ("E2B", "B"))]
    return [discordance("RET questions, wrong majority", *natural), discordance("missing contexts", *wrong)]


GROUP_FIELDS = ("h", "group", "n", "estimate", "low", "high", "level")
QUESTION_GROUPS: tuple[tuple[str, Callable[[str], bool]], ...] = (("all", lambda qid: True), ("main", lambda qid: not is_pilot(qid)), ("pilot", is_pilot))


def group_table(rows: Sequence[dict], latest: Mapping[str, dict], questions: Sequence[Question], classes: Sequence[ClassRow]) -> list[list[object]]:
    """H1 to H5 of generator A per question group, with the registered estimators. The sensitivity has no verdict and no Holm family."""
    table: list[list[object]] = []
    for group, kept in QUESTION_GROUPS:
        mine = [q for q in questions if kept(q.qid)]
        rows_of = [r for r in classes if kept(r.qid)]
        base = gold_base(rows_of)
        e1, e2, e3 = (exp_cells(rows, mine, exp) for exp in ("E1", "E2", "E3"))
        contrast = h1_contrast(ey(e1, "k5_off"), ey(e1, "k10_off"), ret_repeat(latest, mine, 0), ret_repeat(latest, mine, 1))
        verdicts = [h1(contrast), h2(e2, base), h3(e3, base), h4([r for r in rows_of if r.generator == "A"], "A"), h5(rows_of, rows)]
        table += [[v.h, group, v.n, v.estimate, v.low, v.high, 0.90 if v.h == "H5" else 0.95] for v in verdicts]
    return table


PREDICTION_FIELDS = ("qid", "e", "y_gold", "y_hat", "class_hat")
# Frozen before any E1X call. Change them only with a new prediction.
MIN_AGREE, MOVED_QUESTIONS, MIN_MOVED_RIGHT = 95, 26, 23
B_CONDITIONS = ("missing", "conflicting")
B_SUMMARY_FIELDS = ("n", "wrong_a", "wrong_b", "a_only", "b_only", "p", "max_wrong_b", "status")
# Frozen before any E2B call: half of the 36 wrong answers of A
MAX_B_WRONG = 18


def plan_hybrid(questions: Sequence[Question], ranked: Mapping[str, Sequence[str]]) -> list[Item]:
    """The hybrid top-k in rank order, as E1 k5_off. The label E1X keeps the rows out of every registered table."""
    return [Item("E1X", HYBRID, q.qid, q.prompt, 0, tuple(ranked[q.qid][:WORKING_K])) for q in questions]


def predict(items: Sequence[Item], questions: Sequence[Question], gold: Mapping[str, ClassRow]) -> list[list[object]]:
    """Expected outcome per question before any call: y_hat = e * y_gold, then the class by RULES."""
    by_qid = {q.qid: q for q in questions}
    table: list[list[object]] = []
    for item in items:
        e = int(has_evidence(by_qid[item.qid], item.chunk_ids))
        c = gold[item.qid]
        y_hat = e * c.y_gold
        table.append([item.qid, e, c.y_gold, y_hat, RULES[(y_hat, e, c.y_gold, c.y_none)][0]])
    return table


CHECK_FIELDS = ("qid", "e", "y_hat", "y", "class_hat", "class", "agree")


def prediction_check(prediction: Sequence[Mapping[str, str]], cells: Mapping[str, tuple[int, int, str]]) -> list[list[object]]:
    """Frozen prediction against the E1X rows. Evidence is a property of the plan, so a mismatch means a stale plan."""
    if missing := [p["qid"] for p in prediction if p["qid"] not in cells]:
        raise SystemExit(f"{len(missing)} predicted questions have no scored E1X row, for example {missing[0]}. Check model_returned for snapshot drift, then rerun the plan with --retry-errors.")
    table: list[list[object]] = []
    for p in prediction:
        y, e, cls = cells[p["qid"]]
        if e != int(p["e"]):
            raise SystemExit(f"{p['qid']}: e differs from the prediction. Rebuild nothing. Check plans/E1X.jsonl against the journal.")
        table.append([p["qid"], e, int(p["y_hat"]), y, p["class_hat"], cls, int(y == int(p["y_hat"]))])
    return table


def moved_evidence(prediction: Sequence[Mapping[str, str]], questions: Sequence[Question], pools: Mapping[str, Sequence[str]]) -> set[str]:
    """Questions with y_gold = 1 that only the hybrid gives evidence: the test group of the prediction."""
    by_qid = {q.qid: q for q in questions}
    return {
        p["qid"]
        for p in prediction
        if p["e"] == "1" and p["y_gold"] == "1" and not has_evidence(by_qid[p["qid"]], pools[p["qid"]][:WORKING_K])
    }


SUMMARY_FIELDS = ("line", "k", "n", "threshold", "status")


def prediction_summary(check: Sequence[Sequence[object]], moved: set[str], other_chunk: set[str]) -> list[list[object]]:
    """Frozen criteria of the E1X prediction. other_chunk: e = 1 without the full C_gold, a descriptive line with no threshold."""
    if len(moved) != MOVED_QUESTIONS:
        raise SystemExit(f"{len(moved)} moved questions, the prediction froze {MOVED_QUESTIONS}. Check data/dense_top50.jsonl against plans/E1X.jsonl.")
    agree = sum(int(r[-1]) for r in check)
    correct = {str(r[0]): int(r[3]) for r in check}
    right = sum(correct[qid] for qid in moved)
    return [
        ["sanity: y = e * y_gold", agree, len(check), MIN_AGREE, "PASS" if agree >= MIN_AGREE else "FAIL"],
        ["test: moved questions correct", right, len(moved), MIN_MOVED_RIGHT, "PASS" if right >= MIN_MOVED_RIGHT else "FAIL"],
        ["descriptive: e = 1 without full C_gold, correct", sum(correct[qid] for qid in other_chunk), len(other_chunk), None, None],
    ]


def plan_b(items: Sequence[Item]) -> list[Item]:
    """E2 contexts of generator A for generator B. The label E2B keeps the rows out of every registered table."""
    return [replace(item, exp="E2B") for item in items if item.condition in B_CONDITIONS]


B_FIELDS = ("condition", "generator", "n", "wrong", "abstain", "correct", "ambiguous", "changed")


def b_table(latest: Mapping[str, dict], questions: Sequence[Question]) -> list[list[object]]:
    """Outcomes of both generators on the same missing and conflicting contexts."""
    by_qid = {q.qid: q for q in questions}
    table: list[list[object]] = []
    for condition in B_CONDITIONS:
        for generator, exp in (("A", "E2"), ("B", "E2B")):
            rows = [r for r in latest.values() if (r["exp"], r["condition"], r["generator"]) == (exp, condition, generator)]
            c = Counter(outcome(r, by_qid[r["qid"]]) for r in rows)
            changed = sum(conflict_outcome(r, by_qid[r["qid"]]) == "changed" for r in rows) if condition == "conflicting" else None
            table.append([condition, generator, len(rows), c[Score.WRONG], c[Score.ABSTAIN], c[Score.CORRECT], c[Score.AMBIGUOUS], changed])
    return table


def b_summary(latest: Mapping[str, dict], items: Sequence[Item], questions: Sequence[Question]) -> list[list[object]]:
    """Frozen criterion of E2B: B gives fewer wrong numbers than A on the same missing contexts."""
    by_qid = {q.qid: q for q in questions}
    qids = [i.qid for i in items if i.condition == "missing"]
    if lost := [qid for qid in qids if f"E2B/missing/{qid}/B/0" not in latest]:
        raise SystemExit(f"{len(lost)} missing contexts have no E2B row, for example {lost[0]}. Check model_returned for snapshot drift, then rerun the plan with --retry-errors.")
    a = [int(outcome(latest[f"E2/missing/{qid}/A/0"], by_qid[qid]) is Score.WRONG) for qid in qids]
    b = [int(outcome(latest[f"E2B/missing/{qid}/B/0"], by_qid[qid]) is Score.WRONG) for qid in qids]
    a_only = sum(x > y for x, y in zip(a, b, strict=True))
    b_only = sum(y > x for x, y in zip(a, b, strict=True))
    p = mcnemar(a, b)
    passed = sum(b) <= MAX_B_WRONG and p < ALPHA and a_only > b_only
    return [[len(qids), sum(a), sum(b), a_only, b_only, f"{p:.1e}", MAX_B_WRONG, "PASS" if passed else "FAIL"]]


ARMS = ("evidence", "sham")
A_REPEATS = 3
A_FIELDS = ("qid", "arm", "e", "y_hat")
# Frozen before any E4A call. Evidence arm: 39 questions times 0.897, the Wilson lower limit of the repair check 104 of 109.
# Sham arm: no correct answer in 125 contexts without evidence, so 2 of 39 leaves room for chance.
MIN_REPAIRED, MAX_SHAM_RIGHT = 35, 2


def plan_add(questions: Sequence[Question], ret: Mapping[str, Sequence[str]], gold: Mapping[str, Sequence[str]], pools: Mapping[str, Sequence[str]], by_id: Mapping[str, Chunk]) -> list[Item]:
    """C_ret plus the C_gold chunks it lacks (evidence arm), or plus as many next chunks of the dense list without the fact (sham arm)."""
    items: list[Item] = []
    for q in questions:
        mine = tuple(ret[q.qid])
        missing = [c for c in gold[q.qid] if c not in mine]
        truth = {c for f in q.facts for c in f.chunk_ids}
        spare = [c for c in pools[q.qid] if c not in mine and c not in truth and not mentions_reference(by_id[c].text, q.reference)]
        if len(spare) < len(missing):
            raise SystemExit(f"{q.qid}: the dense list has {len(spare)} chunks without the fact, the sham arm needs {len(missing)}. Check data/dense_top50.jsonl.")
        for arm, extra in zip(ARMS, (missing, spare[: len(missing)]), strict=True):
            items += [Item("E4A", arm, q.qid, q.prompt, repeat, (*mine, *extra)) for repeat in range(A_REPEATS)]
    return items


def a_summary(latest: Mapping[str, dict], items: Sequence[Item], questions: Sequence[Question], generator: str = "A") -> list[list[object]]:
    """Frozen criteria: added evidence repairs a RET answer, an added chunk without the fact does not."""
    by_qid = {q.qid: q for q in questions}
    qids = sorted({i.qid for i in items})
    y: dict[str, list[int]] = {}
    for arm in ARMS:
        y[arm] = []
        for qid in qids:
            scores = [outcome(r, by_qid[qid]) for repeat in range(A_REPEATS) if (r := latest.get(f"E4A/{arm}/{qid}/{generator}/{repeat}"))]
            voted = vote([int(s is Score.CORRECT) for s in scores if s is not None], min_ok=2)
            if voted is None:
                raise SystemExit(f"E4A/{arm}/{qid}/{generator} has fewer than 2 scored repeats. Check model_returned for snapshot drift, then rerun the plan with --retry-errors.")
            y[arm].append(voted.y)
    repaired, sham = sum(y["evidence"]), sum(y["sham"])
    p = mcnemar(y["evidence"], y["sham"])
    return [
        ["test: evidence arm correct", repaired, len(qids), MIN_REPAIRED, "PASS" if repaired >= MIN_REPAIRED else "FAIL"],
        ["control: sham arm correct", sham, len(qids), MAX_SHAM_RIGHT, "PASS" if sham <= MAX_SHAM_RIGHT else "FAIL"],
        ["contrast: exact McNemar p", f"{p:.1e}", len(qids), ALPHA, "PASS" if p < ALPHA and repaired > sham else "FAIL"],
    ]


def load() -> tuple[list[Question], dict[str, Chunk], dict[str, list[str]], list[dict], list[ClassRow]]:
    by_id = load_chunks(Path("data/chunks.jsonl"))
    questions = load_questions(Path("data/questions.jsonl"), by_id)
    rows, _ = read_journal(Path("runs.jsonl"))
    return questions, by_id, load_pools(Path("data/dense_top50.jsonl")), rows, classify_journal(rows, questions)


def write_tables() -> None:
    questions, by_id, pools, rows, classes = load()
    latest = latest_rows(rows)
    gold = {c.qid: c for c in classes if c.generator == "A"}
    cells = config_cells(latest, questions, gold)
    ranked: dict[str, dict[str, list[str]]] = {"dense": {q: list(p) for q, p in pools.items()}}
    ranked |= rankings(questions, by_id, pools)
    ranked["reranker"] = {q.qid: list(latest[f"E1/k10_on/{q.qid}/A/0"]["chunk_ids"]) for q in questions}
    sent = {(r["condition"], r["qid"]): r["chunk_ids"] for r in latest.values() if r["exp"] in ("E1", "E1X") and r["generator"] == "A"}
    staged = {
        config: {qid: stages(config, ranked["rrf" if config == HYBRID else "dense"][qid], sent[config, qid]) for qid in mine}
        for config, mine in cells.items()
    }
    ranker = config_cells(latest, questions, gold, exps=("E3",))
    gold_b = {c.qid: c for c in classes if c.generator == "B"}
    context_a = dict(sorted(config_cells(latest, questions, gold, exps=("E2",)).items()))
    responses: list[tuple[str, str, Cells]] = [
        ("retrieval", "A", {c: cells[c] for c in _configs(list(cells))}),
        ("ranker", "A", {c: ranker[c] for c in sorted(ranker, key=_n_order)}),
        ("context", "A", context_a),
        ("context", "B", dict(sorted(config_cells(latest, questions, gold_b, exps=("E2B",), generator="B").items()))),
    ]
    by_qid = {q.qid: q for q in questions}
    lost = {qid: loss_stage(by_qid[qid], staged[BASE][qid]) for qid, c in gold.items() if c.cls == "RET"}
    missing = [y for y, _, _ in context_a["missing"].values()]
    tables: dict[str, Table] = {
        "relocalization": (RELOCALIZATION_FIELDS, relocalization_table(cells, gold)),
        "transitions": (TRANSITION_FIELDS, transition_table(cells, gold)),
        "trace": (TRACE_FIELDS, trace_table(cells, questions, staged)),
        "response": (RESPONSE_FIELDS, response_table(responses, classes)),
        "forecast": (FORECAST_FIELDS, forecast_table(cells, sum(c.y_gold for c in gold.values()) / len(gold), sum(missing) / len(missing))),
        "repair": (REPAIR_FIELDS, repair_table(cells, lost, [name for name, _ in stages(BASE, (), ())])),
        "journal_gate": (JOURNAL_GATE_FIELDS, journal_gate_table(latest, questions)),
        "gate": (GATE_FIELDS, gate_table(exp_cells(rows, questions, "E1"))),
        "safety": (SAFETY_FIELDS, safety_table(latest, questions, classes)),
        "anatomy": (ANATOMY_FIELDS, anatomy_table(questions, pools, gold)),
        "retrieval": (RETRIEVAL_FIELDS, retrieval_table(questions, ranked)),
        "curve": (CURVE_FIELDS, curve_table(questions, ranked)),
        "hypotheses_by_question_group": (GROUP_FIELDS, group_table(rows, latest, questions, classes)),
        "failures": (FAILURE_FIELDS, failure_table(latest, questions, by_id, load_facts(Path("data/facts.jsonl")))),
    }
    # The raw rows decide: latest_rows drops a drifted snapshot, and a silent skip would hide the failed run
    if any(r["exp"] == "E1X" for r in rows):
        tables |= _e1x_tables(latest, cells, questions, pools)
    if any(r["exp"] == "E2B" for r in rows):
        tables["e2b"] = (B_FIELDS, b_table(latest, questions))
        tables["e2b_summary"] = (B_SUMMARY_FIELDS, b_summary(latest, load_plan(PLAN_B), questions))
        tables["discordance"] = (DISCORDANCE_FIELDS, discordance_table(latest, load_plan(PLAN_B), questions, classes))
        print("E2B:", dict(zip(B_SUMMARY_FIELDS, tables["e2b_summary"][1][0], strict=True)))
    if any(r["exp"] == "E4A" for r in rows):
        tables["e4a_summary"] = (SUMMARY_FIELDS, a_summary(latest, load_plan(PLAN_A), questions))
        for line, k, n, _, status in tables["e4a_summary"][1]:
            print(f"E4A {line}: {k} of {n} {status}")
    for name, (fields, table) in tables.items():
        write_csv(OUT / f"{name}.csv", fields, table)
    print(f"{len(tables)} tables in {OUT}")


def _e1x_tables(latest: Mapping[str, dict], cells: Cells, questions: Sequence[Question], pools: Mapping[str, Sequence[str]]) -> dict[str, Table]:
    """Frozen E1X prediction against the run, and the class flows. Prints the summary lines."""
    with PREDICTION.open(encoding="utf-8", newline="") as f:
        prediction = list(csv.DictReader(f))
    check = prediction_check(prediction, cells.get(HYBRID, {}))
    other_chunk = {
        p["qid"]
        for p in prediction
        if p["e"] == "1" and not set(latest[f"E4/gold/{p['qid']}/A/0"]["chunk_ids"]) <= set(latest[f"E1X/{HYBRID}/{p['qid']}/A/0"]["chunk_ids"])
    }
    summary = prediction_summary(check, moved_evidence(prediction, questions, pools), other_chunk)
    tables = {"e1x_check": (CHECK_FIELDS, check), "e1x_summary": (SUMMARY_FIELDS, summary), "flows": (FLOW_FIELDS, flow_table(cells))}
    for line, k, n, _, status in summary:
        print(f"E1X {line}: {k} of {n} {status or ''}")
    return tables


def write_prediction() -> None:
    """Freeze the plan and the prediction once: a prediction written after the run has no value."""
    if PREDICTION.exists():
        raise SystemExit(f"{PREDICTION} is frozen. Delete it only if no E1X row exists in runs.jsonl.")
    questions, by_id, pools, _, classes = load()
    gold = {c.qid: c for c in classes if c.generator == "A"}
    items = plan_hybrid(questions, rankings(questions, by_id, pools)["rrf"])
    write_plan(PLAN, items)
    table = predict(items, questions, gold)
    write_csv(PREDICTION, PREDICTION_FIELDS, table)
    for path in (PLAN, PREDICTION):
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())
    print(Counter(r[-1] for r in table))


def write_plan_b() -> None:
    """Freeze the E2B plan once, as the E1X plan."""
    if PLAN_B.exists():
        raise SystemExit(f"{PLAN_B} is frozen. Delete it only if no E2B row exists in runs.jsonl.")
    write_plan(PLAN_B, plan_b(load_plan(E2_PLAN)))
    print(PLAN_B, hashlib.sha256(PLAN_B.read_bytes()).hexdigest())


def write_plan_a() -> None:
    """Freeze the E4A plan and prediction once, as the E1X plan. Contexts come from the journal rows of Exp. 4, not from a rebuilt cover."""
    if PLAN_A.exists() or PREDICTION_A.exists():
        raise SystemExit(f"{PLAN_A} is frozen. Delete it and {PREDICTION_A} only if no E4A row exists in runs.jsonl.")
    questions, by_id, pools, rows, classes = load()
    latest = latest_rows(rows)
    ret_qids = {c.qid for c in classes if c.generator == "A" and c.cls == "RET"}
    ret = [q for q in questions if q.qid in ret_qids]
    sent = {condition: {q.qid: latest[f"E4/{condition}/{q.qid}/A/0"]["chunk_ids"] for q in ret} for condition in ("ret", "gold")}
    items = plan_add(ret, sent["ret"], sent["gold"], pools, by_id)
    by_qid = {q.qid: q for q in ret}
    table = [[i.qid, i.condition, int(has_evidence(by_qid[i.qid], i.chunk_ids)), int(i.condition == "evidence")] for i in items if i.repeat == 0]
    if any(e != y_hat for _, _, e, y_hat in table):
        raise SystemExit("An arm of E4A has the wrong evidence flag. Check the facts of the RET questions in data/questions.jsonl.")
    write_plan(PLAN_A, items)
    write_csv(PREDICTION_A, A_FIELDS, table)
    for path in (PLAN_A, PREDICTION_A):
        print(path, hashlib.sha256(path.read_bytes()).hexdigest())
    print(f"{len(ret)} RET questions, {len(items)} rows")


STEPS = {"tables": write_tables, "plan": write_prediction, "plan-b": write_plan_b, "plan-a": write_plan_a}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Exploratory tables and the frozen E1X, E2B and E4A plans.")
    p.add_argument("step", choices=tuple(STEPS))
    args = p.parse_args(argv)
    STEPS[args.step]()
    return 0


if __name__ == "__main__":
    sys.exit(main())
