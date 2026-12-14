import json
import math
import socket
from pathlib import Path

import pytest

from mkr.analyze import (
    ClassRow,
    Retrieval,
    Score,
    Verdict,
    bootstrap,
    class_agreement,
    classify_journal,
    cohen_kappa,
    conflict_outcome,
    consistency_table,
    decide,
    decompose,
    h1_contrast,
    h2,
    h3,
    h4,
    h5,
    holm,
    main,
    mcnemar,
    mde,
    outcome_counts,
    pair_table,
    priority_table,
    retrieval_metrics,
    share_table,
    significant,
    transitions,
    verdict,
    wilson,
)
from mkr.data import Chunk, Fact, Question, RefValue

CHUNKS = {
    cid: Chunk(chunk_id=cid, doc="AMZN-10K-2023", fiscal_period="FY2023", section="s", page=1, ordinal=i, text=t, n_tokens=5)
    for i, (cid, t) in enumerate([("e1", "AWS operating income was $24,631 million."), ("h1", "Other text.")])
}
Q = Question(
    qid="q1",
    question="What was AWS operating income in 2023?",
    answer_type="numeric",
    reference=[RefValue(value=24631, scale=1e6, unit="USD")],
    reference_text="$24.6 billion",
    q_type="single",
    facts=[Fact(fact_id="us-gaap:OperatingIncomeLoss|2023-01-01/2023-12-31|srt:SegmentsAxis=amzn:AmazonWebServicesSegmentMember|iso4217:USD", chunk_ids=["e1"])],
)
RIGHT, WRONG = "ANSWER: $24.6 billion", "ANSWER: $20 billion"


def _row(condition: str, repeat: int, response: str, *, status: str = "ok", returned: str = "m-1", chunk_ids=("e1",)) -> dict:
    return {
        "item": f"E4/{condition}/q1/A/{repeat}",
        "exp": "E4",
        "condition": condition,
        "qid": "q1",
        "generator": "A",
        "model": "m-1",
        "model_returned": returned,
        "status": status,
        "parsed": None,
        "response": response,
        "chunk_ids": list(chunk_ids) if condition != "none" else [],
    }


def _ladder(ret: list[str], gold: list[str], none: str, ret_ids=("h1",)) -> list[dict]:
    rows = [_row("ret", i, r, chunk_ids=ret_ids) for i, r in enumerate(ret)]
    return rows + [_row("gold", i, g) for i, g in enumerate(gold)] + [_row("none", 0, none)]


def test_retrieval_failure_from_journal() -> None:
    [row] = classify_journal(_ladder([WRONG] * 3, [RIGHT] * 3, WRONG), [Q])
    assert (row.cls, row.e_ret, row.flags) == ("RET", 0, ())


def test_ctx_subtype_compares_c_gold_as_sent() -> None:
    [pure] = classify_journal(_ladder([WRONG] * 3, [RIGHT] * 3, WRONG, ret_ids=("e1", "h1")), [Q])
    assert (pure.cls, pure.subtype) == ("CTX", "pure_noise")
    rows = _ladder([WRONG] * 3, [RIGHT] * 3, WRONG, ret_ids=("e1", "h1"))
    rows[3:6] = [_row("gold", i, RIGHT, chunk_ids=("t25",)) for i in range(3)]
    assert classify_journal(rows, [Q])[0].subtype == "noise_or_worse_chunk"


def test_errors_do_not_vote_and_retries_replace_them() -> None:
    rows = _ladder([WRONG] * 3, [RIGHT, RIGHT, RIGHT], WRONG)
    rows[3] = _row("gold", 0, "", status="error")
    rows[4] = _row("gold", 1, "", status="error")
    assert classify_journal(rows, [Q])[0].cls == "MISSING"
    rows.append(_row("gold", 0, RIGHT))  # --retry-errors appends a newer row for the item
    assert classify_journal(rows, [Q])[0].cls == "RET"


def test_refusal_counts_as_wrong() -> None:
    rows = _ladder([WRONG] * 3, [RIGHT] * 3, RIGHT)
    rows[-1] = _row("none", 0, "", status="refused")
    assert classify_journal(rows, [Q])[0].y_none == 0


def test_drifted_snapshot_rows_leave_the_vote() -> None:
    rows = _ladder([WRONG] * 3, [RIGHT] * 3, WRONG)
    rows[3] = _row("gold", 0, RIGHT, returned="m-2")
    rows[4] = _row("gold", 1, RIGHT, returned="m-2")
    assert classify_journal(rows, [Q])[0].cls == "MISSING"


def test_outcome_counts_report_status_and_score_apart() -> None:
    rows = _ladder([WRONG, "AWS earned $24.6 billion, up from $22.8 billion.", RIGHT], [RIGHT] * 3, "ANSWER: INSUFFICIENT_CONTEXT")
    rows[3] = _row("gold", 0, "", status="error")
    counts = outcome_counts(rows, [Q])
    assert counts["score:ambiguous"] == 1
    assert counts["score:abstain"] == 1
    assert counts["status:error"] == 1
    assert counts["score:no_vote"] == 1
    assert sum(v for k, v in counts.items() if k.startswith("status:")) == 7


def _write_inputs(tmp_path: Path) -> list[str]:
    (tmp_path / "chunks.jsonl").write_text("".join(c.model_dump_json() + "\n" for c in CHUNKS.values()), encoding="utf-8")
    (tmp_path / "q.jsonl").write_text(Q.model_dump_json() + "\n", encoding="utf-8")
    rows = _ladder([RIGHT, WRONG, RIGHT], [RIGHT] * 3, WRONG, ret_ids=("e1",))
    rows += [_e1_row("k5_off", RIGHT, ("e1",)), _e1_row("k10_off", WRONG, ("e1", "h1"))]
    (tmp_path / "runs.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return ["--journal", str(tmp_path / "runs.jsonl"), "--questions", str(tmp_path / "q.jsonl"), "--chunks", str(tmp_path / "chunks.jsonl")]


def _e1_row(condition: str, response: str, chunk_ids: tuple[str, ...]) -> dict:
    return {**_row("ret", 0, response, chunk_ids=chunk_ids), "item": f"E1/{condition}/q1/A/0", "exp": "E1", "condition": condition}


def test_csv_is_byte_stable_and_needs_no_network(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def no_network(*args, **kwargs):
        raise AssertionError("analyze.py opened a socket")

    monkeypatch.setattr(socket, "socket", no_network)
    args = _write_inputs(tmp_path)
    outputs = {}
    for run in ("a", "b"):
        main([*args, "--out", str(tmp_path / run / "classes.csv")])
        outputs[run] = {f.name: f.read_bytes() for f in sorted((tmp_path / run).iterdir())}
    assert outputs["a"] == outputs["b"]
    assert set(outputs["a"]) == {"classes.csv", "e1.csv", "e1_transitions.csv", "hypotheses.csv", "pairs.csv", "shares.csv"}
    assert outputs["a"]["classes.csv"].decode("utf-8").splitlines()[1] == "q1,A,0,1,1,1,0,1,OK,,UNSTABLE"
    # k5_off -> k10_off and E4 ret repeat 0 -> 1 both lose a right answer with evidence, so the H1 contrast is 0.
    assert outputs["a"]["hypotheses.csv"].decode("utf-8").splitlines()[1].startswith("H1,")
    assert outputs["a"]["e1_transitions.csv"].decode("utf-8").splitlines()[1:] == [
        "E1,off,5,10,1,0.0000,1.0000,0.0000,-1.0000",
        "E4 ret repeats 0 and 1,off,5,5,1,0.0000,1.0000,0.0000,-1.0000",
    ]


def test_mcnemar_exact() -> None:
    assert math.isclose(mcnemar([1] * 6 + [0] * 4, [0] * 6 + [0] * 4), 2 * 0.5**6)
    assert mcnemar([1, 0], [1, 0]) == 1.0


def test_wilson_interval() -> None:
    low, high = wilson(8, 10)
    assert math.isclose(low, 0.4902, abs_tol=1e-4)
    assert math.isclose(high, 0.9433, abs_tol=1e-4)


def test_cohen_kappa() -> None:
    assert cohen_kappa(["a", "a", "b", "b"], ["a", "a", "b", "b"]) == 1.0
    assert math.isclose(cohen_kappa(["a", "a", "b", "b"], ["a", "b", "a", "b"]), 0.0)


def test_class_agreement_counts_shared_questions_and_skips_missing() -> None:
    def row(qid: str, generator: str, cls: str) -> ClassRow:
        return ClassRow(qid, generator, 0, 0, 0, 1, 1, 1, cls, "", ())

    classes = [row(q, g, c) for q, g, c in (("a", "A", "OK"), ("a", "B", "OK"), ("b", "A", "RET"), ("b", "B", "RET"), ("c", "A", "RET"), ("c", "B", "OK"), ("d", "A", "OK"), ("d", "B", "MISSING"))]
    n, agree, share, kappa, low, high = class_agreement(classes)
    assert (n, agree) == (3, 2)
    assert share == pytest.approx(2 / 3)
    assert kappa == pytest.approx(cohen_kappa(["OK", "RET", "RET"], ["OK", "RET", "OK"]))
    assert low <= high


def test_holm() -> None:
    assert holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])


def test_retrieval_metrics_by_fact_and_chunk() -> None:
    q = Q.model_copy(update={"facts": [Fact(fact_id="f1", chunk_ids=["e1"]), Fact(fact_id="f2", chunk_ids=["e2", "e3"])]})
    m = retrieval_metrics(q, ["h1", "e2", "e3"])
    assert (m.e, m.recall, m.rr, m.precision) == (0, 0.5, 0.5, pytest.approx(2 / 3))
    # DCG 1/log2(3) + 1/log2(4) over the ideal 1 + 1/log2(3) + 1/log2(4)
    assert m.ndcg == pytest.approx((1 / math.log2(3) + 0.5) / (1 + 1 / math.log2(3) + 0.5))
    assert retrieval_metrics(q, ["e1", "e3"]).e == 1


def test_transitions_split_accuracy_change() -> None:  # (2.9)
    before = {"g": (0, 0), "l": (1, 1), "e_up_y_down": (0, 1), "y_up": (1, 0), "same": (1, 1), "y_up_no_e": (0, 0), "only_before": (1, 1)}
    after = {"g": (1, 1), "l": (1, 0), "e_up_y_down": (1, 0), "y_up": (1, 1), "same": (1, 1), "y_up_no_e": (0, 1)}
    n, g, l, r, change = transitions(before, after)
    assert (n, g, l, r) == (6, 1 / 6, 1 / 6, 1 / 6)
    assert change == pytest.approx(g - l + r)


def test_h1_contrast_uses_repeats_0_and_1() -> None:
    k5 = {"a": (1, 1), "b": (1, 1), "c": (0, 0)}
    k10 = {"a": (1, 0), "b": (1, 1), "c": (1, 1)}
    rep1 = {"a": (1, 1), "b": (1, 0), "c": (0, 0)}
    assert h1_contrast(k5, k10, dict(k5), rep1) == [1, -1, 0]
    with pytest.raises(ValueError, match="share one run_key"):
        h1_contrast(k5, k10, {**k5, "a": (1, 0)}, rep1)


def test_bootstrap_is_seeded_and_counts_nonpositive_means() -> None:
    assert bootstrap([1, 0, -1, 1], "t") == bootstrap([1, 0, -1, 1], "t")
    assert bootstrap([1] * 10, "t") == (1.0, 1.0, 2 / 2001)
    assert bootstrap([0] * 10, "t")[2] == 1.0


def test_holm_bounds_while_h2_and_h3_are_missing() -> None:
    assert significant(0.01) is True  # 4 · 0.01 < 0.05
    assert significant(0.02) is None
    assert significant(0.05) is False
    assert verdict(None, True) == "pending: Holm family incomplete, refutation met"
    assert verdict(True, True) == "conflict: both criteria met"


def _class(qid: str, cls: str, generator: str = "A", y_gold: int = 1) -> ClassRow:
    return ClassRow(qid, generator, 0, int(cls in ("OK", "OK_MASKED")), 0, y_gold, 1, 1, cls, "", ())


def test_h4_counts_failures_not_all_pairs() -> None:
    rows = [_class(f"r{i}", "RET") for i in range(39)] + [_class(f"g{i}", "GEN") for i in range(4)]
    rows += [_class(f"o{i}", "OK") for i in range(56)] + [_class("m", "OK_MASKED")]
    [(v, p_adj, status)] = decide([h4(rows, "A")])
    assert (v.n, v.estimate, p_adj, status) == (43, 39 / 43, None, "confirmed")
    assert decide([h4([_class("r", "RET")] + [_class(f"g{i}", "GEN") for i in range(9)], "A")])[0][2] == "refuted"


def test_h5_equivalence_and_same_c_gold() -> None:
    qids = [f"q{i:03d}" for i in range(100)]
    classes = [_class(q, "OK") for q in qids] + [_class(q, "OK", "B", y_gold=int(i >= 2)) for i, q in enumerate(qids)]
    rows = [{"item": f"{e}/gold/{q}/{g}/0", "exp": e, "condition": "gold", "qid": q, "model": "m", "chunk_ids": ["e1"]} for q in qids for e, g in (("E4", "A"), ("E5", "B"))]
    [(v, _, status)] = decide([h5(classes, rows)])
    assert (v.n, v.estimate, status) == (100, 0.02, "refuted")
    rows[-1] = {**rows[-1], "chunk_ids": ["e2"]}
    with pytest.raises(ValueError, match="C_gold differs"):
        h5(classes, rows)


def _cells(states: dict[str, dict[str, tuple[int, int]]]) -> dict[tuple[str, str], tuple[Retrieval, Score]]:
    """Cells from (e, y) per condition and qid."""
    return {
        (c, q): (Retrieval(e, float(e), 0.0, 0.0, 0.0), Score.CORRECT if y else Score.WRONG)
        for c, by_q in states.items()
        for q, (e, y) in by_q.items()
    }


def test_h2_contrasts_hard_and_random_noise_per_question() -> None:
    qids = [f"q{i}" for i in range(20)]
    cells = _cells({
        "noise_hard_5": {q: (1, int(i >= 6)) for i, q in enumerate(qids)},
        "noise_random_5": {q: (1, 1) for q in qids},
    })
    v = h2(cells, set(qids) - {"q0"})
    # 5 of the 19 base questions fail with hard noise only
    assert (v.n, v.estimate) == (19, pytest.approx(5 / 19))
    # A resample without a failure has probability (14/19)^19 ≈ 0.003, so 4p < 0.05 even under the bounds
    assert decide([v])[0][2] == "confirmed"


def test_h3_needs_the_dense_noise_loss_premise() -> None:
    qids = [f"q{i}" for i in range(40)]
    lossy = _cells({
        "n0_dense": {q: (1, 1) for q in qids},
        "n0_ce": {q: (1, 1) for q in qids},
        "n10_dense": {q: (int(i >= 20), int(i >= 20)) for i, q in enumerate(qids)},
        "n10_ce": {q: (1, int(i >= 4)) for i, q in enumerate(qids)},
    })
    v = h3(lossy, set(qids))
    # S = 0.5, T = min(0.10, 0.25), Δ_rr(10) = 0.9 - 0.5
    assert (v.premise, v.estimate) == (True, pytest.approx(0.4))
    assert "T = 0.100" in v.basis
    flat = _cells({k: {q: (1, 1) for q in qids} for k in ("n0_dense", "n0_ce", "n10_dense", "n10_ce")})
    assert decide([h3(flat, set(qids))])[0][2] == "undetermined: premise not met"


def test_decompose_splits_the_accuracy_change() -> None:  # (2.6)-(2.8)
    pairs = [(1, 1, 1, 1), (0, 0, 1, 1), (0, 1, 1, 0), (1, 0, 0, 0), (0, 0, 0, 1), (1, 1, 1, 1)]
    rank, comp = decompose(pairs)
    change = sum(p[3] - p[1] for p in pairs) / len(pairs)
    assert rank + comp == pytest.approx(change)
    # One context for both rankers at n = 0: no rank term, no change
    assert decompose([(1, 1, 1, 1), (1, 0, 1, 0)]) == (0.0, 0.0)


def test_conflicting_answer_with_the_multiplied_number_is_changed() -> None:
    row = {**_row("gold", 0, ""), "parsed": None}
    assert conflict_outcome({**row, "response": RIGHT}, Q) == "correct"
    # 24,631 million times 1.25
    assert conflict_outcome({**row, "response": "ANSWER: $30.8 billion"}, Q) == "changed"
    assert conflict_outcome({**row, "response": WRONG}, Q) == "other"


def test_full_holm_replaces_the_bounds() -> None:
    tests = [Verdict(h, "b", 10, 0.2, 0.1, 0.3, p, True, False) for h, p in (("H1", 0.01), ("H2", 0.04), ("H3", 0.03), ("H5", 0.02))]
    decided = decide(tests)
    assert [p_adj for _, p_adj, _ in decided] == pytest.approx([0.04, 0.06, 0.06, 0.06])
    assert [status for _, _, status in decided] == ["confirmed", "undetermined", "undetermined", "undetermined"]


def test_mde_inverts_connors_formula() -> None:  # design power: ψ = 0.25 and δ = 0.15 need n ≈ 85
    assert mde(85, 0.25) == pytest.approx(0.15, abs=1e-3)
    assert math.isnan(mde(3, 0.25))
    assert math.isnan(mde(100, 0.0))
    # The root 0.04 exceeds ψ = 0.02, and a paired difference never exceeds the discordant share
    assert math.isnan(mde(96, 0.02))


def test_pair_table_counts_discordant_pairs_and_adjusts_over_rows() -> None:
    ya = {f"q{i}": int(i < 8) for i in range(10)}
    yb = {f"q{i}": int(i < 2) for i in range(10)}
    [row, same] = pair_table([("E1", "a", "b", ya, yb), ("E1", "c", "d", ya, dict(ya))])
    assert row[:7] == ["E1", "a", "b", 10, 0.8, 0.2, pytest.approx(0.6)]
    assert (row[9], row[10], row[11]) == (6, 0, pytest.approx(2 * 0.5**6))
    assert row[12] == pytest.approx(min(1.0, 2 * row[11]))
    assert same[11] == 1.0 and math.isnan(same[13])


def test_share_table_has_wilson_rows_and_the_gap() -> None:  # (2.3), (2.4)
    rows = [_class(f"r{i}", "RET") for i in range(3)] + [_class(f"o{i}", "OK") for i in range(7)]
    table = {r[2]: r for r in share_table(rows, "A", "all pairs")}
    assert table["p_RET"][3:6] == [3, 10, 0.3]
    assert table["1-acc_ret"][5] == pytest.approx(table["p_RET"][5] + table["p_CTX"][5] + table["p_GEN"][5])
    assert table["acc_gold-acc_ret"][5] == pytest.approx(0.3)
    assert table["acc_gold-acc_ret"][8] == "bootstrap"


def test_defects_fed_as_c_ret_get_the_expected_class() -> None:
    classes = [_class("q1", "OK")]
    defects = _cells({"missing": {"q1": (0, 0)}, "noise_hard_5": {"q1": (1, 0)}, "conflicting": {"q1": (1, 1)}})
    assert consistency_table(defects, classes) == [
        ["conflicting", "OK", 1, True],
        ["missing", "RET", 1, True],
        ["noise_hard_5", "CTX", 1, True],
    ]


def _e3_row(condition: str, chunk_ids: list[str]) -> dict:
    return {"item": f"E3/{condition}/q1/A/0", "exp": "E3", "condition": condition, "qid": "q1", "generator": "A", "chunk_ids": chunk_ids}


def test_priority_table_splits_top_m_by_distractor_source() -> None:
    q = Q.model_copy(update={"hard_negative_ids": ["p1", "p2", "r1", "r2"]})
    rows = [_e3_row("n3_dense", ["p1", "p2", "r1"]), _e3_row("n3_ce", ["e1", "p1", "r1"])]
    latest = {r["item"]: r for r in rows}
    table = priority_table(latest, {"q1": q}, {"q1": 2}, {"q1"})
    # n = 3 takes p1, p2 (priority 1) and r1 (reserve). Dense loses e1, so its distractors count in e0_dense.
    assert [r[:9] for r in table] == [[3, "priority 1", 1, 2, 2, 1, 1.0, 0.5, -0.5], [3, "reserve", 1, 1, 1, 1, 1.0, 1.0, 0.0]]
    assert [r[11:] for r in table] == [[2, 0], [1, 0]]
    latest["E3/n3_ce/q1/A/0"] = _e3_row("n3_ce", ["e1", "p1", "r2"])
    with pytest.raises(ValueError, match="outside the evidence"):
        priority_table(latest, {"q1": q}, {"q1": 2}, {"q1"})
