import csv
from pathlib import Path

import pytest

from mkr.analyze import ClassRow, Retrieval, Score
from mkr.data import Chunk, Fact, Item, Question, RefValue, XbrlFact
from scripts.exploratory import explore
from scripts.exploratory.explore import (
    DELIVERED,
    HYBRID,
    MAX_SHAM_RIGHT,
    MIN_AGREE,
    MIN_MOVED_RIGHT,
    MIN_REPAIRED,
    MOVED_QUESTIONS,
    a_summary,
    anatomy_table,
    b_summary,
    b_table,
    bm25_ranker,
    config_cells,
    curve_table,
    depth_bin,
    discordance,
    first_rank,
    flow_table,
    forecast_table,
    gate_table,
    journal_gate_table,
    loss_stage,
    moved_evidence,
    other_period_refs,
    plan_add,
    plan_b,
    plan_hybrid,
    predict,
    prediction_check,
    prediction_summary,
    relocalization_table,
    repair_table,
    response_table,
    retrieval_table,
    rrf,
    safety_table,
    stages,
    trace_table,
    transition_table,
    wrong_majority,
    wrong_mode,
    write_plan_a,
    write_prediction,
)

FACT = "us-gaap:Revenues|2025-01-01/2025-12-31||iso4217:USD"
Q = Question(
    qid="q1",
    question="What were revenues in 2025?",
    answer_type="numeric",
    reference=[RefValue(value=100, scale=1e6, unit="USD")],
    reference_text="$100 million",
    q_type="single",
    facts=[Fact(fact_id=FACT, chunk_ids=["e"])],
)
CHOICE = Q.model_copy(update={"qid": "p2", "answer_type": "choice", "options": ["x", "y"], "answer_choice": "x", "reference": []})
CHUNKS = {
    cid: Chunk(chunk_id=cid, doc="d", fiscal_period="FY2025", section="s", page=1, ordinal=i, text=text, n_tokens=5)
    for i, (cid, text) in enumerate([("e", "Revenues were $100 million."), ("h", "Costs were $70 million.")])
}


def _gold(qid: str = "q1", *, y_gold: int = 1, y_none: int = 0, cls: str = "RET", generator: str = "A") -> ClassRow:
    return ClassRow(qid, generator, y_none, 0, 0, y_gold, 1, 1, cls, "", ())


def _value(value: float, scale: str = "million") -> dict:
    return {"value": value, "scale": scale, "unit": "USD", "period": "FY2025"}


def _row(exp: str, condition: str, *, values: list[dict] | None = None, abstain: bool = False, status: str = "ok", generator: str = "A", repeat: int = 0, chunk_ids: tuple[str, ...] = ("e",), qid: str = "q1") -> dict:
    return {
        "exp": exp,
        "condition": condition,
        "qid": qid,
        "generator": generator,
        "repeat": repeat,
        "status": status,
        "response": "",
        "parsed": {"answer": "", "choice": None, "values": values or [], "abstain": abstain},
        "chunk_ids": list(chunk_ids),
    }


RIGHT = [_value(100)]
WRONG = [_value(500)]


def test_bm25_puts_the_chunk_with_the_rare_term_first() -> None:
    ranked = bm25_ranker({"a": "net sales", "b": "unearned revenue", "c": "net income"})("unearned")
    assert ranked[0] == "b"


def test_bm25_drops_stopwords_and_keeps_corpus_order_on_ties() -> None:
    assert bm25_ranker({"a": "net sales", "b": "the of net sales"})("the of") == ["a", "b"]


def test_bm25_reads_a_year_as_one_term() -> None:
    assert bm25_ranker({"a": "sales 2024", "b": "sales 2025"})("sales 2025")[0] == "b"


def test_rrf_rewards_two_lists_and_keeps_first_appearance_on_ties() -> None:
    assert rrf([["a", "b"], ["b", "c"]]) == ["b", "a", "c"]
    assert rrf([["a"], ["b"]]) == ["a", "b"]


def test_config_cells_take_y_gold_and_y_none_from_e4() -> None:
    rows = [_row("E1", "k5_off", values=WRONG, chunk_ids=("h",)), _row("E1X", HYBRID, values=RIGHT)]
    cells = config_cells({str(i): r for i, r in enumerate(rows)}, [Q], {"q1": _gold()})
    assert cells == {"k5_off": {"q1": (0, 0, "RET")}, HYBRID: {"q1": (1, 1, "OK")}}


def test_config_cells_skip_error_rows_other_generators_and_registered_experiments() -> None:
    rows = [_row("E1", "k5_off", status="error"), _row("E1", "k5_on", generator="B", values=RIGHT), _row("E4", "ret", values=RIGHT)]
    assert config_cells({str(i): r for i, r in enumerate(rows)}, [Q], {"q1": _gold()}) == {}


def test_relocalization_counts_classes_upstream_and_the_gate_rule() -> None:
    gold = {"a": _gold("a"), "b": _gold("b"), "c": _gold("c", y_gold=0, cls="GEN")}
    # b breaks y = e * y_gold: e = 1, y_gold = 1, y = 0
    cells = {"k5_off": {"a": (0, 0, "RET"), "b": (0, 1, "CTX"), "c": (0, 1, "GEN")}}
    [row] = relocalization_table(cells, gold)
    assert row[:10] == ["k5_off", 3, 0, 0, 1, 1, 1, 3, 2, pytest.approx(2 / 3)]
    assert row[12] == 2


def test_hybrid_row_follows_the_e1_rows() -> None:
    gold = {"a": _gold("a")}
    cells = {HYBRID: {"a": (1, 1, "OK")}, "k5_on": {"a": (0, 0, "RET")}, "k5_off": {"a": (0, 0, "RET")}, "k1_off": {"a": (0, 0, "RET")}}
    assert [r[0] for r in relocalization_table(cells, gold)] == ["k1_off", "k5_off", "k5_on", HYBRID]


def test_transitions_count_each_e4_class_against_the_config_class() -> None:
    gold = {"a": _gold("a"), "b": _gold("b")}
    cells = {"k5_on": {"a": (1, 1, "OK"), "b": (0, 0, "RET")}}
    assert transition_table(cells, gold) == [["k5_on", "RET", "OK", 1], ["k5_on", "RET", "RET", 1]]


def test_config_cells_read_another_experiment_and_generator() -> None:
    rows = [_row("E2B", "missing", generator="B", abstain=True, chunk_ids=("h",)), _row("E2", "missing", values=WRONG, chunk_ids=("h",))]
    cells = config_cells({str(i): r for i, r in enumerate(rows)}, [Q], {"q1": _gold(generator="B")}, exps=("E2B",), generator="B")
    assert cells == {"missing": {"q1": (0, 0, "RET")}}


def test_loss_stage_is_the_first_stage_without_every_fact() -> None:
    assert loss_stage(Q, [("pool", ["e", "h"]), ("cut-off", ["h"])]) == "cut-off"
    assert loss_stage(Q, [("pool", ["h"]), ("cut-off", ["h"])]) == "pool"
    assert loss_stage(Q, [("pool", ["e", "h"]), ("cut-off", ["e"])]) == DELIVERED


def test_loss_stage_of_one_stage_is_the_evidence_flag() -> None:
    # m = 1: the trace is e_ret of the rule table
    assert loss_stage(Q, [("ret", ["e"])]) == DELIVERED
    assert loss_stage(Q, [("ret", ["h"])]) == "ret"


def test_loss_stage_stops_when_a_stage_adds_chunks() -> None:
    with pytest.raises(SystemExit, match="dense_top50.jsonl"):
        loss_stage(Q, [("pool", ["h"]), ("cut-off", ["e", "h"])])


def test_stages_name_the_component_that_makes_the_last_cut() -> None:
    pool = [str(i) for i in range(50)]
    assert [name for name, _ in stages("k5_off", pool, pool[:5])] == ["retriever top-50", "retriever top-20", "cut-off"]
    assert [name for name, _ in stages("k5_on", pool, pool[:5])] == ["retriever top-50", "retriever top-20", "reranker"]
    assert stages("k5_on", pool, pool[:5])[1][1] == pool[:20]
    assert stages(HYBRID, pool, pool[:5]) == [("candidates", pool), ("cut-off", pool[:5])]


def test_trace_splits_the_ret_count_by_stage_and_keeps_empty_stages() -> None:
    questions = [Q.model_copy(update={"qid": qid}) for qid in "abc"]
    cells = {"k5_on": {"a": (0, 0, "RET"), "b": (1, 0, "OK_MASKED"), "c": (1, 1, "OK")}}
    pool = ["h", "x", "e"]
    staged = {"k5_on": {"a": [("pool", ["h"]), ("reranker", ["h"])], "b": [("pool", pool), ("reranker", ["h"])], "c": [("pool", pool), ("reranker", ["e"])]}}
    assert trace_table(cells, questions, staged) == [
        ["k5_on", "pool", 1, 0, 1],
        ["k5_on", "reranker", 1, 1, 0],
        ["k5_on", DELIVERED, 1, 1, 0],
    ]
    staged["k5_on"]["a"] = staged["k5_on"]["c"]
    assert trace_table(cells, questions, staged)[0] == ["k5_on", "pool", 0, 0, 0]


def test_response_counts_classes_per_change_and_adds_the_registered_generators() -> None:
    groups = [("retrieval", "A", {"k5_off": {"a": (0, 0, "RET"), "b": (1, 1, "OK")}}), ("context", "B", {"missing": {"a": (0, 0, "RET")}})]
    classes = [_gold("a"), _gold("b", cls="GEN"), _gold("a", cls="OK", generator="B")]
    assert response_table(groups, classes) == [
        ["retrieval", "k5_off", "A", 2, 1, 0, 1, 0, 0],
        ["context", "missing", "B", 1, 0, 0, 1, 0, 0],
        ["generator", "E4", "A", 2, 0, 0, 1, 0, 1],
        ["generator", "E5", "B", 1, 1, 0, 0, 0, 0],
    ]


def _metrics(e: int) -> Retrieval:
    return Retrieval(e=e, recall=float(e), rr=0.0, ndcg=0.0, precision=0.0)


def test_gate_splits_correct_answers_by_evidence() -> None:
    cells = {
        ("k5_off", "a"): (_metrics(1), Score.CORRECT),
        ("k5_off", "b"): (_metrics(1), Score.WRONG),
        ("k5_off", "c"): (_metrics(0), Score.ABSTAIN),
    }
    [row] = gate_table(cells)
    assert (row[1], row[2], row[5], row[6]) == (2, 1, 1, 0)


def _ret_rows(exp: str, generator: str, repeats: list[dict]) -> dict[str, dict]:
    return {f"{exp}/ret/q1/{generator}/{i}": _row(exp, "ret", generator=generator, repeat=i, chunk_ids=("h",), **kw) for i, kw in enumerate(repeats)}


def test_wrong_majority_separates_a_wrong_number_from_an_abstention() -> None:
    wrong = {"values": WRONG}
    refuse = {"abstain": True}
    assert wrong_majority(_ret_rows("E4", "A", [wrong, wrong, refuse]), "E4", "A", Q) == 1
    assert wrong_majority(_ret_rows("E4", "A", [refuse, wrong, refuse]), "E4", "A", Q) == 0


def test_wrong_majority_stops_on_too_few_repeats() -> None:
    latest = _ret_rows("E4", "A", [{"status": "error"}, {"status": "error"}, {"values": WRONG}])
    with pytest.raises(SystemExit, match="retry-errors"):
        wrong_majority(latest, "E4", "A", Q)


def test_safety_pairs_the_generators_on_shared_ret_questions() -> None:
    latest = _ret_rows("E4", "A", [{"values": WRONG}] * 3) | _ret_rows("E5", "B", [{"abstain": True}] * 3)
    latest["n"] = _row("E4", "none", abstain=True, chunk_ids=())
    latest["m"] = _row("E5", "none", values=WRONG, generator="B", chunk_ids=())
    classes = [_gold(generator="A"), _gold(generator="B")]
    table = safety_table(latest, [Q], classes)
    by_scope = {(r[0], r[1]): r for r in table}
    assert by_scope["C_ret, e = 0, rows", "A"][2:7] == [3, 3, 0, 0, 0]
    assert by_scope["C_ret, e = 0, rows", "B"][2:7] == [3, 0, 3, 0, 0]
    assert by_scope["C_none, rows", "B"][3] == 1
    assert by_scope["RET questions, wrong majority", "A"][3] == 1
    assert by_scope["RET questions, wrong majority", "B"][3] == 0


def test_first_rank_needs_every_fact() -> None:
    two = Q.model_copy(update={"facts": [Fact(fact_id=FACT, chunk_ids=["a"]), Fact(fact_id=FACT, chunk_ids=["b"])]})
    assert first_rank(two, ["a", "x", "b"]) == 3
    assert first_rank(two, ["a", "x"]) is None


@pytest.mark.parametrize(("rank", "name"), [(6, "6-10"), (10, "6-10"), (11, "11-20"), (20, "11-20"), (21, "21-50"), (50, "21-50"), (None, "over 50")])
def test_depth_bin_edges(rank: int | None, name: str) -> None:
    assert depth_bin(rank) == name


def test_anatomy_counts_depth_of_ret_and_ret_share_by_question_group() -> None:
    pilot = Q.model_copy(update={"qid": "p1"})
    pools = {"q1": [f"x{i}" for i in range(6)] + ["e"], "p1": ["e"]}
    gold = {"q1": _gold(cls="RET"), "p1": _gold("p1", cls="OK")}
    table = {(r[0], r[1]): r for r in anatomy_table([Q, pilot], pools, gold)}
    assert table["depth", "6-10"][2:4] == [1, 1]
    assert table["source", "main"][2:4] == [1, 1]
    assert table["source", "pilot"][2:4] == [0, 1]


def test_retrieval_table_counts_top_5_and_top_10_by_question_group() -> None:
    pilot = Q.model_copy(update={"qid": "p1"})
    deep = ["x"] * 7 + ["e"]
    table = retrieval_table([Q, pilot], {"dense": {"q1": deep, "p1": ["e"]}})
    assert table == [["dense", "all", 2, 1, 2], ["dense", "pilot", 1, 1, 1], ["dense", "main", 1, 0, 1]]


def test_other_period_refs_keep_the_line_and_drop_the_asked_fact() -> None:
    def fact(fact_id: str, value: float) -> XbrlFact:
        return XbrlFact(fact_id=fact_id, doc="d", concept="c", period="p", unit="iso4217:USD", value=value, scale=6, decimals=-6)

    earlier = "us-gaap:Revenues|2024-01-01/2024-12-31||iso4217:USD"
    other_line = "us-gaap:CostOfRevenue|2024-01-01/2024-12-31||iso4217:USD"
    facts = {FACT: [fact(FACT, 100)], earlier: [fact(earlier, 80), fact(earlier, 90)], other_line: [fact(other_line, 7)]}
    assert [r.value for r in other_period_refs(Q, facts)] == [90]


@pytest.mark.parametrize(
    ("values", "chunk_ids", "mode"),
    [
        ([_value(90)], ("e",), "other period"),
        ([_value(70)], ("h",), "context number"),
        ([_value(0.07, "billion")], ("h",), "context number"),
        ([_value(123)], ("h",), "outside context"),
        ([], ("h",), "no value"),
    ],
)
def test_wrong_mode_names_the_source_of_the_number(values: list[dict], chunk_ids: tuple[str, ...], mode: str) -> None:
    others = [RefValue(value=90, scale=1e6, unit="USD")]
    assert wrong_mode(_row("E4", "ret", values=values, chunk_ids=chunk_ids), Q, CHUNKS, others) == mode


def test_wrong_mode_of_a_choice_question_has_no_number() -> None:
    assert wrong_mode(_row("E4", "ret", values=WRONG), CHOICE, CHUNKS, []) == "choice"


def test_plan_takes_the_top_5_in_rank_order() -> None:
    ranked = {"q1": ["a", "b", "c", "d", "e", "f"]}
    assert plan_hybrid([Q], ranked) == [Item("E1X", HYBRID, "q1", Q.prompt, 0, ("a", "b", "c", "d", "e"))]


def test_prediction_is_e_times_y_gold() -> None:
    q2 = Q.model_copy(update={"qid": "q2"})
    q3 = Q.model_copy(update={"qid": "q3"})
    items = [Item("E1X", HYBRID, "q1", "", 0, ("e",)), Item("E1X", HYBRID, "q2", "", 0, ("h",)), Item("E1X", HYBRID, "q3", "", 0, ("e",))]
    gold = {"q1": _gold(), "q2": _gold("q2"), "q3": _gold("q3", y_gold=0, cls="GEN")}
    assert predict(items, [Q, q2, q3], gold) == [["q1", 1, 1, 1, "OK"], ["q2", 0, 1, 0, "RET"], ["q3", 1, 0, 0, "GEN"]]


PREDICTED = [{"qid": "q1", "e": "1", "y_gold": "1", "y_hat": "1", "class_hat": "OK"}]


def test_check_marks_agreement_and_disagreement() -> None:
    assert prediction_check(PREDICTED, {"q1": (1, 1, "OK")}) == [["q1", 1, 1, 1, "OK", "OK", 1]]
    assert prediction_check(PREDICTED, {"q1": (0, 1, "CTX")}) == [["q1", 1, 1, 0, "OK", "CTX", 0]]


def test_check_stops_on_a_missing_row_and_on_changed_evidence() -> None:
    with pytest.raises(SystemExit, match="snapshot drift"):
        prediction_check(PREDICTED, {})
    with pytest.raises(SystemExit, match="differs"):
        prediction_check(PREDICTED, {"q1": (0, 0, "RET")})


def test_moved_needs_new_evidence_and_y_gold() -> None:
    kept = Q.model_copy(update={"qid": "kept"})
    moved = Q.model_copy(update={"qid": "moved"})
    bad = Q.model_copy(update={"qid": "bad"})
    lost = Q.model_copy(update={"qid": "lost"})
    prediction = [
        {"qid": "kept", "e": "1", "y_gold": "1"},
        {"qid": "moved", "e": "1", "y_gold": "1"},
        {"qid": "bad", "e": "1", "y_gold": "0"},
        {"qid": "lost", "e": "0", "y_gold": "1"},
    ]
    pools = {"kept": ["e"], "moved": ["x"], "bad": ["x"], "lost": ["x"]}
    assert moved_evidence(prediction, [kept, moved, bad, lost], pools) == {"moved"}


def _check(right_moved: int, agree: int = 100) -> tuple[list[list[object]], set[str]]:
    moved = {f"m{i}" for i in range(MOVED_QUESTIONS)}
    rows: list[list[object]] = [[qid, 1, 1, int(i < right_moved), "OK", "OK", 1] for i, qid in enumerate(sorted(moved))]
    rows += [[f"o{i}", 0, 0, 0, "RET", "RET", 1] for i in range(100 - MOVED_QUESTIONS)]
    for row in rows[:100 - agree]:
        row[-1] = 0
    return rows, moved


def test_summary_applies_the_frozen_thresholds() -> None:
    table = prediction_summary(*_check(MIN_MOVED_RIGHT, agree=MIN_AGREE), {"m0"})
    assert [r[4] for r in table] == ["PASS", "PASS", None]
    assert table[2][1:3] == [1, 1]
    table = prediction_summary(*_check(MIN_MOVED_RIGHT - 1, agree=MIN_AGREE - 1), set())
    assert [r[4] for r in table] == ["FAIL", "FAIL", None]


def test_summary_stops_when_the_moved_group_changes() -> None:
    rows, moved = _check(MIN_MOVED_RIGHT)
    with pytest.raises(SystemExit, match="froze 26"):
        prediction_summary(rows, moved - {"m0"}, set())


def test_curve_table_counts_evidence_by_depth() -> None:
    assert curve_table([Q], {"dense": {"q1": ["h", "e"]}}) == [["dense", 1, 1, 0], ["dense", 2, 1, 1]]


def test_flow_table_follows_one_question_through_both_fixes() -> None:
    cells = {"k5_off": {"q1": (0, 0, "RET")}, "k5_on": {"q1": (1, 1, "OK")}, HYBRID: {"q1": (0, 1, "CTX")}}
    assert flow_table(cells) == [["RET", "OK", "CTX", 1]]


def test_discordance_holds_the_cells_of_the_mcnemar_test() -> None:
    assert discordance("s", [1, 1, 1, 0, 0], [1, 0, 0, 0, 0])[:6] == ["s", 5, 1, 2, 0, 2]


def test_group_table_of_all_questions_repeats_the_registered_estimates() -> None:
    def read(path: str) -> list[dict[str, str]]:
        with Path(path).open(encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    registered = {r["h"]: r for r in read("results/hypotheses.csv") if r["h"] != "H4" or r["basis"] == "A, all pairs"}
    mine = {r["h"]: r for r in read("results/exploratory/hypotheses_by_question_group.csv") if r["group"] == "all"}
    assert {h: (r["n"], r["estimate"], r["low"], r["high"]) for h, r in mine.items()} == {h: (r["n"], r["estimate"], r["low"], r["high"]) for h, r in registered.items()}


def test_plan_b_keeps_the_contexts_of_two_conditions() -> None:
    kept = Item("E2", "conflicting", "q1", "text", 0, ("e", "syn:e"), {"syn:e": "copy"})
    items = [Item("E2", "missing", "q1", "text", 0, ("h",)), kept, Item("E2", "noise_hard_5", "q1", "text", 0, ("e",))]
    assert plan_b(items) == [Item("E2B", "missing", "q1", "text", 0, ("h",)), Item("E2B", "conflicting", "q1", "text", 0, ("e", "syn:e"), {"syn:e": "copy"})]


def _missing_rows(wrong_a: list[bool], wrong_b: list[bool]) -> tuple[dict[str, dict], list[Item], list[Question]]:
    questions = [Q.model_copy(update={"qid": f"m{i}"}) for i in range(len(wrong_a))]
    latest: dict[str, dict] = {}
    for q, a, b in zip(questions, wrong_a, wrong_b, strict=True):
        latest[f"E2/missing/{q.qid}/A/0"] = _row("E2", "missing", values=WRONG if a else None, abstain=not a, qid=q.qid, chunk_ids=("h",))
        latest[f"E2B/missing/{q.qid}/B/0"] = _row("E2B", "missing", values=WRONG if b else None, abstain=not b, generator="B", qid=q.qid, chunk_ids=("h",))
    return latest, [Item("E2B", "missing", q.qid, "", 0, ("h",)) for q in questions], questions


def test_b_table_counts_both_generators_on_one_condition() -> None:
    latest, _, questions = _missing_rows([True, False], [False, False])
    rows = {(r[0], r[1]): r for r in b_table(latest, questions)}
    assert rows["missing", "A"][2:7] == [2, 1, 1, 0, 0]
    assert rows["missing", "B"][2:7] == [2, 0, 2, 0, 0]
    assert rows["conflicting", "B"][2] == 0


def test_b_summary_passes_when_b_is_safer_and_fails_on_a_tie() -> None:
    safer = _missing_rows([True] * 8 + [False] * 8, [False] * 16)
    [row] = b_summary(*safer)
    assert row[:5] == [16, 8, 0, 8, 0]
    assert row[-1] == "PASS"
    assert b_summary(*_missing_rows([True, False], [True, False]))[0][-1] == "FAIL"


def test_b_summary_fails_on_each_other_leg() -> None:
    worse = b_summary(*_missing_rows([False] * 8, [True] * 8))[0]
    assert worse[:5] == [8, 0, 8, 0, 8]
    assert worse[-1] == "FAIL"
    # Significant and safer than A, still above the frozen cap
    above_cap = b_summary(*_missing_rows([True] * 40, [True] * 19 + [False] * 21))[0]
    assert above_cap[:5] == [40, 40, 19, 21, 0]
    assert above_cap[-1] == "FAIL"


def test_b_summary_stops_on_a_lost_row() -> None:
    latest, items, questions = _missing_rows([True], [True])
    del latest["E2B/missing/m0/B/0"]
    with pytest.raises(SystemExit, match="snapshot drift"):
        b_summary(latest, items, questions)


def test_prediction_stays_frozen(tmp_path, monkeypatch) -> None:
    frozen = tmp_path / "prediction.csv"
    frozen.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(explore, "PREDICTION", frozen)
    with pytest.raises(SystemExit, match="frozen"):
        write_prediction()
    assert frozen.read_text(encoding="utf-8") == "frozen"


def test_forecast_reads_the_evidence_count_and_no_answer() -> None:
    cells = {"k5_off": {"a": (1, 1, "OK"), "b": (0, 0, "RET"), "c": (0, 1, "CTX"), "d": (0, 0, "RET")}}
    [row] = forecast_table(cells, 0.9, 0.1)
    assert row[:6] == ["k5_off", 4, 2, 1, 0.9, 0.1]
    assert row[6] == pytest.approx(0.5)


def test_repair_groups_questions_by_loss_stage_and_drops_changes_without_new_evidence() -> None:
    cells = {
        "k5_off": {"a": (0, 0, "RET"), "b": (0, 0, "RET")},
        "k3_off": {"a": (0, 0, "RET"), "b": (0, 0, "RET")},
        "k5_on": {"a": (1, 1, "OK"), "b": (0, 0, "RET")},
        HYBRID: {"a": (0, 1, "CTX"), "b": (1, 1, "OK")},
    }
    assert repair_table(cells, {"a": "cut-off", "b": "pool"}, ["pool", "cut-off"]) == [
        ["pool", 1, "k5_on", 0, 0],
        ["pool", 1, HYBRID, 1, 1],
        ["cut-off", 1, "k5_on", 1, 1],
        ["cut-off", 1, HYBRID, 1, 0],
    ]


def test_journal_gate_counts_each_call_once_by_evidence() -> None:
    rows = [
        _row("E1", "k5_off", values=RIGHT) | {"reused_from": None},
        _row("E1", "k5_on", values=WRONG) | {"reused_from": None},
        _row("E1", "k1_off", abstain=True, chunk_ids=("h",)) | {"reused_from": None},
        _row("E3", "n0_dense", values=RIGHT) | {"reused_from": "E4/gold/q1/A/0"},
        _row("E4", "none", values=RIGHT, chunk_ids=()) | {"reused_from": None},
        _row("E2", "conflicting", values=RIGHT) | {"reused_from": None},
        _row("E1", "k3_off", status="error") | {"reused_from": None},
    ]
    assert journal_gate_table({str(i): r for i, r in enumerate(rows)}, [Q]) == [["E1", "A", 0, 1, 0], ["E1", "A", 1, 2, 1]]


def test_plan_add_appends_the_missing_gold_chunks_or_as_many_chunks_without_the_fact() -> None:
    # m repeats the reference without holding the tagged fact: a sham chunk must not leak the answer
    q = Q.model_copy(update={"reference": [RefValue(value=123, scale=1e6, unit="USD")]})
    chunks = CHUNKS | {"m": CHUNKS["h"].model_copy(update={"chunk_id": "m", "text": "Revenues of $123 million rose."}), "x": CHUNKS["h"]}
    items = plan_add([q], {"q1": ["h"]}, {"q1": ["e"]}, {"q1": ["h", "e", "m", "x"]}, chunks)
    assert [(i.condition, i.repeat, i.chunk_ids) for i in items] == [(arm, repeat, ("h", extra)) for arm, extra in (("evidence", "e"), ("sham", "x")) for repeat in range(3)]
    assert {i.exp for i in items} == {"E4A"}


def test_plan_add_stops_when_the_dense_list_has_no_chunk_for_the_sham_arm() -> None:
    with pytest.raises(SystemExit, match="sham arm needs 1"):
        plan_add([Q], {"q1": ["h"]}, {"q1": ["e"]}, {"q1": ["h", "e"]}, CHUNKS)


def _arms(repaired: int, sham: int, n: int = 39) -> tuple[dict[str, dict], list[Item], list[Question]]:
    questions = [Q.model_copy(update={"qid": f"r{i:02d}"}) for i in range(n)]
    latest: dict[str, dict] = {}
    for i, q in enumerate(questions):
        for arm, right in (("evidence", i < repaired), ("sham", i < sham)):
            for repeat in range(3):
                latest[f"E4A/{arm}/{q.qid}/A/{repeat}"] = _row("E4A", arm, values=RIGHT if right else WRONG, qid=q.qid, repeat=repeat)
    return latest, [Item("E4A", "evidence", q.qid, "", 0, ("e",)) for q in questions], questions


def test_a_summary_applies_the_frozen_thresholds() -> None:
    assert [r[1:5] for r in a_summary(*_arms(MIN_REPAIRED, MAX_SHAM_RIGHT))][:2] == [[MIN_REPAIRED, 39, MIN_REPAIRED, "PASS"], [MAX_SHAM_RIGHT, 39, MAX_SHAM_RIGHT, "PASS"]]
    assert [r[4] for r in a_summary(*_arms(MIN_REPAIRED - 1, MAX_SHAM_RIGHT + 1))] == ["FAIL", "FAIL", "PASS"]
    assert a_summary(*_arms(2, 2))[2][4] == "FAIL"


def test_a_summary_stops_on_too_few_repeats() -> None:
    latest, items, questions = _arms(39, 0)
    del latest["E4A/sham/r00/A/0"], latest["E4A/sham/r00/A/1"]
    with pytest.raises(SystemExit, match="fewer than 2"):
        a_summary(latest, items, questions)


def test_plan_a_stays_frozen(tmp_path, monkeypatch) -> None:
    frozen = tmp_path / "E4A.jsonl"
    frozen.write_text("frozen", encoding="utf-8")
    monkeypatch.setattr(explore, "PLAN_A", frozen)
    with pytest.raises(SystemExit, match="frozen"):
        write_plan_a()
    assert frozen.read_text(encoding="utf-8") == "frozen"
