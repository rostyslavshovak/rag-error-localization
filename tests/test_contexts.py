from pathlib import Path

import pytest

from mkr.analyze import Vote, classify
from mkr.contexts import doc_order, gold_ids, plan_e2, plan_e3, plan_e4, rank
from mkr.data import Chunk, Fact, FactRef, Question, RefValue, XbrlFact, distractor_priority, has_evidence, load_pools, mine_hard_negatives, perturb


def _chunk(cid: str, text: str, *, ordinal: int, period: str = "FY2023", section: str = "Note: SEGMENT", tokens: int = 100) -> Chunk:
    return Chunk(chunk_id=cid, doc=f"AMZN-10K-{period[2:]}", fiscal_period=period, section=section, page=1,
                 ordinal=ordinal, text=text, n_tokens=tokens)


BY_ID = {
    c.chunk_id: c
    for c in [
        _chunk("e1", "AWS operating income was $24,631 million.", ordinal=5),
        _chunk("e1dup", "Segment table. AWS 24,631", ordinal=9),
        _chunk("e2", "North America operating income was $14,877 million.", ordinal=2),
        *[_chunk(f"h{i}", f"Prior year text number {i}.", ordinal=20 + i, period="FY2022") for i in range(12)],
        *[_chunk(f"r{i}", f"Random filler {i}.", ordinal=40 + i, section="Item 1") for i in range(8)],
        _chunk("leak", "AWS reported 24,631 in the table.", ordinal=60, period="FY2022"),
    ]
}
REFS = [RefValue(value=24631, scale=1e6, unit="USD", period="FY2023")]
# fact_id -> reference and tagged chunks, as data.fact_refs builds them from facts.jsonl
FACT_REFS = {fid: FactRef(ref, frozenset()) for fid, ref in {
    "f1": REFS[0], "f2": RefValue(value=14877, scale=1e6, unit="USD"), "f23": REFS[0],
    "f25": RefValue(value=39834, scale=1e6, unit="USD", period="FY2025")}.items()}


def _question(**overrides) -> Question:
    fields = {
        "qid": "q1",
        "question": "What was AWS operating income in 2023?",
        "answer_type": "numeric",
        "reference": REFS,
        "reference_text": "$24.6 billion",
        "q_type": "single",
        "facts": [Fact(fact_id="f1", chunk_ids=["e1dup", "e1"])],
        "hard_negative_ids": [f"h{i}" for i in range(10)],
    }
    return Question(**(fields | overrides))


def test_gold_takes_the_earliest_chunk_per_fact_in_document_order() -> None:
    q = _question(facts=[Fact(fact_id="f1", chunk_ids=["e1dup", "e1"]), Fact(fact_id="f2", chunk_ids=["e2"])])
    assert gold_ids(q, BY_ID, FACT_REFS) == ["e2", "e1"]


# A 10-K shows 3 years: the FY2025 table holds the 2023 and the 2025 fact.
LATER = BY_ID | {
    c.chunk_id: c
    for c in [
        _chunk("t25", "Segment table. AWS | 24,631 | 39,834", ordinal=7, period="FY2025"),
        _chunk("m23", "AWS operating income was $24.6 billion.", ordinal=3),
        _chunk("m25", "AWS operating income was $39.8 billion.", ordinal=4, period="FY2025"),
    ]
}


def test_gold_covers_a_comparison_with_one_chunk_of_the_latest_filing() -> None:
    q = _question(facts=[Fact(fact_id="f23", chunk_ids=["e1", "t25"]), Fact(fact_id="f25", chunk_ids=["t25"])])
    assert gold_ids(q, LATER, FACT_REFS) == ["t25"]
    assert gold_ids(_question(facts=[Fact(fact_id="f23", chunk_ids=["e1", "t25"])]), LATER, FACT_REFS) == ["t25"]


def test_gold_prefers_the_full_precision_table_over_a_rounded_mention() -> None:
    # p14: MD&A (Item 7) precedes the income statement (Item 8) and rounds 19,087 million to $19.1 billion
    tax = RefValue(value=19087, scale=1e6, unit="USD")
    by_id = BY_ID | {
        c.chunk_id: c
        for c in [
            _chunk("mdna", "Provision for income taxes of $9.3 billion and $19.1 billion in 2024 and 2025.", ordinal=3, period="FY2025"),
            _chunk("stmt", "Provision for income taxes | (9,265) | (19,087)", ordinal=8, period="FY2025"),
        ]
    }
    q = _question(reference=[tax], facts=[Fact(fact_id="tax", chunk_ids=["mdna", "stmt"])])
    # A tagged rounded mention (p14 374d6e7e) still loses to full precision
    assert gold_ids(q, by_id, {"tax": FactRef(tax, frozenset({"mdna"}))}) == ["stmt"]


def test_gold_prefers_the_tagged_table_over_an_untagged_table_of_the_same_filing() -> None:
    # p12: the MD&A table (Item 7) precedes the tagged segment note and shows the same full-precision numbers
    aws = RefValue(value=45606, scale=1e6, unit="USD")
    by_id = BY_ID | {
        c.chunk_id: c
        for c in [
            _chunk("mdna", "Operating Income: AWS | 39,834 | 45,606", ordinal=3, period="FY2025"),
            _chunk("note", "AWS Operating income | $24,631 | $39,834 | $45,606", ordinal=30, period="FY2025"),
        ]
    }
    q = _question(reference=[aws], facts=[Fact(fact_id="aws", chunk_ids=["mdna", "note"])])
    assert gold_ids(q, by_id, {"aws": FactRef(aws, frozenset())}) == ["mdna"]
    assert gold_ids(q, by_id, {"aws": FactRef(aws, frozenset({"note"}))}) == ["note"]


def test_incomplete_keeps_the_other_fact_through_another_chunk() -> None:
    facts = [Fact(fact_id="f23", chunk_ids=["t25", "m23"]), Fact(fact_id="f25", chunk_ids=["t25", "m25"])]
    q = _question(q_type="comparison", facts=facts)
    items, _ = plan_e2([q], LATER, FACT_REFS)
    [incomplete] = [i.chunk_ids for i in items if i.condition == "incomplete"]
    assert len(incomplete) == 1 and incomplete[0] in ("m23", "m25")
    assert sum(bool(set(incomplete) & set(f.chunk_ids)) for f in facts) == 1

    shared = _question(q_type="comparison", facts=[Fact(fact_id="f23", chunk_ids=["t25"]), Fact(fact_id="f25", chunk_ids=["t25"])])
    _, skipped = plan_e2([shared], LATER, FACT_REFS)
    assert {s["condition"] for s in skipped} >= {"incomplete"}


def test_evidence_flag_accepts_any_duplicate_chunk() -> None:
    q = _question()
    assert has_evidence(q, ["e1dup", "h0"])
    assert not has_evidence(q, ["h0", "h1"])


def test_e4_plan_has_three_repeats_and_one_closed_book_run() -> None:
    items = plan_e4([_question()], BY_ID, FACT_REFS, {"q1": ["h0", "e1", "h1"]}, k=2)
    counts = {c: sum(i.condition == c for i in items) for c in ("ret", "gold", "none")}
    assert counts == {"ret": 3, "gold": 3, "none": 1}
    assert {i.chunk_ids for i in items if i.condition == "gold"} == {("e1",)}
    assert {i.chunk_ids for i in items if i.condition == "ret"} == {("h0", "e1")}
    assert sum(i.condition == "none" for i in plan_e4([_question()], BY_ID, FACT_REFS, {"q1": []}, k=2, none_repeats=3)) == 3


def test_e2_positions_repeat_with_the_same_seed() -> None:
    first, _ = plan_e2([_question()], BY_ID, FACT_REFS, seed=7)
    second, _ = plan_e2([_question()], BY_ID, FACT_REFS, seed=7)
    other, _ = plan_e2([_question()], BY_ID, FACT_REFS, seed=8)
    assert [i.chunk_ids for i in first] == [i.chunk_ids for i in second]
    assert [i.chunk_ids for i in first] != [i.chunk_ids for i in other]


def test_e2_defects_have_the_specified_shape() -> None:
    items, _ = plan_e2([_question()], BY_ID, FACT_REFS)
    by_condition = {i.condition: i for i in items}
    assert not has_evidence(_question(), by_condition["missing"].chunk_ids)
    assert len(by_condition["noise_hard_5"].chunk_ids) == 6
    assert by_condition["position_1"].chunk_ids[0] == "e1"
    assert by_condition["position_6"].chunk_ids[5] == "e1"
    noise = set(by_condition["noise_random_5"].chunk_ids) - {"e1"}
    assert len(noise) == 5
    assert "leak" not in noise


def test_conflicting_copy_carries_the_scaled_value() -> None:
    items, _ = plan_e2([_question()], BY_ID, FACT_REFS)
    conflicting = next(i for i in items if i.condition == "conflicting")
    assert set(conflicting.chunk_ids) == {"e1", "syn:e1"}
    assert conflicting.synthetic["syn:e1"] == "AWS operating income was $30,789 million."


def test_conflicting_is_skipped_without_an_exact_value() -> None:
    q = _question(reference=[RefValue(value=99999, scale=1e6, unit="USD")])
    items, skipped = plan_e2([q], BY_ID, FACT_REFS)
    assert "conflicting" not in {i.condition for i in items}
    assert {"exp": "E2", "condition": "conflicting", "qid": "q1", "reason": "reference value not found in evidence text"} in skipped


def test_missing_defect_as_c_ret_classifies_as_ret() -> None:
    q = _question()
    missing = next(i for i in plan_e2([q], BY_ID, FACT_REFS)[0] if i.condition == "missing")
    row = classify("q1", "A", ret=Vote(0, 1), gold=Vote(1, 1), none=Vote(0, 1),
                   e_ret=has_evidence(q, missing.chunk_ids), pure_noise=False)
    assert row.cls == "RET"


AWS_OI = "us-gaap:OperatingIncomeLoss|{}|StatementBusinessSegmentsAxis=AWS|iso4217:USD"


def _fact(fact_id: str, chunk_ids: list[str]) -> XbrlFact:
    concept, period, _, unit = fact_id.split("|")
    return XbrlFact(fact_id=fact_id, doc="amzn-20231231", concept=concept, period=period, unit=unit, value=1.0,
                    scale=6, decimals=-6, chunk_ids=chunk_ids)


def test_hard_negative_mining_takes_the_same_line_item_of_another_period_first() -> None:
    by_id = BY_ID | {
        c.chunk_id: c
        for c in [
            _chunk("s21", "Segment table 2021. AWS | 18,532", ordinal=70, period="FY2022"),
            _chunk("s22", "Segment table 2022. AWS | 22,841", ordinal=71, period="FY2022"),
            _chunk("s22short", "AWS | 22,841", ordinal=72, period="FY2022", tokens=12),
            _chunk("tiny", "Item 7.", ordinal=73, tokens=3),
        ]
    }
    own = AWS_OI.format("FY2023")
    facts = {f.fact_id: [f] for f in [
        _fact(own, ["e1"]),
        _fact(AWS_OI.format("FY2021"), ["s21"]),
        _fact(AWS_OI.format("FY2022"), ["s22", "s22short", "leak"]),
        _fact("us-gaap:Revenues|FY2022|StatementBusinessSegmentsAxis=AWS|iso4217:USD", ["h0"]),
    ]}
    q = _question(facts=[Fact(fact_id=own, chunk_ids=["e1dup", "e1"])], hard_negative_ids=[])
    pool = [f"r{i}" for i in range(8)] + ["e1", "h0"] + [f"h{i}" for i in range(1, 12)] + ["leak", "tiny"]
    picked = mine_hard_negatives(q, by_id, pool, facts, n=6, seed=42)
    assert set(picked[:2]) == {"s21", "s22"}
    assert set(picked[2:]) <= {f"h{i}" for i in range(1, 12)}  # seeded sample of pool ranks 11-50
    assert not {"e1", "leak", "s22short", "tiny"} & set(picked)  # evidence, the reference value, under 40 tokens
    assert picked == mine_hard_negatives(q, by_id, pool, facts, n=6, seed=42)
    assert distractor_priority(q.model_copy(update={"hard_negative_ids": picked}), facts) == 2
    with pytest.raises(ValueError, match="reserve distractor precedes"):
        distractor_priority(q.model_copy(update={"hard_negative_ids": picked[::-1]}), facts)


def test_rank_orders_by_score_and_keeps_ties_stable() -> None:
    scores = {"a": 0.1, "b": 0.9, "c": 0.1}
    assert rank("q", ["a", "b", "c"], lambda _, ids: [scores[i] for i in ids]) == ["b", "a", "c"]


def test_e3_sends_top_m_of_each_ranker() -> None:
    def prefers(prefix: str):
        return lambda _, ids: [float(i.startswith(prefix)) for i in ids]

    items, _ = plan_e3([_question()], BY_ID, FACT_REFS, {"dense": prefers("h"), "ce": prefers("e")})
    n5 = {i.condition: i.chunk_ids for i in items if i.condition.startswith("n5_")}
    assert "e1" not in n5["n5_dense"]
    assert "e1" in n5["n5_ce"]
    assert all(len(ids) <= 3 and list(ids) == doc_order(ids, BY_ID) for ids in n5.values())


def test_e3_gives_one_context_to_one_set_in_two_rank_orders() -> None:
    up = {"e1": 3.0, "h0": 2.0, "h1": 1.0}
    down = {"e1": 1.0, "h0": 2.0, "h1": 3.0}
    scorers = {"a": lambda _, ids: [up.get(i, 0.0) for i in ids], "b": lambda _, ids: [down.get(i, 0.0) for i in ids]}
    items, _ = plan_e3([_question()], BY_ID, FACT_REFS, scorers)
    n5 = {i.condition: i.chunk_ids for i in items if i.condition.startswith("n5_")}
    assert n5["n5_a"] == n5["n5_b"] == ("h0", "h1", "e1")


def test_perturb_keeps_the_display_format() -> None:
    assert perturb("Income $24.6 billion and 24,631 total.", REFS, 1.25) == ("Income $30.8 billion and 30,789 total.", 2)


def test_choice_options_reach_every_plan() -> None:
    q = _question(answer_type="choice", options=["North America", "International", "AWS"], answer_choice="AWS")
    items = plan_e4([q], BY_ID, FACT_REFS, {"q1": ["e1"]}, k=1) + plan_e2([q], BY_ID, FACT_REFS)[0]
    assert all(i.question.endswith("- AWS\nName exactly one option.") for i in items)


def test_pools_reject_a_question_with_two_rows(tmp_path: Path) -> None:
    # A merge of two pool files could keep either row silently
    path = tmp_path / "pools.jsonl"
    path.write_text('{"qid": "q1", "chunk_ids": ["a"]}\n{"qid": "q1", "chunk_ids": ["b"]}\n', encoding="utf-8")
    with pytest.raises(ValueError, match="duplicate qid"):
        load_pools(path)
