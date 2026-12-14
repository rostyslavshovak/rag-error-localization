from collections import Counter

from scripts.dataset.select_facts import CONCEPT_CAP, Tally, group

FID = "us-gaap:Revenues|2026-01-01/2026-03-31|StatementBusinessSegmentsAxis=AwsMember|iso4217:USD"
ROW = {
    "fact_id": FID, "unit": "iso4217:USD", "restated": "", "concept": "us-gaap:Revenues", "dims": "segment=aws",
    "value": "33000", "scale": "6", "section": "Note: SEGMENT INFORMATION", "period": "2026-01-01/2026-03-31", "stratum": "memory",
}
BY_ID = {FID: ROW}
Q = {"fact_ids": [FID]}


def test_skip_codes_come_in_the_protocol_order() -> None:
    assert Tally({FID}, Counter(), Counter()).skip_code(Q, ROW, "recent", BY_ID, {FID: "R4"}) == "S5"
    restated = {FID: ROW | {"restated": "amzn-20241231"}}
    assert Tally(set(), Counter(), Counter()).skip_code(Q, ROW, "recent", restated, {FID: "R4"}) == "S6"
    tally = Tally(set(), Counter(), Counter())
    assert tally.skip_code(Q, ROW, "recent", BY_ID, {FID: "R4"}) == "S4"
    assert tally.skip_code(Q, ROW, "memory", BY_ID, {FID: "R4"}) == "R4"
    assert tally.skip_code(Q, ROW, "memory", BY_ID, {}) is None
    for i in range(CONCEPT_CAP):
        tally.take({"fact_ids": [f"other{i}"]}, ROW)
    assert tally.skip_code(Q, ROW, "memory", BY_ID, {}) == "S2"
    assert tally.group_n == Counter({"segments": CONCEPT_CAP})
    tally.section_n["Note: SEGMENT INFORMATION"] = 100
    assert tally.skip_code(Q, ROW, "memory", BY_ID, {}) == "S2"


def test_note_cap_counts_only_the_sections_taken_after_the_pilot() -> None:
    note = ROW | {"concept": "us-gaap:Leases", "section": "Note: LEASES"}
    pilot = Counter({"Note: LEASES": 5})
    assert Tally(set(), pilot, Counter({"Note: LEASES": 10})).skip_code(Q, note, "memory", BY_ID, {}) is None
    assert Tally(set(), pilot, Counter({"Note: LEASES": 11})).skip_code(Q, note, "memory", BY_ID, {}) == "S1"
    assert Tally(set(), Counter(), Counter({"Note: LEASES": 6})).skip_code(Q, note, "memory", BY_ID, {}) == "S1"


def test_group_by_section() -> None:
    assert group("Item: FINANCIAL STATEMENTS AND SUPPLEMENTARY DATA") == "statements"
    assert group("Note: SEGMENT INFORMATION") == "segments"
    assert group("Note: LEASES") == "notes"
