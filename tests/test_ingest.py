import json
from pathlib import Path

import pytest
from langchain_core.embeddings import DeterministicFakeEmbedding

from mkr import ingest
from mkr.data import (
    Chunk,
    Fact,
    Question,
    RefValue,
    XbrlFact,
    fact_candidates,
    fact_rows,
    load_facts,
    quota_report,
    review_data,
    stratum,
    write_jsonl,
)
from mkr.data import main as data_main
from mkr.ingest import Block, Filing, Index, build_index, chunk_filing, read_filing

DOC = "amzn-20251231"


def _context(cid: str, period: str, aws: bool = False) -> str:
    segment = (
        "<xbrli:segment><xbrldi:explicitMember dimension=\"us-gaap:StatementBusinessSegmentsAxis\">"
        "amzn:AmazonWebServicesSegmentMember</xbrldi:explicitMember></xbrli:segment>"
        if aws
        else ""
    )
    if "/" in period:
        start, end = period.split("/")
        when = f"<xbrli:startDate>{start}</xbrli:startDate><xbrli:endDate>{end}</xbrli:endDate>"
    else:
        when = f"<xbrli:instant>{period}</xbrli:instant>"
    return (
        f'<xbrli:context id="{cid}"><xbrli:entity><xbrli:identifier scheme="http://www.sec.gov/CIK">0001018724'
        f"</xbrli:identifier>{segment}</xbrli:entity><xbrli:period>{when}</xbrli:period></xbrli:context>"
    )


def _fact(name: str, context: str, text: str, *, unit: str = "usd", scale: str = "6", decimals: str = "-6", extra: str = "") -> str:
    return (
        f'<ix:nonFraction name="{name}" contextRef="{context}" unitRef="{unit}" decimals="{decimals}" scale="{scale}"'
        f' format="ixt:num-dot-decimal"{extra}>{text}</ix:nonFraction>'
    )


OI = "us-gaap:OperatingIncomeLoss"
OTHER = "us-gaap:OtherNonoperatingIncomeExpense"
RATE = "us-gaap:EffectiveIncomeTaxRateContinuingOperations"
BODY = (
    "<table><tr><td>Item 7.</td><td>Management&#8217;s Discussion and Analysis</td></tr></table>"
    f"<div><span>AWS segment operating income was ${_fact(OI, 'c-3', '45.6', scale='9', decimals='-8')} billion.</span></div>"
    '<hr style="page-break-after:always"/>'
    "<div><span>57</span></div><div><span>Table of Contents</span></div>"
    "<div><span>Note 11 &#8212; SEGMENT INFORMATION</span></div>"
    "<div><span>Segment results are as follows (in millions):</span></div>"
    '<table><tr><td style="width:50%"/><td/><td/><td/><td/></tr>'
    '<tr><td>&#160;</td><td colspan="4">Year Ended December 31,</td></tr>'
    '<tr><td>&#160;</td><td colspan="2">2024</td><td colspan="2">2025</td></tr>'
    f"<tr><td>AWS operating income</td><td>$</td><td>{_fact(OI, 'c-2', '39,834')}</td><td>$</td><td>{_fact(OI, 'c-3', '45,606')}</td></tr>"
    f"<tr><td>Other income (expense)</td><td>(</td><td>{_fact(OTHER, 'c-2', '1,234', extra=' sign=\"-\"')}</td><td>)</td>"
    f"<td>{_fact(OTHER, 'c-1', '&#8212;').replace('ixt:num-dot-decimal', 'ixt:fixed-zero')}</td></tr>"
    f"<tr><td>Tax rate</td><td colspan=\"2\">{_fact(RATE, 'c-1', '19.6', unit='number', scale='-2', decimals='3')}</td><td>%</td></tr>"
    "</table>"
)


def _filing(body: str = BODY, focus: str = "FY") -> str:
    contexts = (
        _context("c-1", "2025-01-01/2025-12-31")
        + _context("c-2", "2024-01-01/2024-12-31", aws=True)
        + _context("c-3", "2025-01-01/2025-12-31", aws=True)
        + _context("c-4", "2025-12-31")
    )
    units = (
        '<xbrli:unit id="usd"><xbrli:measure>iso4217:USD</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="number"><xbrli:measure>xbrli:pure</xbrli:measure></xbrli:unit>'
        '<xbrli:unit id="usdPerShare"><xbrli:divide><xbrli:unitNumerator><xbrli:measure>iso4217:USD</xbrli:measure>'
        "</xbrli:unitNumerator><xbrli:unitDenominator><xbrli:measure>xbrli:shares</xbrli:measure>"
        "</xbrli:unitDenominator></xbrli:divide></xbrli:unit>"
    )
    header = (
        '<div style="display:none"><ix:header><ix:hidden>'
        '<ix:nonNumeric name="dei:DocumentFiscalYearFocus" contextRef="c-1">2025</ix:nonNumeric>'
        f'<ix:nonNumeric name="dei:DocumentFiscalPeriodFocus" contextRef="c-1">{focus}</ix:nonNumeric>'
        f"</ix:hidden><ix:resources>{contexts}{units}</ix:resources></ix:header></div>"
    )
    return f"<?xml version='1.0' encoding='ASCII'?><html><head><title>t</title></head><body>{header}{body}</body></html>"


def _write(tmp_path: Path, body: str = BODY, focus: str = "FY") -> Path:
    path = tmp_path / f"{DOC}.htm"
    path.write_text(_filing(body, focus), encoding="utf-8")
    return path


def test_filing_reads_period_sections_and_pages(tmp_path: Path) -> None:
    filing = read_filing(_write(tmp_path))
    assert filing.fiscal_period == "FY2025"
    assert filing.units["usdPerShare"] == "iso4217:USD/xbrli:shares"
    assert filing.contexts["c-4"] == ("2025-12-31", {})
    texts = [b.text for b in filing.blocks if not b.table]
    assert "57" not in texts and "Table of Contents" not in texts
    assert [b.section for b in filing.blocks] == ["Item: MANAGEMENT'S DISCUSSION AND ANALYSIS"] * 2 + ["Note: SEGMENT INFORMATION"] * 3
    assert [b.page for b in filing.blocks] == [1, 1, 2, 2, 2]
    assert read_filing(_write(tmp_path, focus="Q1")).fiscal_period == "FY2025Q1"


def test_item_sections_are_keyed_by_title_across_forms(tmp_path: Path) -> None:
    ten_k = read_filing(_write(tmp_path))
    path = tmp_path / "amzn-20260331.htm"
    body = "<table><tr><td>Item 2.</td><td>Management's Discussion and Analysis</td></tr></table><div>Text.</div>"
    path.write_text(_filing(body, "Q1"), encoding="utf-8")
    ten_q = read_filing(path)
    assert ten_k.blocks[0].section == ten_q.blocks[0].section == "Item: MANAGEMENT'S DISCUSSION AND ANALYSIS"


def test_caption_takes_title_lines_or_the_intro_sentence(tmp_path: Path) -> None:
    table = "<table><tr><td>Net sales</td><td>$</td><td>1,234</td></tr></table>"
    intro = "Revenue grew. " * 30 + "Net sales information is as follows (in millions):"
    body = (
        "<div>Note 3 &#8212; STATEMENTS</div><div>AMAZON.COM, INC.</div>"
        f"<div>CONSOLIDATED STATEMENTS OF OPERATIONS</div><div>(in millions)</div>{table}<div>{intro}</div>{table}{table}"
    )
    chunks, _ = chunk_filing(DOC, read_filing(_write(tmp_path, body)))
    tables = [c.text for c in chunks if "Net sales | $1,234" in c.text]
    assert tables[0] == "AMAZON.COM, INC.\nCONSOLIDATED STATEMENTS OF OPERATIONS\n(in millions)\nNet sales | $1,234"
    # the third table continues the second one and inherits its caption
    assert tables[1] == tables[2] == "Net sales information is as follows (in millions):\nNet sales | $1,234"
    narrative = [c.text for c in chunks if "Revenue grew." in c.text]
    assert narrative and not any("CONSOLIDATED" in t for t in narrative)


def test_file_without_cover_facts_is_rejected(tmp_path: Path) -> None:
    path = tmp_path / "plain.htm"
    path.write_text("<html><body><div>text</div></body></html>", encoding="utf-8")
    with pytest.raises(ValueError, match="dei:DocumentFiscalPeriodFocus"):
        read_filing(path)


def test_every_table_chunk_repeats_caption_and_header(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(ingest, "CHUNK_TOKENS", 30)
    monkeypatch.setattr(ingest, "OVERLAP_TOKENS", 5)
    chunks, _ = chunk_filing(DOC, read_filing(_write(tmp_path)))
    table = [c for c in chunks if "Year Ended" in c.text]
    assert len(table) >= 2
    assert all(c.text.startswith("Segment results are as follows (in millions):\nYear Ended December 31,\n2024 | 2025\n") for c in table)
    rows = "\n".join(c.text for c in table)
    assert "AWS operating income | $39,834 | $45,606" in rows
    assert "Other income (expense) | (1,234) | —" in rows
    assert "Tax rate | 19.6%" in rows
    assert {c.fiscal_period for c in chunks} == {"FY2025"}


def test_facts_keep_the_most_precise_duplicate_and_all_its_chunks(tmp_path: Path) -> None:
    chunks, facts = chunk_filing(DOC, read_filing(_write(tmp_path)))
    by_key = {(f.concept, f.period): f for f in facts}
    aws = by_key[(OI, "2025-01-01/2025-12-31")]
    assert (aws.value, aws.scale, aws.decimals) == (45606.0, 6, -6)
    assert aws.dims == {"us-gaap:StatementBusinessSegmentsAxis": "amzn:AmazonWebServicesSegmentMember"}
    text_of = {c.chunk_id: c.text for c in chunks}
    shown = [text_of[cid] for cid in aws.chunk_ids]
    assert len(shown) == 2
    assert any("$45.6 billion" in t for t in shown) and any("$45,606" in t for t in shown)
    assert aws.ref().base == 45606e6
    assert by_key[(OTHER, "2024-01-01/2024-12-31")].value == -1234.0
    assert by_key[(OTHER, "2025-01-01/2025-12-31")].value == 0.0
    rate = by_key[(RATE, "2025-01-01/2025-12-31")]
    assert rate.ref() == RefValue(value=19.6, unit="%", period="2025-01-01/2025-12-31")


def test_repeated_boilerplate_gets_distinct_chunk_ids() -> None:
    filing = Filing()
    filing.dei = {"dei:DocumentFiscalYearFocus": "2025", "dei:DocumentFiscalPeriodFocus": "FY"}
    filing.blocks = [Block(1, "Item: BUSINESS", text="Forward-looking text."), Block(2, "Item: PROPERTIES", text="Forward-looking text.")]
    chunks, _ = chunk_filing(DOC, filing)
    assert [c.text for c in chunks] == ["Forward-looking text."] * 2
    assert len({c.chunk_id for c in chunks}) == 2
    assert chunks == chunk_filing(DOC, filing)[0]


def test_candidates_mark_tagged_chunks_and_restatements(tmp_path: Path) -> None:
    chunks, facts = chunk_filing(DOC, read_filing(_write(tmp_path)))
    aws = next(f for f in facts if f.concept == OI and f.period.startswith("2025"))
    restated = aws.model_copy(update={"doc": "amzn-20261231", "value": 47000.0, "chunk_ids": []})
    write_jsonl(tmp_path / "facts.jsonl", (f.model_dump() for f in [restated, aws]))
    loaded = load_facts(tmp_path / "facts.jsonl")
    assert [f.doc for f in loaded[aws.fact_id]] == [DOC, "amzn-20261231"]

    mention = Chunk(chunk_id="x1", doc="amzn-20260331", fiscal_period="FY2026Q1", section="Item 2", page=1, ordinal=0,
                    text="AWS earned $47.0 billion.", n_tokens=6)
    # A FY2024 filing ends before the 2025 fact, so its matching number is another metric.
    earlier = mention.model_copy(update={"chunk_id": "x0", "doc": "amzn-20241231", "fiscal_period": "FY2024"})
    [fact] = fact_candidates({"qid": "q1", "fact_ids": [aws.fact_id]}, [*chunks, mention, earlier], loaded)["facts"]
    assert fact["reference"]["value"] == 47000.0
    assert fact["restated"] == {DOC: 45606.0}
    tagged = {c["chunk_id"]: c["tagged"] for c in fact["candidates"]}
    assert tagged.pop("x1") is False
    assert set(tagged) == set(aws.chunk_ids) and all(tagged.values())


def test_index_finds_a_chunk_by_its_own_text(tmp_path: Path) -> None:
    chunks, _ = chunk_filing(DOC, read_filing(_write(tmp_path)))
    model = DeterministicFakeEmbedding(size=32)
    build_index(chunks, tmp_path / "qdrant", model)
    target = chunks[-1]
    with Index(tmp_path / "qdrant", model) as index:
        assert index.search(target.text, 1) == [target.chunk_id]
        assert index.dense_scorer()(target.text, [target.chunk_id]) == [pytest.approx(1.0)]


def _question(qid: str, *fact_ids: str, q_type: str = "single") -> Question:
    return Question(qid=qid, question="?", answer_type="numeric", reference=[RefValue(value=1, unit="USD")],
                    reference_text="", q_type=q_type, facts=[Fact(fact_id=f, chunk_ids=["c"]) for f in fact_ids])


def _revenue(period: str) -> str:
    return f"us-gaap:Revenues|{period}||iso4217:USD"


def test_strata_follow_the_fact_period_end() -> None:
    memory = _question("m", _revenue("2026-01-01/2026-03-31"), _revenue("2026-06-30"), q_type="multi")
    recent = _question("r", _revenue("2024-01-01/2024-12-31"), _revenue("2025-01-01/2025-12-31"), q_type="comparison")
    older = _question("o", _revenue("2024-12-31"))
    mixed = _question("x", _revenue("2025-12-31"), _revenue("2026-06-30"), q_type="comparison")
    assert [stratum(q) for q in (memory, recent, older, mixed)] == ["memory", "recent", "older", "recent"]
    report = quota_report([memory, recent, older, mixed])
    assert report[0] == "a fact after 2024-12-31: 3 of 4 (protocol: 75% or more) ok"
    assert report[1].endswith("NOT MET")
    with pytest.raises(ValueError, match="not an iXBRL fact_id"):
        stratum(_question("f", "f1"))


def test_fact_table_has_one_row_per_fact_with_stratum_and_section(tmp_path: Path) -> None:
    chunks, facts = chunk_filing(DOC, read_filing(_write(tmp_path)))
    write_jsonl(tmp_path / "facts.jsonl", (f.model_dump() for f in facts))
    rows = {r["fact_id"]: r for r in fact_rows(load_facts(tmp_path / "facts.jsonl"), {c.chunk_id: c for c in chunks})}
    assert len(rows) == len(facts)
    by_period = {f.period: rows[f.fact_id] for f in facts if f.concept == OTHER}
    assert by_period["2024-01-01/2024-12-31"]["stratum"] == "older"
    assert by_period["2025-01-01/2025-12-31"]["stratum"] == "recent"
    assert all(r["section"] for r in rows.values())


def test_validate_takes_fact_ids_only_from_facts_jsonl(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    chunks, facts = chunk_filing(DOC, read_filing(_write(tmp_path)))
    write_jsonl(tmp_path / "chunks.jsonl", (c.model_dump() for c in chunks))
    write_jsonl(tmp_path / "facts.jsonl", (f.model_dump() for f in facts))
    args = ["validate", "--chunks", str(tmp_path / "chunks.jsonl"), "--facts", str(tmp_path / "facts.jsonl"),
            "--questions", str(tmp_path / "questions.jsonl")]
    known = _question("q1", facts[0].fact_id).model_copy(update={"facts": [Fact(fact_id=facts[0].fact_id, chunk_ids=facts[0].chunk_ids)]})
    write_jsonl(tmp_path / "questions.jsonl", [known.model_dump()])
    assert data_main(args) == 0
    assert "1 questions valid" in capsys.readouterr().out
    unknown = known.model_copy(update={"facts": [Fact(fact_id=_revenue("2025-12-31"), chunk_ids=facts[0].chunk_ids)]})
    write_jsonl(tmp_path / "questions.jsonl", [unknown.model_dump()])
    with pytest.raises(SystemExit, match="1 fact_ids are not in"):
        data_main(args)


def _review_corpus(tmp_path: Path) -> tuple[list[Chunk], list[XbrlFact], XbrlFact]:
    chunks, facts = chunk_filing(DOC, read_filing(_write(tmp_path)))
    later = dict(doc="amzn-20260331", fiscal_period="FY2026Q1", section="Item 2", page=1, n_tokens=60)
    chunks += [Chunk(chunk_id="md", ordinal=0, text="AWS segment operating income was $45.6 billion in 2025.", **later),
               Chunk(chunk_id="fx", ordinal=1, text="As Reported | Exchange Rate Effect | At Prior Year Rates AWS | 45,606 | 120", **later)]
    write_jsonl(tmp_path / "chunks.jsonl", (c.model_dump() for c in chunks))
    write_jsonl(tmp_path / "facts.jsonl", (f.model_dump() for f in facts))
    aws = next(f for f in facts if f.concept == OI and f.period.startswith("2025"))
    return chunks, facts, aws


def test_review_data_gives_provisional_rows_and_candidates(tmp_path: Path) -> None:
    chunks, _, aws = _review_corpus(tmp_path)
    draft = {"qid": "q021", "question": "What was the AWS segment's operating income in fiscal year 2025?", "fact_ids": [aws.fact_id]}
    data = review_data([draft], {c.chunk_id: c for c in chunks}, load_facts(tmp_path / "facts.jsonl"), [])
    assert "multi or comparison: 0" in "\n".join(data["quotas"])
    [card] = data["cards"]
    row = Question.model_validate(card["row"])
    assert (row.q_type, row.reference_text) == ("single", "$45,606 million")
    assert row.facts[0].chunk_ids == aws.chunk_ids  # tagged chunks only: review_decisions.json adds the rest
    rows = {r["cid"]: r for r in card["facts"][0]["rows"]}
    assert (rows["md"]["tagged"], rows["md"]["fx"]) == (False, False)
    assert (rows["fx"]["tagged"], rows["fx"]["fx"]) == (False, True)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"answer_type": "choice", "options": ["AWS", "North America", "International"], "answer_choice": "AWS"}, "reference_fact_ids"),
        ({"reference": [{"value": 5772, "scale": 1e6, "unit": "USD"}]}, "write reference_text"),
        ({"q_type": "multi"}, "contradicts the protocol table"),
        ({"qid": "p01"}, "the qid is taken"),
    ],
)
def test_review_rejects_drafts_that_break_the_protocol(tmp_path: Path, change: dict, message: str) -> None:
    chunks, facts, aws = _review_corpus(tmp_path)
    draft = {"qid": "q021", "question": "?", "fact_ids": [aws.fact_id]} | change
    accepted = _question("p01", aws.fact_id)
    with pytest.raises(ValueError, match=message):
        review_data([draft], {c.chunk_id: c for c in chunks}, load_facts(tmp_path / "facts.jsonl"), [accepted])


def test_unknown_fact_id_names_the_fix() -> None:
    with pytest.raises(ValueError, match="mkr.ingest build"):
        fact_candidates({"qid": "q1", "fact_ids": ["nope"]}, [], {})
