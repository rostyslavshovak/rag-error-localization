import argparse
import csv
import json
import math
import random
import re
import sys
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from decimal import Decimal
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

# (2.2) relative tolerance for money and counts
EPS = 0.01
# absolute tolerance for percentages, in percentage points
PCT_TOL = 0.1
# span of years ignored by the number search
YEARS = range(1990, 2036)
# scales a table cell may silently carry, e.g. "(in millions)" in a far header
TABLE_SCALES = (1.0, 1e3, 1e6, 1e9)

_SCALE_WORDS = {
    "thousand": 1e3,
    "million": 1e6,
    "billion": 1e9,
    "trillion": 1e12,
    "k": 1e3,
    "m": 1e6,
    "mm": 1e6,
    "mn": 1e6,
    "b": 1e9,
    "bn": 1e9,
}
# trillion: total assets pass $1T, and a model without it writes 1.1 "billion" (smoke test)
SCALES = {"units": 1.0, "thousand": 1e3, "million": 1e6, "billion": 1e9, "trillion": 1e12}
# A choice without a value needs this many options: 3 options give a 1/3 guess rate.
MIN_BARE_OPTIONS = 4
# a shorter chunk is a bare heading such as "Item 7.", not competing text
MIN_DISTRACTOR_TOKENS = 40
# the conflicting copy multiplies the reference by this factor. contexts.py builds it, analyze.py detects it.
CONFLICT_FACTOR = 1.25
# Untagged MD&A currency tables put the reference next to its prior-year-rate value (protocol step 6).
FX_TABLE_MARKS = ("Exchange Rate Effect", "At Prior Year Rates")
# Strata by fact period end: 10-K FY2023 and FY2024 show no fact ending from RECENT_FROM,
# and facts ending from MEMORY_FROM postdate both generator cutoffs.
RECENT_FROM = "2025-01-01"
MEMORY_FROM = "2026-01-01"
_XBRL_UNITS = {"iso4217:USD": "USD"}

type Unit = Literal["USD", "%"]
type Stratum = Literal["memory", "recent", "older"]

_DOC_DATE = re.compile(r"(\d{4})(\d{2})(\d{2})$")
# Sign is not captured: "(1,234)", "-1,234" and "a loss of 1,234" denote one magnitude.
_NUMBER = re.compile(
    r"(?<![\w.,])(?P<cur>\$|USD\s?)?"
    r"(?P<int>\d{1,3}(?:,\d{3})+|\d+)(?:\.(?P<frac>\d+))?"
    r"(?:\s?(?P<word>thousand|million|billion|trillion)s?\b|(?P<abbr>bn|mm|mn|[kmb])\b)?"
    r"(?:\s?(?P<pct>%|percent\b))?"
    r"(?!\w)",
    re.IGNORECASE,
)


class RefValue(BaseModel):
    model_config = ConfigDict(frozen=True)

    value: float
    scale: float = 1.0
    unit: str
    period: str | None = None

    @property
    def base(self) -> float:
        return abs(self.value) * self.scale


class Fact(BaseModel):
    model_config = ConfigDict(frozen=True)

    fact_id: str
    chunk_ids: list[str] = Field(min_length=1)


class Question(BaseModel):
    model_config = ConfigDict(frozen=True)

    qid: str
    question: str
    # Free-form text answers have no scorer and stay out of the dataset.
    answer_type: Literal["numeric", "choice"]
    reference: list[RefValue] = []
    reference_text: str
    # choice only: the closed answer set, shown to the generator in this order
    options: list[str] = []
    answer_choice: str | None = None
    q_type: Literal["single", "multi", "comparison"]
    facts: list[Fact] = Field(min_length=1)
    hard_negative_ids: list[str] = []

    @model_validator(mode="after")
    def _answer_is_checkable(self) -> "Question":
        if self.answer_type == "numeric" and not self.reference:
            raise ValueError(f"{self.qid}: numeric answer needs a reference value")
        if self.answer_type != "choice":
            if self.options or self.answer_choice is not None:
                raise ValueError(f"{self.qid}: options and answer_choice belong to choice answers only")
            return self
        if len(self.options) < 2 or self.answer_choice not in self.options:
            raise ValueError(f"{self.qid}: a choice needs 2 or more options and answer_choice among them")
        folded = [o.casefold() for o in self.options]
        if any(a in b for i, a in enumerate(folded) for j, b in enumerate(folded) if i != j):
            raise ValueError(f"{self.qid}: an option repeats or contains another option, so the scorer cannot tell them apart")
        if not self.reference and len(self.options) < MIN_BARE_OPTIONS:
            raise ValueError(f"{self.qid}: a choice without a reference value needs {MIN_BARE_OPTIONS} or more options")
        return self

    @property
    def prompt(self) -> str:
        """Question text for the generator. A choice question lists its options."""
        if not self.options:
            return self.question
        options = "\n".join(f"- {o}" for o in self.options)
        return f"{self.question}\nOptions:\n{options}\nName exactly one option."


class Chunk(BaseModel):
    model_config = ConfigDict(frozen=True)

    chunk_id: str
    doc: str
    # period of the filing, not of the facts: a 10-K table shows 3 years
    fiscal_period: str
    section: str
    page: int
    ordinal: int
    text: str
    n_tokens: int


class XbrlFact(BaseModel):
    """One tagged number of one filing (facts.jsonl). fact_id names the same fact in every filing."""

    model_config = ConfigDict(frozen=True)

    fact_id: str
    doc: str
    concept: str
    period: str
    dims: dict[str, str] = {}
    unit: str
    # displayed number with sign, before scale
    value: float
    scale: int
    # None: INF precision
    decimals: int | None
    # chunks that show the tagged number
    chunk_ids: list[str] = []

    def ref(self) -> RefValue:
        """Scorer reference. Percent facts (xbrli:pure, scale -2) become percentage points."""
        if self.unit == "xbrli:pure" and self.scale == -2:
            return RefValue(value=self.value, unit="%", period=self.period)
        unit = _XBRL_UNITS.get(self.unit, self.unit)
        return RefValue(value=self.value, scale=10.0**self.scale, unit=unit, period=self.period)


class AnswerValue(BaseModel):
    value: float
    scale: Literal["units", "thousand", "million", "billion", "trillion"]
    unit: str = Field(description="USD, % or another unit")
    period: str = Field(description="Fiscal period of the value, for example FY2023")


# Docstrings and Field descriptions of Answer and Value enter the schema that run_key hashes.
# Keep them byte for byte, or no structured run_key matches runs.jsonl (tests/test_run.py pins the hash).
class Answer(BaseModel):
    """Generator output schema for D1 variant 1. Field order is the generation order."""

    answer: str = Field(description="Short final answer in words")
    # required and nullable: OpenAI strict schemas reject optional fields
    choice: str | None = Field(description="For a question with options: the chosen option, exactly as written. Else null")
    values: list[AnswerValue] = Field(
        description="Only the value or values that answer the question, one per requested quantity"
    )
    abstain: bool = Field(description="True when the context does not contain the answer")


@dataclass(frozen=True, slots=True)
class Item:
    """One planned generator call: contexts.py writes it, run.py executes it."""

    exp: str
    condition: str
    qid: str
    question: str
    repeat: int
    # prompt order
    chunk_ids: tuple[str, ...]
    # synthetic chunk ID to text, for conflicting contexts
    synthetic: dict[str, str] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class Quantity:
    mantissa: float
    # None: the text carries no scale word
    scale: float | None
    unit: Unit | None

    @property
    def value(self) -> float:
        return self.mantissa * (1.0 if self.scale is None else self.scale)


@dataclass(frozen=True, slots=True)
class Token:
    quantity: Quantity
    decimals: int
    sig_digits: int
    # digits only, without currency, scale or percent sign
    span: tuple[int, int]
    grouped: bool

    @property
    def marked(self) -> bool:
        return self.quantity.scale is not None or self.quantity.unit is not None

    @property
    def is_year(self) -> bool:
        return not self.marked and self.decimals == 0 and int(self.quantity.mantissa) in YEARS


def parse_tokens(text: str) -> list[Token]:
    tokens = []
    for m in _NUMBER.finditer(text):
        digits_int = m["int"].replace(",", "")
        frac = m["frac"] or ""
        scale_word = (m["word"] or m["abbr"] or "").lower()
        quantity = Quantity(float(f"{digits_int}.{frac or 0}"), _SCALE_WORDS.get(scale_word), _token_unit(m))
        span = (m.start("int"), m.end("frac") if frac else m.end("int"))
        tokens.append(Token(quantity, len(frac), _sig_digits(digits_int, frac), span, "," in m["int"]))
    return tokens


def _token_unit(m: re.Match[str]) -> Unit | None:
    if m["pct"]:
        return "%"
    if m["cur"]:
        return "USD"
    return None


def perturb(text: str, refs: Sequence[RefValue], factor: float) -> tuple[str, int]:
    """Multiply every token that matches a reference by factor, keeping its format. Returns the count."""
    hits = [t for t in parse_tokens(text) if any(surface_match(t, r) for r in refs)]
    for t in reversed(hits):
        value = t.quantity.mantissa * factor
        shown = f"{value:,.{t.decimals}f}" if t.grouped else f"{value:.{t.decimals}f}"
        text = text[: t.span[0]] + shown + text[t.span[1] :]
    return text, len(hits)


def _sig_digits(digits_int: str, frac: str) -> int:
    if frac:
        return len((digits_int + frac).lstrip("0"))
    return len(digits_int.lstrip("0").rstrip("0"))


def unit_of(text: str) -> Unit | None:
    """Map a free-form unit label from structured output to the normalizer units."""
    label = text.strip().lower()
    if label in ("%", "percent", "percentage", "pp"):
        return "%"
    if label in ("usd", "$", "us$", "dollars", "us dollars"):
        return "USD"
    return None


def matches(q: Quantity, ref: RefValue) -> bool:
    """Scorer match (2.2): an amount within EPS and within one unit of its last stated digit, a percentage within PCT_TOL points."""
    if ref.unit == "%":
        return q.unit in ("%", None) and abs(q.mantissa - abs(ref.value)) <= PCT_TOL
    if q.unit == "%" or not math.isfinite(q.mantissa):
        return False
    # One unit, not half: truncation ("$637.9 billion" for 637,959 million) passes, "$709.8 billion" for 716,924 million fails (G1).
    unit = 10.0 ** Decimal(repr(q.mantissa)).normalize().as_tuple().exponent
    # A bare "24,631" is read in the reference scale too: tables state values in millions.
    scales = [q.scale] if q.scale is not None else [1.0, ref.scale]
    # 1e-9 terms absorb float noise such as 5.772000000000006.
    return any(abs(q.mantissa * s - ref.base) <= min(EPS * ref.base, unit * s * (1 + 1e-9) + 1e-9 * ref.base) for s in scales)


def surface_match(t: Token, ref: RefValue) -> bool:
    """Rounding-aware match of a text token to a reference, for fact candidates and conflicts."""
    if t.is_year or t.sig_digits < 3:
        return False
    half_ulp = 0.5 * 10.0**-t.decimals
    if ref.unit == "%":
        return t.quantity.unit != "USD" and abs(t.quantity.mantissa - abs(ref.value)) <= half_ulp
    if t.quantity.unit == "%":
        return False
    if t.quantity.scale is not None:
        return abs(t.quantity.mantissa - ref.base / t.quantity.scale) <= half_ulp * (1 + 1e-9)
    # A bare table cell shows full precision at its table scale. Rounding needs a scale word ("$107.6 billion"):
    # without this rule, "108" in a lease table matches 107,556 million.
    return any(abs(t.quantity.mantissa - ref.base / s) <= 1e-9 * ref.base / s for s in TABLE_SCALES)


def exact_mention(text: str, ref: RefValue) -> bool:
    """The text shows the reference at full precision, as a table cell does. "$19.1 billion" for 19,087 million does not."""
    for t in parse_tokens(text):
        if not surface_match(t, ref):
            continue
        if ref.unit == "%":
            if math.isclose(t.quantity.mantissa, abs(ref.value), rel_tol=1e-9):
                return True
        # surface_match accepts a bare number only at full precision
        elif t.quantity.scale is None or math.isclose(t.quantity.value, ref.base, rel_tol=1e-9):
            return True
    return False


def has_evidence(question: Question, chunk_ids: Iterable[str]) -> bool:
    """e(C) by (2.1): every fact has at least one of its chunks in the context."""
    context = set(chunk_ids)
    return all(context.intersection(f.chunk_ids) for f in question.facts)


def mentions_reference(text: str, refs: Sequence[RefValue]) -> bool:
    return any(surface_match(t, r) for t in parse_tokens(text) for r in refs)


def line_item(fact_id: str) -> tuple[str, str, str]:
    """Concept, dims and unit of a fact_id: the same line item in every period."""
    concept, _, dims, unit = fact_id.split("|")
    return concept, dims, unit


def mine_hard_negatives(
    question: Question,
    by_id: dict[str, Chunk],
    pool: Sequence[str],
    facts: Mapping[str, Sequence[XbrlFact]],
    *,
    n: int,
    seed: int,
) -> list[str]:
    """Hard distractors without evidence.

    Tagged chunks of a question fact's concept, dims and unit for another period come first, then a seeded sample of
    pool ranks 11-50. The sample ignores the dense order: rank order would favour the reranker in H3.
    """
    evidence_ids = {cid for f in question.facts for cid in f.chunk_ids}

    def clean(cid: str) -> bool:
        chunk = by_id[cid]
        return (cid not in evidence_ids and chunk.n_tokens >= MIN_DISTRACTOR_TOKENS
                and not mentions_reference(chunk.text, question.reference))

    same = sorted(cid for cid in series_chunks(question, facts) if clean(cid))
    rng = random.Random(f"{seed}:{question.qid}:hard")
    picked = rng.sample(same, min(n, len(same)))
    ranked = [cid for cid in pool[10:50] if cid not in picked and clean(cid)]
    return picked + rng.sample(ranked, min(n - len(picked), len(ranked)))


def series_chunks(question: Question, facts: Mapping[str, Sequence[XbrlFact]]) -> set[str]:
    """Tagged chunks of a question fact's concept, dims and unit for another period: priority 1 of the hard distractors."""
    own = {f.fact_id for f in question.facts}
    items = {line_item(fid) for fid in own}
    return {cid for fid, filings in facts.items() if fid not in own and line_item(fid) in items for filing in filings for cid in filing.chunk_ids}


def distractor_priority(question: Question, facts: Mapping[str, Sequence[XbrlFact]]) -> int:
    """Number of priority 1 distractors. mine_hard_negatives puts them before the reserve."""
    same = series_chunks(question, facts)
    p = sum(cid in same for cid in question.hard_negative_ids)
    if not all(cid in same for cid in question.hard_negative_ids[:p]):
        raise ValueError(f"{question.qid}: a reserve distractor precedes a priority 1 one. Take hard_negative_ids from `data negatives`.")
    return p


def load_chunks(path: Path) -> dict[str, Chunk]:
    chunks = [Chunk.model_validate_json(line) for line in _lines(path)]
    by_id = {c.chunk_id: c for c in chunks}
    if len(by_id) != len(chunks):
        raise ValueError(f"{path}: duplicate chunk_id")
    return by_id


def load_questions(path: Path, by_id: dict[str, Chunk]) -> list[Question]:
    """Parse questions. Rejects the file on an unknown chunk ID or a hard negative that is also evidence."""
    questions = [Question.model_validate_json(line) for line in _lines(path)]
    errors = []
    for q in questions:
        fact_ids = {cid for f in q.facts for cid in f.chunk_ids}
        unknown = (fact_ids | set(q.hard_negative_ids)) - by_id.keys()
        if unknown:
            errors.append(f"{q.qid}: unknown chunk ids {sorted(unknown)}")
        if fact_ids & set(q.hard_negative_ids):
            errors.append(f"{q.qid}: hard negative is also evidence")
    if errors:
        raise ValueError("\n".join(errors))
    return questions


def load_facts(path: Path) -> dict[str, list[XbrlFact]]:
    """facts.jsonl by fact_id, one entry per filing. EDGAR names (amzn-20251231) sort the latest filing last."""
    out: dict[str, list[XbrlFact]] = {}
    for line in _lines(path):
        fact = XbrlFact.model_validate_json(line)
        out.setdefault(fact.fact_id, []).append(fact)
    return {fid: sorted(filings, key=lambda f: f.doc) for fid, filings in out.items()}


@dataclass(frozen=True, slots=True)
class FactRef:
    """Reference of one fact from its latest filing, and the chunks that show its iXBRL tag in any filing."""

    value: RefValue
    tagged: frozenset[str]


def fact_refs(questions: Sequence[Question], path: Path) -> dict[str, FactRef]:
    """FactRef of every question fact from facts.jsonl. Stops on an unknown fact_id."""
    facts = load_facts(path)
    wanted = {f.fact_id for q in questions for f in q.facts}
    unknown = sorted(wanted - facts.keys())
    if unknown:
        raise SystemExit(f"{len(unknown)} fact_ids are not in {path}, for example {unknown[0]}. Take fact_ids from data/facts.csv")
    return {fid: FactRef(facts[fid][-1].ref(), frozenset(c for f in facts[fid] for c in f.chunk_ids)) for fid in wanted}


def fact_candidates(draft: dict, chunks: Sequence[Chunk], facts: dict[str, list[XbrlFact]]) -> dict:
    """Reference and evidence candidates per fact of one draft. tagged: the chunk shows the iXBRL tag."""
    # (id, reference, tagged chunk IDs, restated values, fact period end or "" for a manual reference)
    sources: list[tuple[str, RefValue, set[str], dict[str, float], str]] = []
    for i, r in enumerate(draft.get("reference", [])):
        sources.append((f"ref{i}", RefValue.model_validate(r), set(), {}, ""))
    for fid in draft.get("fact_ids", []):
        if fid not in facts:
            raise ValueError(f"{draft['qid']}: unknown fact_id {fid}. Run python -m mkr.ingest build first")
        filings = facts[fid]
        tagged = {cid for f in filings for cid in f.chunk_ids}
        sources.append((fid, filings[-1].ref(), tagged, _restated(filings), period_end(fid)))
    out = []
    for fid, ref, tagged, differ, end in sources:
        found = [
            {"chunk_id": c.chunk_id, "doc": c.doc, "page": c.page, "tagged": c.chunk_id in tagged, "snippet": _snippet(c.text, [ref])}
            for c in chunks
            if c.chunk_id in tagged or (_filed_after(c.doc, end) and mentions_reference(c.text, [ref]))
        ]
        out.append({"fact_id": fid, "reference": ref.model_dump(), "restated": differ, "candidates": found})
    return {"qid": draft["qid"], "facts": out}


def _filed_after(doc: str, end: str) -> bool:
    """False when an EDGAR file name (amzn-20251231) dates the filing period before the fact ends: it cannot show the fact."""
    m = _DOC_DATE.search(doc)
    return m is None or f"{m[1]}-{m[2]}-{m[3]}" >= end


def _restated(filings: Sequence[XbrlFact]) -> dict[str, float]:
    """Filings whose value leaves the scorer tolerance of the latest filing: a restatement."""
    latest = filings[-1].ref()
    return {f.doc: f.value for f in filings if abs(f.ref().base - latest.base) > EPS * latest.base}


def period_end(fact_id: str) -> str:
    """End date of an iXBRL fact_id (concept|period|dims|unit). The period is an instant or start/end."""
    parts = fact_id.split("|")
    if len(parts) != 4:
        raise ValueError(f"{fact_id}: not an iXBRL fact_id. Take fact_ids from data/facts.csv")
    return parts[1].rsplit("/", 1)[-1]


def fact_stratum(end: str) -> Stratum:
    if end >= MEMORY_FROM:
        return "memory"
    if end >= RECENT_FROM:
        return "recent"
    return "older"


def stratum(q: Question) -> Stratum:
    """memory: every fact ends from 2026. recent: any fact ends from 2025. older: the rest."""
    ends = [period_end(f.fact_id) for f in q.facts]
    if min(ends) >= MEMORY_FROM:
        return "memory"
    return "recent" if max(ends) >= RECENT_FROM else "older"


def quota_report(questions: Sequence[Question]) -> list[str]:
    """Strata against the question protocol (thesis appendix 2). The quotas bind the final set, not a partial draft."""
    n = len(questions)
    strata = Counter(stratum(q) for q in questions)
    recent = strata["memory"] + strata["recent"]
    multi = sum(q.q_type != "single" for q in questions)
    choice = sum(q.answer_type == "choice" for q in questions)
    checks = [
        (f"a fact after 2024-12-31: {recent} of {n}", "75% or more", recent >= 0.75 * n),
        (f"memory stratum, every fact after 2025-12-31: {strata['memory']}", "15 or more", strata["memory"] >= 15),
        (f"multi or comparison: {multi}", "25 or more", multi >= 25),
        (f"choice: {choice} of {n}", "20% or less", choice <= 0.2 * n),
    ]
    return [f"{text} (protocol: {rule}) {'ok' if ok else 'NOT MET'}" for text, rule, ok in checks]


def fact_rows(facts: dict[str, list[XbrlFact]], by_id: dict[str, Chunk]) -> list[dict]:
    """One row per fact_id for question writing: latest value, stratum, filings, section of the first tagged chunk."""
    rows = []
    for fid, filings in facts.items():
        latest = filings[-1]
        first = min((by_id[cid] for cid in latest.chunk_ids), key=lambda c: c.ordinal, default=None)
        rows.append({
            "stratum": fact_stratum(period_end(fid)),
            "section": first.section if first else "",
            "concept": latest.concept,
            "period": latest.period,
            "dims": "; ".join(f"{a.split(':')[-1]}={m.split(':')[-1]}" for a, m in latest.dims.items()),
            "value": latest.value,
            "scale": latest.scale,
            "unit": latest.unit,
            "filings": " ".join(f.doc for f in filings),
            "restated": " ".join(_restated(filings)),
            "fact_id": fid,
        })
    order = {"memory": 0, "recent": 1, "older": 2}
    return sorted(rows, key=lambda r: (order[r["stratum"]], r["section"], r["concept"], r["period"]))


def read_journal(path: Path) -> tuple[list[dict], int]:
    """Rows of runs.jsonl and the byte length of a torn last line, 0 when the file ends whole."""
    if not path.exists():
        return [], 0
    data = path.read_bytes()
    keep = data if not data or data.endswith(b"\n") else data[: data.rfind(b"\n") + 1]
    rows = [json.loads(line) for line in keep.decode("utf-8").splitlines() if line.strip()]
    return rows, len(data) - len(keep)


def load_pools(path: Path) -> dict[str, list[str]]:
    """Dense top-n chunk IDs per question, in rank order."""
    rows = [json.loads(line) for line in _lines(path)]
    pools = {d["qid"]: d["chunk_ids"] for d in rows}
    if len(pools) != len(rows):
        raise ValueError(f"{path}: duplicate qid. Merge the pools so that each question has one row")
    return pools


def load_plan(path: Path) -> list[Item]:
    return [Item(**(d | {"chunk_ids": tuple(d["chunk_ids"])})) for d in map(json.loads, _lines(path))]


def write_plan(path: Path, items: Iterable[Item]) -> None:
    write_jsonl(path, (asdict(i) for i in items))


def _lines(path: Path) -> list[str]:
    return [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_jsonl(path: Path, rows: Iterable[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _snippet(text: str, refs: Sequence[RefValue], width: int = 80) -> str:
    hit = next((t for t in parse_tokens(text) if any(surface_match(t, r) for r in refs)), None)
    # a tagged chunk can show the number in another format than the reference
    start, end = hit.span if hit else (0, width)
    return text[max(0, start - width) : end + width].replace("\n", " ")


def _ref_text(ref: RefValue) -> str:
    """Reference as the question protocol (thesis appendix 2) writes it: "$16,621 million", "$16.9 billion", "19.6%"."""
    shown = f"{abs(ref.value):,.0f}" if ref.value.is_integer() else f"{abs(ref.value):,}"
    sign = "-" if ref.value < 0 else ""
    if ref.unit == "%":
        return f"{sign}{shown}%"
    word = {1e3: " thousand", 1e6: " million", 1e9: " billion"}.get(ref.scale, "")
    return f"{sign}${shown}{word}" if ref.unit == "USD" else f"{sign}{shown}{word} {ref.unit}"


def _protocol_q_type(*, derived: bool, choice: bool, n_facts: int) -> Literal["single", "multi", "comparison"]:
    if derived or choice:
        return "comparison"
    if n_facts > 1:
        return "multi"
    return "single"


def draft_question(draft: dict, candidates: dict, facts: Mapping[str, Sequence[XbrlFact]]) -> Question:
    """Provisional question of one draft: tagged evidence only, q_type and reference by the question protocol (thesis appendix 2)."""
    qid, fact_ids = draft["qid"], draft["fact_ids"]
    choice = draft.get("answer_type") == "choice"
    derived = "reference" in draft
    if choice and "reference_fact_ids" not in draft:
        raise ValueError(f"{qid}: a choice draft needs reference_fact_ids: the fact of the right option, or [] for a bare choice")
    if not set(draft.get("reference_fact_ids", [])) <= set(fact_ids):
        raise ValueError(f"{qid}: reference_fact_ids must be among fact_ids")
    if (derived or any(f["restated"] for f in candidates["facts"])) and not draft.get("reference_text"):
        raise ValueError(f"{qid}: write reference_text: the formula of a derived value or the latest filing of a restated fact")
    q_type = _protocol_q_type(derived=derived, choice=choice, n_facts=len(fact_ids))
    if draft.get("q_type", q_type) != q_type:
        raise ValueError(f"{qid}: q_type {draft['q_type']} contradicts the protocol table, which gives {q_type}. Drop q_type")
    if derived:
        refs = [RefValue.model_validate(r) for r in draft["reference"]]
    else:
        refs = [facts[fid][-1].ref() for fid in draft.get("reference_fact_ids", fact_ids)]
    return Question(
        qid=qid,
        question=draft["question"],
        answer_type=draft.get("answer_type", "numeric"),
        reference=refs,
        reference_text=draft.get("reference_text")
        or ", ".join(([draft.get("answer_choice") or ""] if choice else []) + list(map(_ref_text, refs))),
        options=draft.get("options", []),
        answer_choice=draft.get("answer_choice"),
        q_type=q_type,
        facts=[Fact(fact_id=f["fact_id"], chunk_ids=[c["chunk_id"] for c in f["candidates"] if c["tagged"]])
               for f in candidates["facts"]],
    )


def review_data(
    drafts: Sequence[dict], by_id: dict[str, Chunk], facts: Mapping[str, Sequence[XbrlFact]], accepted: Sequence[Question]
) -> dict:
    """Provisional questions of the drafts, evidence candidates per fact, quotas over accepted plus drafts. apply_review.py builds questions.jsonl from it."""
    taken = {q.qid for q in accepted}
    chunks = list(by_id.values())
    cards, provisional, shown = [], [], set()
    for draft in drafts:
        if draft["qid"] in taken:
            raise ValueError(f"{draft['qid']}: the qid is taken. Give the draft a new qid")
        taken.add(draft["qid"])
        found = fact_candidates({"qid": draft["qid"], "fact_ids": draft["fact_ids"]}, chunks, facts)
        q = draft_question(draft, found, facts)
        provisional.append(q)
        card_facts = []
        for f in found["facts"]:
            ref = RefValue.model_validate(f["reference"])
            rows = [{"cid": c["chunk_id"], "tagged": c["tagged"], "exact": exact_mention(by_id[c["chunk_id"]].text, ref),
                     "fx": any(m in by_id[c["chunk_id"]].text for m in FX_TABLE_MARKS)} for c in f["candidates"]]
            shown.update(r["cid"] for r in rows)
            concept, period, dims, unit = f["fact_id"].split("|")
            card_facts.append({"fact_id": f["fact_id"], "concept": concept, "period": period, "dims": dims, "unit": unit,
                               "ref": f["reference"], "restated": f["restated"], "rows": rows})
        cards.append({"qid": q.qid, "stratum": stratum(q), "row": q.model_dump(), "facts": card_facts})
    return {
        "cards": cards,
        "chunks": {cid: {"doc": by_id[cid].doc, "section": by_id[cid].section, "page": by_id[cid].page, "text": by_id[cid].text}
                   for cid in sorted(shown)},
        "quotas": quota_report([*accepted, *provisional]),
    }


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mkr.data", description="Validate and annotate the dataset.")
    sub = p.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate", help="Check questions.jsonl against chunks.jsonl and facts.jsonl, report the protocol quotas")
    f = sub.add_parser("facts", help="facts.jsonl as a CSV table, one row per fact_id, for writing questions")
    f.add_argument("--out", type=Path, default=Path("data/facts.csv"))
    c = sub.add_parser("candidates", help="Chunks that state a reference value, for fact annotation")
    c.add_argument("--drafts", type=Path, required=True, help="JSONL rows with qid and fact_ids or reference")
    n = sub.add_parser("negatives", help="Fill hard_negative_ids from same-concept tagged chunks and dense pools")
    n.add_argument("--pools", type=Path, required=True)
    n.add_argument("--n", type=int, default=10)
    n.add_argument("--seed", type=int, default=42)
    for s in (v, f, c, n):
        s.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
        s.add_argument("--facts", type=Path, default=Path("data/facts.jsonl"))
    for s in (v, n):
        s.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    for s in (c, n):
        s.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    by_id = load_chunks(args.chunks)
    if args.cmd == "validate":
        questions = load_questions(args.questions, by_id)
        fact_refs(questions, args.facts)
        print(f"{len(questions)} questions valid")
        print("\n".join(quota_report(questions)))
    elif args.cmd == "facts":
        rows = fact_rows(load_facts(args.facts), by_id)
        if not rows:
            raise SystemExit(f"{args.facts} has no facts. Run python -m mkr.ingest build first")
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"{len(rows)} facts in {args.out}")
    elif args.cmd == "candidates":
        facts = load_facts(args.facts) if args.facts.exists() else {}
        chunks = list(by_id.values())
        rows = [fact_candidates(d, chunks, facts) for d in map(json.loads, _lines(args.drafts))]
        write_jsonl(args.out, rows)
        print(f"candidates for {len(rows)} drafts in {args.out}")
    else:
        pools = load_pools(args.pools)
        questions = load_questions(args.questions, by_id)
        facts = load_facts(args.facts)
        filled = [
            q.model_copy(update={"hard_negative_ids": mine_hard_negatives(q, by_id, pools[q.qid], facts, n=args.n, seed=args.seed)})
            for q in questions
        ]
        write_jsonl(args.out, (q.model_dump() for q in filled))
        short = sum(len(q.hard_negative_ids) < args.n for q in filled)
        print(f"{len(filled)} questions in {args.out}, {short} with fewer than {args.n} hard negatives")
    return 0


if __name__ == "__main__":
    sys.exit(main())
