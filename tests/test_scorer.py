import math
import random

import pytest
from pydantic import ValidationError

from mkr.analyze import Score, score_choice, score_numeric
from mkr.data import Fact, Question, RefValue, exact_mention, matches, parse_tokens, surface_match

AWS_OI = [RefValue(value=24631, scale=1e6, unit="USD", period="FY2023")]
SEGMENTS = ["North America", "International", "AWS"]


def _structured(values: list[dict], abstain: bool = False, choice: str | None = None) -> dict:
    return {"answer": "text", "choice": choice, "values": values, "abstain": abstain}


def _choice(**overrides) -> Question:
    fields = {
        "qid": "c1",
        "question": "Which segment had the highest operating income in 2023, and how much was it?",
        "answer_type": "choice",
        "reference": AWS_OI,
        "reference_text": "AWS, $24.6 billion",
        "options": SEGMENTS,
        "answer_choice": "AWS",
        "q_type": "comparison",
        "facts": [Fact(fact_id="f1", chunk_ids=["e1"])],
    }
    return Question(**(fields | overrides))


@pytest.mark.parametrize(
    "text",
    [
        "ANSWER: $24.6 billion",
        "ANSWER: 24,631 million",
        "ANSWER: $24,631",  # bare number in the reference scale
        "**ANSWER:** 24.6B",
        "AWS operating income was $24.6 billion in fiscal 2023.",  # fallback, year ignored
        "Operating income for the year ended December 31, 2023 was $24.6 billion.",
    ],
)
def test_correct_numeric_forms(text: str) -> None:
    assert score_numeric(None, text, AWS_OI) is Score.CORRECT


@pytest.mark.parametrize("text", ["ANSWER: $22.8 billion", "ANSWER: 24.6", "ANSWER: 24.6%", "ANSWER: none"])
def test_wrong_numeric_forms(text: str) -> None:
    assert score_numeric(None, text, AWS_OI) is Score.WRONG


def test_structured_values_scale_and_unit() -> None:
    parsed = _structured([{"value": 24.6, "scale": "billion", "unit": "USD", "period": "FY2023"}])
    assert score_numeric(parsed, "", AWS_OI) is Score.CORRECT
    assets = [RefValue(value=1095689, scale=1e6, unit="USD")]
    trillion = _structured([{"value": 1.095689, "scale": "trillion", "unit": "USD", "period": "Q2 2026"}])
    assert score_numeric(trillion, "", assets) is Score.CORRECT


@pytest.mark.parametrize(
    ("parsed", "text"),
    [
        (_structured([], abstain=True), ""),
        (None, "The filing does not say.\nANSWER: INSUFFICIENT_CONTEXT"),
        (None, "ANSWER: insufficient_context"),
        (None, "ANSWER: INSUFFICIENT_CONTEXT."),
    ],
)
def test_abstain(parsed: dict | None, text: str) -> None:
    assert score_numeric(parsed, text, AWS_OI) is Score.ABSTAIN


def test_unparsed_text_with_several_numbers_is_ambiguous() -> None:
    text = "AWS earned $24.6 billion in 2023, up from $22.8 billion in 2022."
    assert score_numeric(None, text, AWS_OI) is Score.AMBIGUOUS


def test_answer_line_wins_over_reasoning_numbers() -> None:
    text = "2022 was $22.8 billion and 2023 was $24.6 billion.\nANSWER: $24.6 billion"
    assert score_numeric(None, text, AWS_OI) is Score.CORRECT


def test_extra_values_in_answer_line_are_a_hedge() -> None:
    assert score_numeric(None, "ANSWER: $24.6 billion | $30 billion", AWS_OI) is Score.AMBIGUOUS


def test_two_value_reference() -> None:
    refs = [
        RefValue(value=24631, scale=1e6, unit="USD", period="FY2023"),
        RefValue(value=22841, scale=1e6, unit="USD", period="FY2022"),
    ]
    assert score_numeric(None, "ANSWER: $24.6 billion | $22.8 billion", refs) is Score.CORRECT
    assert score_numeric(None, "ANSWER: $24.6 billion | $20.1 billion", refs) is Score.WRONG
    assert score_numeric(None, "ANSWER: $24.6 billion", refs) is Score.WRONG


def test_percent_uses_absolute_points() -> None:
    refs = [RefValue(value=12.5, unit="%")]
    assert score_numeric(None, "ANSWER: 12.56%", refs) is Score.CORRECT
    assert score_numeric(None, "ANSWER: 12.7%", refs) is Score.WRONG
    assert score_numeric(None, "ANSWER: $12.5 billion", refs) is Score.WRONG


def test_parentheses_negative_keeps_magnitude() -> None:
    refs = [RefValue(value=-2722, scale=1e6, unit="USD")]
    assert score_numeric(None, "ANSWER: $(2,722) million", refs) is Score.CORRECT


@pytest.mark.parametrize(
    ("value", "scale", "ref", "expected"),
    [
        (709.8, "billion", RefValue(value=716924, scale=1e6, unit="USD"), Score.WRONG),  # G1 g072: within EPS, 71 units off
        (709.78, "billion", RefValue(value=716924, scale=1e6, unit="USD"), Score.WRONG),
        (637.9, "billion", RefValue(value=637959, scale=1e6, unit="USD"), Score.CORRECT),  # truncation
        (85.6, "billion", RefValue(value=85622, scale=1e6, unit="USD"), Score.CORRECT),
        (17, "billion", RefValue(value=16.9, scale=1e9, unit="USD"), Score.CORRECT),  # 2 significant digits
        (717000, "million", RefValue(value=716924, scale=1e6, unit="USD"), Score.CORRECT),  # trailing zeros
        (5.772000000000006, "billion", RefValue(value=5772, scale=1e6, unit="USD"), Score.CORRECT),  # float noise
        (float("inf"), "billion", RefValue(value=5772, scale=1e6, unit="USD"), Score.WRONG),
    ],
)
def test_amount_needs_its_stated_precision(value: float, scale: str, ref: RefValue, expected: Score) -> None:
    parsed = _structured([{"value": value, "scale": scale, "unit": "USD", "period": "FY2025"}])
    assert score_numeric(parsed, "", [ref]) is expected


def test_text_amount_needs_its_stated_precision() -> None:
    refs = [RefValue(value=716924, scale=1e6, unit="USD")]
    assert score_numeric(None, "ANSWER: $709.8 billion", refs) is Score.WRONG
    assert score_numeric(None, "ANSWER: $716.9 billion", refs) is Score.CORRECT
    assert score_numeric(None, "ANSWER: $717 billion", refs) is Score.CORRECT


def test_scorer_accepts_every_rounded_mention_that_surface_match_accepts() -> None:
    # Rounded evidence in C_gold never yields a false GEN. Scope: scale word, money, 3+ significant digits.
    rng = random.Random(42)
    checked = 0
    for _ in range(2000):
        ref = RefValue(value=rng.randint(1000, 999999), scale=1e6, unit="USD")
        billions = ref.value / 1000
        texts = [f"${billions:.{d}f} billion" for d in range(4)] + [f"${math.floor(billions * 10) / 10:.1f} billion"]
        for t in (t for text in texts for t in parse_tokens(text)):
            if t.quantity.scale is not None and t.sig_digits >= 3 and surface_match(t, ref):
                checked += 1
                assert matches(t.quantity, ref), (t, ref)
    assert checked > 2000


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("Total 24,631", True),  # table cell, scale in a far header
        ("$24.6 billion", True),  # rounded prose
        ("24.7 billion", False),
        ("24,630", False),
        ("fiscal 2023", False),  # year
        ("Q4", False),
    ],
)
def test_surface_match(text: str, expected: bool) -> None:
    assert any(surface_match(t, AWS_OI[0]) for t in parse_tokens(text)) is expected


def test_bare_number_matches_only_at_full_table_precision() -> None:
    aws_sales = RefValue(value=107556, scale=1e6, unit="USD")
    assert not any(surface_match(t, aws_sales) for t in parse_tokens("Interest on lease liabilities | 72 | 108 | 143"))
    assert any(surface_match(t, aws_sales) for t in parse_tokens("AWS | 90,757 | 107,556"))
    assert any(surface_match(t, aws_sales) for t in parse_tokens("AWS sales were $107.6 billion"))
    unrecognized = RefValue(value=16.9, scale=1e9, unit="USD")
    assert any(surface_match(t, unrecognized) for t in parse_tokens("Unrecognized cost | 16.9"))


@pytest.mark.parametrize(
    ("text", "ref", "expected"),
    [
        ("Provision | (9,265) | (19,087)", RefValue(value=19087, scale=1e6, unit="USD"), True),
        ("$19,087 million", RefValue(value=19087, scale=1e6, unit="USD"), True),
        ("$19.1 billion", RefValue(value=19087, scale=1e6, unit="USD"), False),
        ("$16.9 billion", RefValue(value=16.9, scale=1e9, unit="USD"), True),  # the tag itself is rounded
        ("margin 12.43%", RefValue(value=12.43, unit="%"), True),
        ("margin 12.4%", RefValue(value=12.43, unit="%"), False),
    ],
)
def test_exact_mention(text: str, ref: RefValue, expected: bool) -> None:
    assert exact_mention(text, ref) is expected


def test_few_significant_digits_never_match() -> None:
    ref = RefValue(value=1, scale=1e9, unit="USD")
    assert not any(surface_match(t, ref) for t in parse_tokens("$1 billion and 1,000 million"))


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("ANSWER: AWS | $24.6 billion", Score.CORRECT),
        ("ANSWER: aws | 24,631 million", Score.CORRECT),
        ("ANSWER: AWS | $20 billion", Score.WRONG),  # right option, wrong value
        ("ANSWER: North America | $24.6 billion", Score.WRONG),
        ("ANSWER: AWS or North America | $24.6 billion", Score.AMBIGUOUS),
        ("ANSWER: the cloud segment", Score.WRONG),
        ("ANSWER: INSUFFICIENT_CONTEXT", Score.ABSTAIN),
    ],
)
def test_choice_needs_the_option_and_the_value(text: str, expected: Score) -> None:
    assert score_choice(None, text, _choice()) is expected


def test_structured_choice_field() -> None:
    value = {"value": 24.6, "scale": "billion", "unit": "USD", "period": "FY2023"}
    assert score_choice(_structured([value], choice="AWS"), "", _choice()) is Score.CORRECT
    assert score_choice(_structured([value], choice="International"), "", _choice()) is Score.WRONG
    assert score_choice(_structured([], abstain=True), "", _choice()) is Score.ABSTAIN


def test_choice_without_a_value_needs_four_options() -> None:
    with pytest.raises(ValidationError, match="4 or more options"):
        _choice(reference=[])
    q = _choice(reference=[], options=[*SEGMENTS, "Other"])
    assert score_choice(None, "ANSWER: AWS", q) is Score.CORRECT


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"options": ["AWS", "AWS International", "North America"]}, "contains another option"),
        ({"answer_choice": "Europe"}, "answer_choice among them"),
        ({"answer_type": "numeric"}, "choice answers only"),
    ],
)
def test_invalid_choice_questions_are_rejected(overrides: dict, message: str) -> None:
    with pytest.raises(ValidationError, match=message):
        _choice(**overrides)
