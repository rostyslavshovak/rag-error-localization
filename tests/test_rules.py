import itertools
import math
import random

import pytest

from mkr.analyze import RULES, Vote, classify, shares, vote

STABLE = {0: Vote(0, 1), 1: Vote(1, 1)}
ALL_INPUTS = list(itertools.product((0, 1), repeat=4))


def _oracle(y_ret: int, e_ret: int, y_gold: int, y_none: int) -> tuple[str, str, set[str]]:
    """Classes and flags restated from their definitions in 2.5.3, independent of the table."""
    if y_ret:
        cls = "OK" if e_ret else "OK_MASKED"
    else:
        cls = ("CTX" if e_ret else "RET") if y_gold else "GEN"
    subtype = ("memory" if y_none else "check_labels") if cls == "OK_MASKED" else ""
    flags = set()
    if y_none and not y_ret:
        flags.add("HARM")
    if y_ret and not y_gold:
        flags.add("GOLD_WORSE")
    if not (y_ret or y_gold or e_ret):
        flags.add("ALSO_RET")
    return cls, subtype, flags


def _row(y_ret: int, e_ret: int, y_gold: int, y_none: int):
    return classify(
        "q", "A", ret=STABLE[y_ret], gold=STABLE[y_gold], none=STABLE[y_none], e_ret=bool(e_ret), pure_noise=True
    )


def test_table_is_complete() -> None:
    assert sorted(RULES) == sorted(ALL_INPUTS)


@pytest.mark.parametrize("inputs", ALL_INPUTS)
def test_every_row_matches_definitions(inputs: tuple[int, int, int, int]) -> None:
    row = _row(*inputs)
    cls, subtype, flags = _oracle(*inputs)
    assert row.cls == cls
    assert set(row.flags) == flags
    if cls == "OK_MASKED":
        assert row.subtype == subtype


def test_identities_hold_on_random_samples() -> None:  # (2.3), (2.4)
    rng = random.Random(42)
    for _ in range(200):
        s = shares([_row(*rng.choice(ALL_INPUTS)) for _ in range(rng.randint(1, 60))])
        assert math.isclose(1 - s["acc_ret"], s["p_RET"] + s["p_CTX"] + s["p_GEN"], abs_tol=1e-12)
        assert math.isclose(s["acc_gold"] - s["acc_ret"], s["p_RET"] + s["p_CTX"] - s["p_GW"], abs_tol=1e-12)
        assert math.isclose(1 - s["acc_gold"], s["p_GEN"] + s["p_GW"], abs_tol=1e-12)


@pytest.mark.parametrize(
    ("ys", "expected"),
    [
        ([1, 1, 1], Vote(1, 1)),
        ([1, 1, 0], Vote(1, 0)),
        ([0, 0, 1], Vote(0, 0)),
        ([1, 1], Vote(1, 1)),  # one repeat failed with an error
        ([1, 0], Vote(0, 0)),  # tie
    ],
)
def test_vote(ys: list[int], expected: Vote) -> None:
    assert vote(ys, min_ok=2) == expected


def test_majority_class_with_unstable_flag() -> None:
    row = classify(
        "q", "A", ret=vote([0, 0, 1], min_ok=2), gold=STABLE[1], none=STABLE[0], e_ret=False, pure_noise=False
    )
    assert row.cls == "RET"
    assert "UNSTABLE" in row.flags


def test_tie_gives_zero_and_unstable() -> None:
    row = classify("q", "A", ret=STABLE[0], gold=vote([1, 0], min_ok=2), none=STABLE[0], e_ret=True, pure_noise=True)
    assert row.y_gold == 0
    assert row.cls == "GEN"
    assert "UNSTABLE" in row.flags


@pytest.mark.parametrize(
    ("ret", "gold", "none"),
    [
        ([1], [1, 1, 1], [1]),  # one successful C_ret repeat
        ([1, 1, 1], [], [1]),
        ([1, 1, 1], [1, 1, 1], []),  # C_none has no successful run
    ],
)
def test_missing(ret: list[int], gold: list[int], none: list[int]) -> None:
    row = classify(
        "q",
        "A",
        ret=vote(ret, min_ok=2),
        gold=vote(gold, min_ok=2),
        none=vote(none, min_ok=1),
        e_ret=True,
        pure_noise=True,
    )
    assert row.cls == "MISSING"


def test_missing_pairs_leave_the_denominator() -> None:
    missing = classify("q", "A", ret=None, gold=STABLE[1], none=STABLE[1], e_ret=True, pure_noise=True)
    assert shares([missing, _row(1, 1, 1, 1)])["n"] == 1


@pytest.mark.parametrize(("pure", "subtype"), [(True, "pure_noise"), (False, "noise_or_worse_chunk")])
def test_ctx_subtype(pure: bool, subtype: str) -> None:
    row = classify("q", "A", ret=STABLE[0], gold=STABLE[1], none=STABLE[0], e_ret=True, pure_noise=pure)
    assert (row.cls, row.subtype) == ("CTX", subtype)
