import math

from mkr.analyze import cohen_kappa
from scripts.checks.scoring_agreement import strata_of, weighted_kappa

SCORER = [True, True, False, True, False, False, True, False]
CHECK = [True, False, False, True, False, True, True, False]


def test_weighted_kappa_with_equal_weights_is_cohen_kappa() -> None:
    agree, kappa = weighted_kappa([(1.0, s, a) for s, a in zip(SCORER, CHECK, strict=True)])
    assert agree == 6 / 8
    assert math.isclose(kappa, cohen_kappa(SCORER, CHECK))
    _, scaled = weighted_kappa([(3.0, s, a) for s, a in zip(SCORER, CHECK, strict=True)])
    assert math.isclose(scaled, kappa)


def test_weighted_kappa_uses_both_marginals() -> None:
    # p_o = 2/3, p_s = 2/3, p_a = 1/3, p_e = 4/9: κ = (2/3 - 4/9) / (5/9) = 0.4
    agree, kappa = weighted_kappa([(1.0, True, True), (1.0, True, False), (1.0, False, False)])
    assert math.isclose(agree, 2 / 3)
    assert math.isclose(kappa, 0.4)
    # Weights count: p_o = 4/5, p_s = 4/5, p_a = 3/5, p_e = 0.56, κ = 6/11
    _, weighted = weighted_kappa([(3.0, True, True), (1.0, True, False), (1.0, False, False)])
    assert math.isclose(weighted, 6 / 11)


def test_weighted_kappa_of_one_label_on_both_sides_is_1() -> None:
    assert weighted_kappa([(1.0, True, True), (2.0, True, True)]) == (1.0, 1.0)


def test_strata_weight_each_card_by_the_inverse_inclusion_probability() -> None:
    cards = [
        {"scorer": "correct", "label": "correct", "n_rows": 2, "stratum": {"units": 10}},
        {"scorer": "correct", "label": "wrong", "n_rows": 1, "stratum": {"units": 10}},
        {"scorer": "abstain", "label": "abstain", "n_rows": 3, "stratum": {"units": 4}},
    ]
    strata = strata_of(cards)
    assert strata == {
        "correct": [(10.0, True, True), (5.0, True, False)],
        "abstain": [(12.0, False, False)],
    }
    # The seeded bootstrap draws strata in this order
    assert list(strata) == ["correct", "abstain"]
