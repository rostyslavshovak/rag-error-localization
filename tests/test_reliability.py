import itertools

from mkr.analyze import RULES
from scripts.checks.reliability import own_class


def test_own_class_matches_the_classification_table() -> None:
    # own_class takes no y_none: C_none sets subtypes and flags only, never the class
    for y_ret, e_ret, y_gold, y_none in itertools.product((0, 1), repeat=4):
        cls, _, flags = RULES[(y_ret, e_ret, y_gold, y_none)]
        expected = "JOINT" if "ALSO_RET" in flags else cls
        assert own_class(y_ret, e_ret, y_gold) == expected
