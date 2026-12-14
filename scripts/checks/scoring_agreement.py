"""Compare the G1 or H6 labels of the answers with the scorer: weighted Cohen κ gate, sample κ, confusion table, disagreements.

Run from the repo root: python scripts/checks/scoring_agreement.py [check file].
G1 (100 pilot answers, κ 0.976): the default data/pilot/g1_check.jsonl.
H6 (50 answers of experiment 4, κ 1.000): python scripts/checks/scoring_agreement.py data/h6/h6_check.jsonl.
A check file holds one sampled card per line: id, qid, the scorer label, the check label and its note, the journal items of the card,
their number and the size of the scorer stratum the card was drawn from.
"""

import json
import random
import sys
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

# mkr is not installed: the project has no build system
sys.path.insert(0, str(Path.cwd()))
from mkr.analyze import cohen_kappa  # noqa: E402

KAPPA_MIN = 0.80  # gate G1 and H6 (thesis table 3.6)
SEED, BOOTSTRAP = 42, 2000  # thesis table 3.6
LABELS = ("correct", "wrong", "abstain", "ambiguous")
DEFAULT_CHECK = Path("data/pilot/g1_check.jsonl")
# Five G1 cards were shown with their scorer labels during labelling. The gate keeps them, κ without them is descriptive.
EXPOSED = {"g019", "g035", "g054", "g072", "g082"}

# (weight, scorer y, check y) of one card
type Weighted = tuple[float, bool, bool]


def weighted_kappa(units: Sequence[Weighted]) -> tuple[float, float]:
    """Agreement and Cohen κ on y from weighted units."""
    total = sum(w for w, _, _ in units)
    p_o = sum(w for w, s, a in units if s == a) / total
    p_s = sum(w for w, s, _ in units if s) / total
    p_a = sum(w for w, _, a in units if a) / total
    p_e = p_s * p_a + (1 - p_s) * (1 - p_a)
    return p_o, 1.0 if p_e == 1 else (p_o - p_e) / (1 - p_e)


def strata_of(cards: Sequence[Mapping]) -> dict[str, list[Weighted]]:
    """Weighted units per scorer stratum.

    Each card stands for its journal rows, scaled by the labelled share of its scorer stratum (inverse inclusion probability).
    """
    labelled = Counter(card["scorer"] for card in cards)
    strata: dict[str, list[Weighted]] = {}
    for card in cards:
        w = card["n_rows"] * card["stratum"]["units"] / labelled[card["scorer"]]
        strata.setdefault(card["scorer"], []).append((w, card["scorer"] == "correct", card["label"] == "correct"))
    return strata


def main(argv: Sequence[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    sys.stdout.reconfigure(encoding="utf-8")
    path = Path(args[0]) if args else DEFAULT_CHECK
    lines = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    key = {k["id"]: k for k in lines}
    if len(key) != len(lines):
        raise SystemExit(f"{path}: duplicate card id. Give each card its own id")
    ids = sorted(i for i, k in key.items() if k.get("label") in LABELS)
    missing = sorted(set(key) - set(ids))
    print(f"labelled {len(ids)} of {len(key)}. Missing: {', '.join(missing) or 'none'}")
    if not ids:
        raise SystemExit("no labels to compare")
    cards = [key[i] for i in ids]

    scorer3 = [card["scorer"] for card in cards]
    check3 = [card["label"] for card in cards]
    kappa = cohen_kappa([s == "correct" for s in scorer3], [a == "correct" for a in check3])
    print(f"Cohen κ, y = correct or not, over the sample: {kappa:.3f}")
    print(f"Cohen κ, three labels: {cohen_kappa(scorer3, check3):.3f}")

    strata = strata_of(cards)
    agree, kappa_w = weighted_kappa([u for units in strata.values() for u in units])
    # Stratified bootstrap over cards, B and seed as in thesis table 3.6.
    rng = random.Random(f"{SEED}:g1:kappa")
    boot = sorted(weighted_kappa([rng.choice(units) for units in strata.values() for _ in units])[1] for _ in range(BOOTSTRAP))
    low, high = boot[int(0.025 * BOOTSTRAP)], boot[int(0.975 * BOOTSTRAP) - 1]
    print(f"over all journal rows of the sampled population, weighted by stratum: agreement on y {agree:.3f}, Cohen κ on y {kappa_w:.3f}, 95% CI {low:.3f} to {high:.3f}")
    # Weighted κ gates G1 and H6 by its estimate. The CI is descriptive.
    print(f"gate G1 or H6 (weighted κ ≥ {KAPPA_MIN}): {'passed' if kappa_w >= KAPPA_MIN else 'failed'}")
    blind = [card for card in cards if card["id"] not in EXPOSED]
    if blind:
        agree_b, kappa_b = weighted_kappa([u for units in strata_of(blind).values() for u in units])
        print(f"descriptive, without {len(cards) - len(blind)} exposed cards: agreement on y {agree_b:.3f}, Cohen κ on y {kappa_b:.3f}")

    pairs = Counter(zip(scorer3, check3, strict=True))
    used = [x for x in LABELS if any(x in p for p in pairs)]
    print("\nscorer \\ check   " + "  ".join(f"{x:>9}" for x in used))
    for s in used:
        print(f"{s:>15}  " + "  ".join(f"{pairs[(s, a)]:>9}" for a in used))

    print("\ndisagreements on y")
    for card in cards:
        if (card["scorer"] == "correct") != (card["label"] == "correct"):
            print(f"{card['id']} {card['qid']} scorer={card['scorer']} check={card['label']} rows={card['n_rows']} note={card.get('note', '')!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
