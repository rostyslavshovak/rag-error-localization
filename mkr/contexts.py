import argparse
import csv
import random
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from mkr.data import (
    CONFLICT_FACTOR,
    Chunk,
    Fact,
    FactRef,
    Item,
    Question,
    exact_mention,
    fact_refs,
    load_chunks,
    load_pools,
    load_questions,
    mentions_reference,
    perturb,
    write_jsonl,
    write_plan,
)

SEED = 42
K_VALUES = (1, 3, 5, 10)
# Working top-k of C_ret. It lies in K_VALUES, so E1 k5_off reuses E4 ret repeat 0
# and the E4 repeats give the H1 noise floor L(5 -> 5) at no extra call.
WORKING_K = 5
RERANK_POOL = 20
NOISE_HARD = (2, 5, 10)
NOISE_RANDOM = 5
# ±20% of the mean gold chunk length
TOKEN_BAND = 0.2
POSITIONS = (1, 6)
POSITION_DISTRACTORS = 10
NOISE_E3 = (0, 2, 5, 10)
TOP_M = 3

# (query, candidate chunk IDs) to one relevance score per candidate
type Scorer = Callable[[str, Sequence[str]], Sequence[float]]
# fact_id to latest reference and tagged chunks (data.fact_refs)
type Refs = Mapping[str, FactRef]
# condition to (chunk IDs in prompt order, synthetic texts), or to a skip reason
type Defects = dict[str, tuple[list[str], dict[str, str]] | str]


def gold_ids(q: Question, by_id: dict[str, Chunk], refs: Refs) -> list[str]:
    """C_gold: a greedy cover of the facts by their chunks, in document order."""
    return cover(q.facts, by_id, refs)


def cover(facts: Sequence[Fact], by_id: dict[str, Chunk], refs: Refs) -> list[str]:
    """Greedy set cover: most uncovered facts, then most of them at full precision, then most of them tagged, then the latest filing, then the earliest chunk in it.

    Full precision puts the statement table before a rounded MD&A mention ("$19.1 billion" for 19,087 million).
    The iXBRL tag binds the number to its period and segment. An untagged MD&A table matches by value only.
    The latest filing carries the reference value (data.fact_candidates), so a restated fact shows its current value.
    """
    evidence = [set(f.chunk_ids) for f in facts]
    exact = [{cid for cid in f.chunk_ids if exact_mention(by_id[cid].text, refs[f.fact_id].value)} for f in facts]
    tagged = [refs[f.fact_id].tagged for f in facts]
    uncovered = list(range(len(facts)))

    def gain(cid: str) -> tuple[int, int, int, str, int]:
        covered = [i for i in uncovered if cid in evidence[i]]
        return (len(covered), sum(cid in exact[i] for i in covered), sum(cid in tagged[i] for i in covered),
                by_id[cid].doc, -by_id[cid].ordinal)

    picked: list[str] = []
    while uncovered:
        best = max(set().union(*(evidence[i] for i in uncovered)), key=gain)
        picked.append(best)
        uncovered = [i for i in uncovered if best not in evidence[i]]
    return doc_order(picked, by_id)


def doc_order(ids: Sequence[str], by_id: dict[str, Chunk]) -> list[str]:
    """Filing, then position in it. EDGAR names sort by date."""
    return sorted(ids, key=lambda cid: (by_id[cid].doc, by_id[cid].ordinal))


def rank(query: str, ids: Sequence[str], scorer: Scorer) -> list[str]:
    """Descending score. Ties keep the input order (dense rank)."""
    scores = scorer(query, ids)
    return [cid for _, _, cid in sorted(zip((-s for s in scores), range(len(ids)), ids, strict=True))]


def plan_e4(
    questions: Sequence[Question],
    by_id: dict[str, Chunk],
    refs: Refs,
    pools: dict[str, list[str]],
    *,
    k: int,
    exp: str = "E4",
    repeats: int = 3,
    none_repeats: int = 1,
) -> list[Item]:
    """Oracle ladder. exp="E5" with generator B gives Exp. 5. none_repeats=3 follows the pilot."""
    items = []
    for q in questions:
        states = {
            "ret": (tuple(pools[q.qid][:k]), repeats),
            "gold": (tuple(gold_ids(q, by_id, refs)), repeats),
            "none": ((), none_repeats),
        }
        for condition, (chunk_ids, n) in states.items():
            items += [Item(exp, condition, q.qid, q.prompt, r, chunk_ids) for r in range(n)]
    return items


def plan_e1(questions: Sequence[Question], pools: dict[str, list[str]], rerank: Scorer) -> list[Item]:
    items = []
    for q in questions:
        pool = pools[q.qid]
        reranked = rank(q.question, pool[:RERANK_POOL], rerank)
        for k in K_VALUES:
            items.append(Item("E1", f"k{k}_off", q.qid, q.prompt, 0, tuple(pool[:k])))
            items.append(Item("E1", f"k{k}_on", q.qid, q.prompt, 0, tuple(reranked[:k])))
    return items


def plan_e2(
    questions: Sequence[Question], by_id: dict[str, Chunk], refs: Refs, *, seed: int = SEED
) -> tuple[list[Item], list[dict]]:
    """Context defects on the y_gold = 1 base. Returns the plan and the skipped conditions."""
    items: list[Item] = []
    skipped: list[dict] = []
    for q in questions:
        for condition, built in _defects(q, by_id, refs, seed).items():
            if isinstance(built, str):
                skipped.append({"exp": "E2", "condition": condition, "qid": q.qid, "reason": built})
            else:
                chunk_ids, synthetic = built
                items.append(Item("E2", condition, q.qid, q.prompt, 0, tuple(chunk_ids), synthetic))
    return items, skipped


def _defects(q: Question, by_id: dict[str, Chunk], refs: Refs, seed: int) -> Defects:
    """Every E2 defect of one question. The insertion order is the plan order."""
    gold = gold_ids(q, by_id, refs)
    hard = q.hard_negative_ids

    def shuffled(ids: Sequence[str], condition: str) -> list[str]:
        out = list(ids)
        random.Random(f"{seed}:{q.qid}:{condition}").shuffle(out)
        return out

    def need_hard(n: int) -> str:
        return f"{len(hard)} hard negatives, need {n}"

    out: Defects = {"missing": (shuffled(hard[:2], "missing"), {}) if len(hard) >= 2 else need_hard(2)}

    if q.q_type in ("multi", "comparison") and len(q.facts) >= 2:
        if (kept := _kept_facts(q, seed)) is not None:
            out["incomplete"] = (shuffled(cover(kept, by_id, refs), "incomplete"), {})
        else:
            out["incomplete"] = "every chunk of a kept fact holds the dropped fact"

    for n in NOISE_HARD:
        name = f"noise_hard_{n}"
        out[name] = (shuffled(gold + hard[:n], name), {}) if len(hard) >= n else need_hard(n)

    noise = _random_noise(q, by_id, gold, seed)
    out[f"noise_random_{NOISE_RANDOM}"] = (shuffled(gold + noise, "noise_random"), {}) if noise else "too few random chunks"

    if synthetic := _conflicting_copies(q, by_id, gold):
        out["conflicting"] = (shuffled(gold + list(synthetic), "conflicting"), synthetic)
    else:
        out["conflicting"] = "reference value not found in evidence text"

    if len(q.facts) == 1 and len(gold) == 1:
        for p in POSITIONS:
            if len(hard) >= POSITION_DISTRACTORS:
                ids = list(hard[: POSITION_DISTRACTORS])
                ids.insert(p - 1, gold[0])
                out[f"position_{p}"] = (ids, {})
            else:
                out[f"position_{p}"] = need_hard(POSITION_DISTRACTORS)
    return out


def _kept_facts(q: Question, seed: int) -> list[Fact] | None:
    """Facts after a seeded drop of one, each with its chunks that lack the dropped fact. None when a kept fact has none."""
    dropped = random.Random(f"{seed}:{q.qid}:incomplete").choice(q.facts)
    others = [f for f in q.facts if f is not dropped]
    # A gold chunk can hold the dropped fact too, e.g. one comparison table
    kept = [[cid for cid in f.chunk_ids if cid not in dropped.chunk_ids] for f in others]
    if not all(kept):
        return None
    return [Fact(fact_id=f.fact_id, chunk_ids=ids) for f, ids in zip(others, kept, strict=True)]


def _conflicting_copies(q: Question, by_id: dict[str, Chunk], gold: Sequence[str]) -> dict[str, str]:
    """Synthetic ID to the text of a gold chunk with every reference value times CONFLICT_FACTOR."""
    copies = {}
    for cid in gold:
        text, hits = perturb(by_id[cid].text, q.reference, CONFLICT_FACTOR)
        if hits:
            copies[f"syn:{cid}"] = text
    return copies


def _random_noise(q: Question, by_id: dict[str, Chunk], gold: list[str], seed: int) -> list[str]:
    """NOISE_RANDOM chunks of similar length without evidence. Empty when too few qualify."""
    mean = sum(by_id[cid].n_tokens for cid in gold) / len(gold)
    evidence = {cid for f in q.facts for cid in f.chunk_ids}
    eligible = [
        c.chunk_id
        for c in by_id.values()
        if c.chunk_id not in evidence
        and abs(c.n_tokens - mean) <= TOKEN_BAND * mean
        and not mentions_reference(c.text, q.reference)
    ]
    if len(eligible) < NOISE_RANDOM:
        return []
    return random.Random(f"{seed}:{q.qid}:random").sample(eligible, NOISE_RANDOM)


def plan_e3(
    questions: Sequence[Question], by_id: dict[str, Chunk], refs: Refs, scorers: dict[str, Scorer]
) -> tuple[list[Item], list[dict]]:
    """Gold plus n hard negatives, ranked by each scorer, top-m to the prompt in document order.

    Document order makes Δ_rr measure the choice of chunks, not their position, and one set costs one call.
    """
    items: list[Item] = []
    skipped: list[dict] = []
    for q in questions:
        gold = gold_ids(q, by_id, refs)
        for n in NOISE_E3:
            if len(q.hard_negative_ids) < n:
                skipped.append({"exp": "E3", "condition": f"n{n}", "qid": q.qid, "reason": "too few hard negatives"})
                continue
            candidates = gold + list(q.hard_negative_ids[:n])
            for name, scorer in scorers.items():
                top = doc_order(rank(q.question, candidates, scorer)[:TOP_M], by_id)
                items.append(Item("E3", f"n{n}_{name}", q.qid, q.prompt, 0, tuple(top)))
    return items, skipped


def gold_correct(classes: Path, generator: str) -> set[str]:
    """Exp. 2 and 3 base: qids with y_gold = 1 for the generator in classes.csv."""
    with classes.open(encoding="utf-8", newline="") as f:
        return {r["qid"] for r in csv.DictReader(f) if r["generator"] == generator and r["y_gold"] == "1"}


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mkr.contexts", description="Write a context plan for one experiment.")
    p.add_argument("exp", choices=("E1", "E2", "E3", "E4", "E5"))
    p.add_argument("--questions", type=Path, default=Path("data/questions.jsonl"))
    p.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    p.add_argument("--facts", type=Path, default=Path("data/facts.jsonl"), help="Reference values for C_gold, E2-E5")
    p.add_argument("--pools", type=Path, default=Path("data/dense_top50.jsonl"), help="E1, E4, E5")
    p.add_argument("--index", type=Path, default=Path("data/qdrant"), help="E3")
    p.add_argument("--classes", type=Path, default=Path("results/classes.csv"), help="E2, E3")
    p.add_argument("--k", type=int, default=WORKING_K, help="Top-k of C_ret, E4 and E5. Fixed before the experiments")
    p.add_argument("--none-repeats", type=int, default=3, help="3, fixed after the pilot")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args(argv)

    by_id = load_chunks(args.chunks)
    questions = load_questions(args.questions, by_id)
    refs = fact_refs(questions, args.facts)
    skipped: list[dict] = []
    if args.exp in ("E4", "E5"):
        items = plan_e4(questions, by_id, refs, load_pools(args.pools), k=args.k, exp=args.exp, none_repeats=args.none_repeats)
    elif args.exp == "E1":
        # Inline: mkr.ingest imports Scorer from this module, and its imports take about 15 s. Only E1 and E3 rank.
        from mkr.ingest import ce_scorer

        items = plan_e1(questions, load_pools(args.pools), ce_scorer(by_id))
    else:
        base = gold_correct(args.classes, "A")
        if not base:
            raise SystemExit(f"{args.classes} has no question with y_gold = 1 for generator A. Run python -m mkr.analyze on the E4 journal first")
        questions = [q for q in questions if q.qid in base]
        if args.exp == "E2":
            items, skipped = plan_e2(questions, by_id, refs)
        else:
            from mkr.ingest import Index, ce_scorer, embedder

            with Index(args.index, embedder()) as index:
                scorers = {"dense": index.dense_scorer(), "ce": ce_scorer(by_id)}
                items, skipped = plan_e3(questions, by_id, refs, scorers)
    write_plan(args.out, items)
    write_jsonl(args.out.with_suffix(".skipped.jsonl"), skipped)
    print(f"{len(items)} items, {len(skipped)} skipped, plan {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
