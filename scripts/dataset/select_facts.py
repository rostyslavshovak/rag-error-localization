"""Seeded fact selection for the 80 main questions (thesis appendix 2).

Run from the repo root: python scripts/dataset/select_facts.py. Reads data/facts.csv, data/pilot/questions.jsonl and
data/review_skips.jsonl (one {"key", "code", "note"} per line, review code R1 to R4). Writes data/selection.jsonl in selection
order: every candidate the cells visited, taken or skipped with its code. A review skip reruns the script.
"""

import csv
import json
import random
import sys
from collections import Counter
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

# mkr is not installed: the project has no build system
sys.path.insert(0, str(Path.cwd()))
from mkr.data import MEMORY_FROM, Fact, Question, Stratum, stratum  # noqa: E402

SEED = 42
# (type, stratum, count), processed in this order (protocol quota table)
CELLS = [
    ("choice", "memory", 3), ("choice", "recent", 4), ("choice", "older", 1),
    ("derived", "memory", 2), ("derived", "recent", 4), ("derived", "older", 1),
    ("multi", "memory", 5), ("multi", "recent", 7), ("multi", "older", 3),
    ("single", "memory", 16), ("single", "recent", 24), ("single", "older", 10),
]
GROUP_CAP = {"statements": 30, "segments": 14, "notes": 36}
NOTE_CAP = 6
SECTION_CAP = 25
CONCEPT_CAP = 2
MIN_BASE = 1e8
FIRST_QID = 21
CHOICE_LABELS = {
    "StatementBusinessSegmentsAxis": {
        "NorthAmericaSegmentMember": "North America", "InternationalSegmentMember": "International",
        "AmazonWebServicesSegmentMember": "AWS",
    },
    # Seven product lines. ProductMember and ServiceMember split the same sales another way.
    "ProductOrServiceAxis": {
        "OnlineStoresMember": "online stores", "PhysicalStoresMember": "physical stores",
        "ThirdPartySellerServicesMember": "third-party seller services", "AdvertisingServicesMember": "advertising services",
        "AdvertisingMember": "advertising services", "SubscriptionServicesMember": "subscription services",
        "AmazonWebServicesMember": "AWS", "OtherServicesMember": "other",
    },
}

# one row of data/facts.csv
type Row = dict[str, str]
# concept, dims and unit: the same line item in every period
type Series = tuple[str, str, str]


def eligible(r: Row) -> bool:
    return (r["unit"] == "iso4217:USD" and not r["restated"] and not r["concept"].startswith("dei:")
            and "Forecast" not in r["dims"] and r["dims"].count("=") <= 1 and abs(float(r["value"])) * 10 ** int(r["scale"]) >= MIN_BASE)


def days(period: str) -> tuple[date, date]:
    start, _, end = period.partition("/")
    return date.fromisoformat(start), date.fromisoformat(end or start)


def series(r: Row) -> Series:
    return r["concept"], r["dims"], r["unit"]


def earlier(r: Row, cell_stratum: str, by_series: dict[Series, list[Row]]) -> Row | None:
    """Second period of a pair: one year earlier, or in the memory stratum the nearest earlier 2026 period without overlap."""
    start, end = days(r["period"])
    length = (end - start).days
    if cell_stratum != "memory":
        shifted = "/".join(d.replace(year=d.year - 1).isoformat() for d in (start, end)) if "/" in r["period"] else start.replace(year=start.year - 1).isoformat()
        return next((x for x in by_series[series(r)] if x["period"] == shifted), None)
    fits = [x for x in by_series[series(r)] if ("/" in x["period"]) == ("/" in r["period"])
            and abs((days(x["period"])[1] - days(x["period"])[0]).days - length) <= 3
            and days(x["period"])[1].isoformat() >= MEMORY_FROM and days(x["period"])[1] < (start if "/" in r["period"] else end)]
    return max(fits, key=lambda x: x["period"], default=None)


def question_stratum(fact_ids: list[str]) -> Stratum:
    return stratum(Question.model_construct(facts=[Fact.model_construct(fact_id=f) for f in fact_ids]))


def group(section: str) -> str:
    if section.startswith("Item: FINANCIAL STATEMENTS"):
        return "statements"
    if section == "Note: SEGMENT INFORMATION":
        return "segments"
    return "notes"


def build(kind: str, cell_stratum: str, r: Row, rng: random.Random, rows: list[Row], by_series: dict[Series, list[Row]]) -> dict | str:
    """Question skeleton for one anchor fact, or a skip code."""
    if kind == "single":
        return {"fact_ids": [r["fact_id"]], "reference_fact_ids": [r["fact_id"]]}
    if kind in ("multi", "derived"):
        e = earlier(r, cell_stratum, by_series)
        if e is None or e["scale"] != r["scale"]:
            return "S3"
        out = {"fact_ids": [e["fact_id"], r["fact_id"]]}
        if kind == "multi":
            return out | {"reference_fact_ids": out["fact_ids"]}
        diff = float(r["value"]) - float(e["value"])
        if diff == 0:
            return "S3"
        return out | {"direction": "increase" if diff > 0 else "decrease", "reference": [
            {"value": round(abs(diff), 6), "scale": 10.0 ** int(r["scale"]), "unit": "USD", "period": f"{e['period']} to {r['period']}"}]}
    axis, _, _ = r["dims"].partition("=")
    labels = CHOICE_LABELS[axis]
    members = [x for x in rows if x["concept"] == r["concept"] and x["period"] == r["period"] and x["unit"] == r["unit"]
               and x["dims"].partition("=")[0] == axis and x["dims"].partition("=")[2] in labels]
    if len({labels[x["dims"].partition("=")[2]] for x in members}) != len(set(labels.values())):
        return "S3"
    members.sort(key=lambda x: x["fact_id"])
    direction = rng.choice(["highest", "lowest"])
    best = (max if direction == "highest" else min)(members, key=lambda x: float(x["value"]))
    return {"fact_ids": [x["fact_id"] for x in members], "reference_fact_ids": [best["fact_id"]], "direction": direction,
            "options": [labels[x["dims"].partition("=")[2]] for x in members], "answer_choice": labels[best["dims"].partition("=")[2]],
            "anchor": best["fact_id"]}


def pool(rows: list[Row], kind: str, cell_stratum: str, rng: random.Random) -> list[Row]:
    """Eligible anchors of one cell in seeded order. The shuffle is the first draw of the cell rng."""
    if kind == "choice":
        found = [r for r in rows if r["dims"].partition("=")[0] in CHOICE_LABELS and r["dims"].partition("=")[2] in CHOICE_LABELS[r["dims"].partition("=")[0]]
                 and eligible(r) and r["stratum"] == cell_stratum]
    else:
        found = [r for r in rows if eligible(r) and r["stratum"] == cell_stratum]
    found.sort(key=lambda r: r["fact_id"])
    rng.shuffle(found)
    return found


@dataclass(slots=True)
class Tally:
    """Facts taken so far and the counts that the caps bound. The pilot questions count as taken."""

    used: set[str]
    pilot_sections: Counter[str]
    section_n: Counter[str]
    group_n: Counter[str] = field(default_factory=Counter)
    concept_n: Counter[str] = field(default_factory=Counter)

    def skip_code(self, q: dict, anchor: Row, cell_stratum: str, by_id: dict[str, Row], review_skips: dict[str, str]) -> str | None:
        g = group(anchor["section"])
        if set(q["fact_ids"]) & self.used:
            return "S5"
        if not all(eligible(by_id[f]) for f in q["fact_ids"]):
            return "S6"
        if question_stratum(q["fact_ids"]) != cell_stratum:
            return "S4"
        if self.concept_n[anchor["concept"]] >= CONCEPT_CAP:
            return "S2"
        section = anchor["section"]
        if (self.group_n[g] >= GROUP_CAP[g] or self.section_n[section] >= SECTION_CAP
                or (g == "notes" and self.section_n[section] - self.pilot_sections[section] >= NOTE_CAP)):
            return "S1"
        return review_skips.get(anchor["fact_id"])

    def take(self, q: dict, anchor: Row) -> None:
        self.used.update(q["fact_ids"])
        self.group_n[group(anchor["section"])] += 1
        self.section_n[anchor["section"]] += 1
        self.concept_n[anchor["concept"]] += 1


def select(rows: list[Row], pilot_qs: list[dict], review_skips: dict[str, str]) -> tuple[list[dict], Tally]:
    """Selection log in visit order, with a qid on every taken entry."""
    by_id = {r["fact_id"]: r for r in rows}
    by_series: dict[Series, list[Row]] = {}
    for r in rows:
        by_series.setdefault(series(r), []).append(r)
    pilot_sections = Counter(by_id[q["facts"][0]["fact_id"]]["section"] for q in pilot_qs)
    tally = Tally({f["fact_id"] for q in pilot_qs for f in q["facts"]}, pilot_sections, Counter(pilot_sections))
    log: list[dict] = []
    for kind, cell_stratum, need in CELLS:
        rng = random.Random(f"{SEED}:{kind}:{cell_stratum}")
        taken = 0
        seen_groups: set[tuple[str, str, str]] = set()
        for r in pool(rows, kind, cell_stratum, rng):
            if taken == need:
                break
            if kind == "choice":
                key3 = (r["concept"], r["period"], r["dims"].partition("=")[0])
                if key3 in seen_groups:
                    continue
                seen_groups.add(key3)
            q = build(kind, cell_stratum, r, rng, rows, by_series)
            entry = {"cell": f"{kind}/{cell_stratum}", "anchor": r["fact_id"], "concept": r["concept"], "section": r["section"]}
            if isinstance(q, str):
                log.append(entry | {"status": "skip", "code": q})
                continue
            anchor = by_id[q.get("anchor", r["fact_id"])]
            # entry["anchor"] is r's fact_id already, and a choice q replaces it with the option fact it asks for
            entry |= {"section": anchor["section"]} | q
            if code := tally.skip_code(q, anchor, cell_stratum, by_id, review_skips):
                log.append(entry | {"status": "skip", "code": code})
                continue
            taken += 1
            tally.take(q, anchor)
            log.append(entry | {"status": "take"})
        if taken < need:
            raise SystemExit(f"cell {kind}/{cell_stratum}: {taken} of {need} after the whole pool. Revise the protocol allocation")
    for i, e in enumerate(x for x in log if x["status"] == "take"):
        e["qid"] = f"q{FIRST_QID + i:03d}"
    return log, tally


def main() -> int:
    with Path("data/facts.csv").open(encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    pilot_qs = [json.loads(line) for line in Path("data/pilot/questions.jsonl").read_text(encoding="utf-8").splitlines()]
    skips_path = Path("data/review_skips.jsonl")
    review_skips = {s["key"]: s["code"] for s in map(json.loads, skips_path.read_text(encoding="utf-8").splitlines())} if skips_path.exists() else {}
    log, tally = select(rows, pilot_qs, review_skips)
    Path("data/selection.jsonl").write_text("".join(json.dumps(e, ensure_ascii=False) + "\n" for e in log), encoding="utf-8")
    takes = [e for e in log if e["status"] == "take"]
    print(f"{len(takes)} taken, {len(log) - len(takes)} skipped: {dict(Counter(e['code'] for e in log if e['status'] == 'skip'))}")
    print("groups", dict(tally.group_n), "sections", dict(Counter(e["section"] for e in takes)))
    return 0


if __name__ == "__main__":
    sys.exit(main())
