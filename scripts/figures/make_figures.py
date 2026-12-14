"""Draw the ten result figures of Chapter 4 from the result tables: python scripts/figures/make_figures.py (from the repo root).

Run it after `python -m mkr.analyze` and `python scripts/exploratory/explore.py tables`. It writes <name>.png (600 dpi) and <name>.pdf
into results/figures/. The labels are English, and every number comes from the CSV files in results/.
The thesis prints the same figures with Ukrainian labels.

  e1_evidence  figure 4.1   share of questions with evidence against the number of chunks k
  e1_accuracy  figure 4.2   answer accuracy against k, without and with reranking
  e2_evidence  figure 4.4   answers of generator A to contexts with a defect of the evidence
  e2_noise     figure 4.5   loss of correct answers from added chunks
  ladder       figure 4.8   accuracy of generators A and B in the three context states
  error_sources figure 4.9  wrong answers of generators A and B by source: retrieval, context, generation
  gate         figure 4.13  answers by evidence in the context and by correctness
  repair       figure 4.15  retrieval-error questions that a change of the system gives the evidence back
  forecast     figure 4.16  measured accuracy against the accuracy predicted by formula (2.11)
  verdicts     figure 4.17  estimates of hypotheses H1 to H5 against their refutation thresholds
"""

import csv
import re
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

# mkr is not installed: the project has no build system
sys.path.insert(0, str(Path.cwd()))
from mkr.analyze import wilson  # noqa: E402

RESULTS = Path("results")
OUT = RESULTS / "figures"
# 165 mm: the text width of the thesis page. No bbox trimming, so the figures keep their size and font size in Word
WIDTH = 6.5
DPI = 600
FONT = "Times New Roman"
# Blue and orange differ in lightness as well as in hue, so grey print keeps two tones
BLUE, ORANGE, GREEN = "#1f63b8", "#f0843c", "#128a60"
INK, MUTED, RULE, PALE, SOLID_TEXT = "#0b0b0b", "#52514e", "#b8b5ac", "#e4e3df", "#ffffff"
GENERATOR_COLORS = {"A": "#52514e", "B": "#c9c7c0"}
# Two encodings per series: grey print loses the hue, the marker and dash stay
DENSE = {"color": BLUE, "marker": "o", "linestyle": "-"}
RERANK = {"color": ORANGE, "marker": "s", "linestyle": "--"}
K_VALUES = (1, 3, 5, 10)
SECOND = 9.5
HALF_LINE = 5.7  # half the pitch of a 9.5 pt line, in points

STYLE = {
    "font.family": [FONT, "DejaVu Sans"],
    "font.size": 10,
    "axes.titlesize": 10,
    "axes.labelsize": 10,
    "xtick.labelsize": 9.5,
    "ytick.labelsize": 9.5,
    "legend.fontsize": 9.5,
    # Variables stay italic, as in the thesis formulas
    "mathtext.fontset": "custom",
    "mathtext.rm": FONT,
    "mathtext.it": f"{FONT}:italic",
    "mathtext.bf": f"{FONT}:bold",
    "mathtext.default": "it",
    "axes.edgecolor": RULE,
    "axes.labelcolor": INK,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": False,
    "xtick.color": MUTED,
    "ytick.color": MUTED,
    "legend.frameon": False,
    "lines.linewidth": 2,
    "lines.markersize": 7,
    "figure.constrained_layout.use": True,
    "figure.dpi": 100,
    # TrueType in the PDF: the text stays searchable
    "pdf.fonttype": 42,
}


def rows(name: str) -> list[dict[str, str]]:
    path = RESULTS / name
    if not path.exists():
        raise SystemExit(f"{path} is missing. Run python -m mkr.analyze and python scripts/exploratory/explore.py tables.")
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def fmt(value: float, digits: int = 1) -> str:
    """Decimal point and true minus."""
    return f"{round(value, digits) + 0.0:.{digits}f}".replace("-", "−")


def pct(value: str | float) -> float:
    return float(value) * 100


def whiskers(values: Sequence[float], lows: Sequence[float], highs: Sequence[float]) -> list[list[float]]:
    # CSV rounding can put a bound past its estimate by 5e-5, and errorbar rejects a negative length
    return [[max(v - lo, 0.0) for v, lo in zip(values, lows, strict=True)], [max(hi - v, 0.0) for v, hi in zip(values, highs, strict=True)]]


def top_legend(fig: plt.Figure, ncols: int) -> None:
    fig.legend(loc="outside upper center", ncols=ncols)


def e1_cells(reranker: str) -> list[dict[str, str]]:
    table = {r["condition"]: r for r in rows("e1.csv")}
    return [table[f"k{k}_{reranker}"] for k in K_VALUES]


def spaced(text: str) -> str:
    """Digit groups from five digits: 2244, 16,924."""
    return re.sub(r"(?<!\d)(\d{2,3})(\d{3})(?!\d)", r"\1,\2", text)


def ink_names(ax: plt.Axes, axis: str = "y") -> None:
    """Category names in ink. A second line in parentheses, as ($n$ = 96), becomes a muted line under the name."""
    which = ax.yaxis if axis == "y" else ax.xaxis
    labels = [spaced(label.get_text()) for label in which.get_ticklabels()]
    ax.tick_params(axis=axis, labelcolor=INK)
    if not any("\n(" in label for label in labels):
        return
    tick = which.get_major_ticks()[0]
    pad = tick.get_pad() + tick.get_tick_padding()
    positions = which.get_ticklocs()
    which.set_ticks(positions, [""] * len(labels))
    for position, label in zip(positions, labels, strict=True):
        name, _, second = label.partition("\n")
        second = second.strip("()")
        # One line keeps the centre of the tick, two lines stand half a pitch above and under it
        up = HALF_LINE if second else 0.0
        if axis == "y":
            place = {"xy": (0, position), "xycoords": ax.get_yaxis_transform(), "ha": "right"}
            ax.annotate(name, xytext=(-pad, up), textcoords="offset points", va="center", fontsize=9.5, color=INK, **place)
            if second:
                ax.annotate(second, xytext=(-pad, -up), textcoords="offset points", va="center", fontsize=9.5, color=MUTED, **place)
        else:
            place = {"xy": (position, 0), "xycoords": ax.get_xaxis_transform(), "ha": "center"}
            ax.annotate(name, xytext=(0, -pad), textcoords="offset points", va="top", fontsize=9.5, color=INK, **place)
            if second:
                ax.annotate(second, xytext=(0, -pad - 2 * HALF_LINE), textcoords="offset points", va="top", fontsize=9.5, color=MUTED, **place)


def restyled(build: Callable[[], plt.Figure], *, y: bool = True, x: bool = False, digits: bool = False) -> Callable[[], plt.Figure]:
    """Category names in ink, and optionally thousands with a space in the text inside the axes."""
    def make() -> plt.Figure:
        fig = build()
        if digits:
            for ax in fig.axes:
                for text in ax.texts:
                    text.set_text(spaced(text.get_text()))
        for ax in fig.axes:
            if y:
                ink_names(ax, "y")
            if x:
                ink_names(ax, "x")
        return fig
    return make


def k_scale(ax: plt.Axes, values: tuple[int, ...], label: str) -> None:
    """Numeric axis: the distance between two marks is the difference of their values."""
    ax.set_xticks(values, [str(v) for v in values])
    ax.set_xlim(min(values) - 0.7, max(values) + 0.7)
    ax.set_xlabel(label)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))


def e1_evidence() -> plt.Figure:
    fig, ax = plt.subplots(figsize=(WIDTH, 2.9))
    for reranker, style, label, va, shift in (("off", DENSE, "without reranking", "top", -9), ("on", RERANK, "with reranking", "bottom", 7)):
        values = [pct(c["e"]) for c in e1_cells(reranker)]
        ax.plot(K_VALUES, values, label=label, **style)
        for k, v in zip(K_VALUES, values, strict=True):
            ax.annotate(fmt(v, 0), (k, v), xytext=(0, shift), textcoords="offset points", ha="center", va=va, fontsize=9.5, color=INK)
    k_scale(ax, K_VALUES, "Number of chunks in the context, $k$")
    ax.set_ylim(0, 103)
    ax.set_ylabel("Questions with evidence, %")
    top_legend(fig, 2)
    return fig


def e1_accuracy() -> plt.Figure:
    """Two lines with Wilson whiskers. The lower series has its values under the whiskers, the upper series above them."""
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    for (reranker, style, label), offset, side in zip((("off", DENSE, "without reranking"), ("on", RERANK, "with reranking")), (-0.09, 0.09), (-1, 1), strict=True):
        cells = e1_cells(reranker)
        values, lows, highs = ([pct(c[key]) for c in cells] for key in ("acc", "acc_low", "acc_high"))
        xs = [k + offset for k in K_VALUES]
        ax.errorbar(xs, values, yerr=whiskers(values, lows, highs), capsize=3, elinewidth=1, label=label, **style)
        for x, value, end in zip(xs, values, lows if side < 0 else highs, strict=True):
            ax.annotate(fmt(value, 0), (x, end), xytext=(0, 5 * side), textcoords="offset points", ha="center", va="top" if side < 0 else "bottom", fontsize=9.5, color=INK)
    k_scale(ax, K_VALUES, "Number of chunks in the context, $k$")
    ax.set_ylim(0, 103)
    ax.set_ylabel("Answer accuracy, %")
    top_legend(fig, 2)
    return fig


def e2_evidence() -> plt.Figure:
    table = {r["condition"]: r for r in rows("e2.csv")}
    conditions = (("missing", "missing evidence"), ("incomplete", "incomplete evidence"), ("conflicting", "conflicting evidence"))
    parts = (("wrong", ORANGE, INK, "wrong answer"), ("abstain", BLUE, SOLID_TEXT, "refusal"), ("correct", PALE, INK, "correct answer"))
    fig, ax = plt.subplots(figsize=(WIDTH, 2.7))
    left = [0.0] * len(conditions)
    for key, color, ink, label in parts:
        widths = [pct(table[name][key]) for name, _ in conditions]
        ax.barh(range(len(conditions)), widths, left=left, color=color, edgecolor="white", linewidth=1, height=0.62, label=label)
        for i, w in enumerate(widths):
            if w >= 4:
                ax.text(left[i] + w / 2, i, f"{fmt(w, 0)} %", ha="center", va="center", fontsize=9.5, color=ink)
            elif w:
                if key != parts[-1][0]:
                    raise SystemExit(f"e2_evidence: the narrow part {key} is not the last one. Give it a place for its value.")
                # A narrow last part has its value past the end of the bar
                ax.text(left[i] + w + 1, i, f"{fmt(w, 0)} %", ha="left", va="center", fontsize=9.5, color=INK)
        left = [a + w for a, w in zip(left, widths, strict=True)]
    ax.set_yticks(range(len(conditions)), [f"{label}\n($n$ = {table[name]['n']})" for name, label in conditions])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xticks(range(0, 101, 25))
    ax.set_xlabel("Share of answers, %")
    top_legend(fig, 3)
    return fig


def e2_noise() -> plt.Figure:
    table = {r["condition"]: r for r in rows("e2.csv")}
    conditions = (("noise_random_5", "5 random negatives"), ("noise_hard_2", "2 hard negatives"), ("noise_hard_5", "5 hard negatives"), ("noise_hard_10", "10 hard negatives"))
    values = [pct(table[name]["D"]) for name, _ in conditions]
    highs = [pct(table[name]["D_high"]) for name, _ in conditions]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    ax.errorbar(values, range(len(conditions)), xerr=whiskers(values, [pct(table[n]["D_low"]) for n, _ in conditions], highs), fmt="o", color=BLUE, capsize=3, elinewidth=1)
    for i, (name, _) in enumerate(conditions):
        n = int(table[name]["n"])
        lost = round(float(table[name]["D"]) * n)
        ax.text(highs[i] + 0.6, i, f"{lost} of {n} ({fmt(values[i])} %)", va="center", fontsize=9.5, color=INK)
    ax.set_yticks(range(len(conditions)), [label for _, label in conditions])
    ax.invert_yaxis()
    ax.margins(y=0.15)
    ax.set_xlim(0, 25)
    ax.set_xlabel("Loss of correct answers $D_{\\tau}$, %")
    return fig


STATES = (("y_none", "no context"), ("y_ret", "retrieved context\n($k$ = 5)"), ("y_gold", "reference context"))


def ladder() -> plt.Figure:
    """Accuracy in the three context states: the step from the retrieved to the reference context is the loss before generation."""
    table = rows("classes.csv")
    shares = {(r["generator"], r["metric"]): r for r in rows("shares.csv") if r["basis"] == "all pairs"}
    width = 0.36
    fig, ax = plt.subplots(figsize=(WIDTH, 3.1))
    for offset, generator in ((-width / 2, "A"), (width / 2, "B")):
        mine = [r for r in table if r["generator"] == generator]
        counts = [sum(int(r[key]) for r in mine) for key, _ in STATES]
        if counts[1:] != [int(shares[generator, "acc_ret"]["k"]), int(shares[generator, "acc_gold"]["k"])]:
            raise SystemExit("classes.csv and shares.csv disagree on the accuracy. Run python -m mkr.analyze again.")
        bounds = [wilson(count, len(mine)) for count in counts]
        values = [100 * count / len(mine) for count in counts]
        highs = [100 * high for _, high in bounds]
        xs = [i + offset for i in range(len(STATES))]
        ax.bar(xs, values, width=width, color=GENERATOR_COLORS[generator], edgecolor="white", linewidth=1, label=f"generator {generator}",
               yerr=whiskers(values, [100 * low for low, _ in bounds], highs), error_kw={"ecolor": INK, "elinewidth": 1, "capsize": 3})
        for x, value, high in zip(xs, values, highs, strict=True):
            ax.annotate(fmt(value, 0), (x, high), xytext=(0, 5), textcoords="offset points", ha="center", va="bottom", fontsize=9.5, color=INK)
    ax.set_xticks(range(len(STATES)), [label for _, label in STATES])
    ax.set_ylabel("Answer accuracy, %")
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    top_legend(fig, 2)
    return fig


def gate() -> plt.Figure:
    """Evidence against outcome over the whole journal, without the runs with no context and with a conflicting evidence."""
    total = {e: [0, 0] for e in "01"}
    for r in rows("exploratory/journal_gate.csv"):
        total[r["e"]][0] += int(r["correct"])
        total[r["e"]][1] += int(r["n"])
    (c0, n0), (c1, n1) = total["0"], total["1"]
    counts = [[c1, n1 - c1], [c0, n0 - c0]]
    shares = [[count / n for count in line] for line, n in zip(counts, (n1, n0), strict=True)]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.4))
    # Saturation is the share of the row
    ax.imshow(shares, cmap=LinearSegmentedColormap.from_list("evidence", ["#f1f0ec", BLUE]), vmin=0, vmax=1, aspect="auto")
    for i, line in enumerate(counts):
        for j, count in enumerate(line):
            ax.text(j, i, f"{count}\n{fmt(100 * shares[i][j])} %", ha="center", va="center", fontsize=11, linespacing=1.4, color=SOLID_TEXT if shares[i][j] > 0.55 else INK)
    ax.set_xticks([0, 1], ["correct answer", "wrong answer or refusal"])
    ax.set_yticks([0, 1], [f"evidence in the context\n($n$ = {n1})", f"no evidence in the context\n($n$ = {n0})"])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_xticks([0.5], minor=True)
    ax.set_yticks([0.5], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    return fig


STAGES = (("cut-off", "ranks 6–20"), ("retriever top-20", "ranks 21–50"), ("retriever top-50", "outside the top 50"))
CHANGES = (
    ("k10_off", "dense retrieval,\n$k$ = 10"),
    ("k5_on", "reranking,\n$k$ = 5"),
    ("k10_on", "reranking,\n$k$ = 10"),
    ("hybrid_k5", "hybrid retrieval,\n$k$ = 5"),
)


def repair() -> plt.Figure:
    """Retrieval-error questions by the rank of their evidence against the change of the system: who gets the evidence back."""
    table = {(r["stage"], r["config"]): r for r in rows("exploratory/repair.csv")}
    shares = [[int(table[s, c]["delivered"]) / int(table[s, c]["n"]) for c, _ in CHANGES] for s, _ in STAGES]
    fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
    ax.imshow(shares, cmap=LinearSegmentedColormap.from_list("evidence", ["#f1f0ec", BLUE]), vmin=0, vmax=1, aspect="auto")
    for i, (s, _) in enumerate(STAGES):
        for j, (c, _) in enumerate(CHANGES):
            cell = table[s, c]
            text = f"{cell['delivered']} of {cell['n']}" if int(cell["delivered"]) else "0"
            ax.text(j, i, text, ha="center", va="center", fontsize=10, color=SOLID_TEXT if shares[i][j] > 0.55 else INK)
    ax.set_xticks(range(len(CHANGES)), [label for _, label in CHANGES])
    ax.set_yticks(range(len(STAGES)), [label for _, label in STAGES])
    ax.xaxis.tick_top()
    ax.tick_params(length=0)
    ax.set_ylabel("Rank of the evidence in the dense list")
    # White rules split the cells, the frame is not data
    ax.set_xticks([j - 0.5 for j in range(1, len(CHANGES))], minor=True)
    ax.set_yticks([i - 0.5 for i in range(1, len(STAGES))], minor=True)
    ax.grid(which="minor", color="white", linewidth=2)
    ax.tick_params(which="minor", length=0)
    for side in ("left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(axis="both", labelcolor=INK)
    return fig


def forecast() -> plt.Figure:
    """Formula (2.11): accuracy = a1 · share with evidence + a0 · share without. Reranking has its k labels above the intervals, the rest under them."""
    table = rows("exploratory/forecast.csv")
    a1, a0 = float(table[0]["a1"]), float(table[0]["a0"])
    fig, ax = plt.subplots(figsize=(WIDTH, 3.6))
    xs = [35, 92]
    ax.plot(xs, [100 * (a0 + (a1 - a0) * x / 100) for x in xs], color=MUTED, linewidth=1.2, label="predicted", zorder=1)
    groups = (
        ("dense retrieval", lambda c: c.endswith("_off"), BLUE, "o", -1),
        ("reranking", lambda c: c.endswith("_on"), ORANGE, "s", 1),
        ("hybrid retrieval", lambda c: c == "hybrid_k5", GREEN, "D", -1),
    )
    for label, mine, color, marker, side in groups:
        cells = [r for r in table if mine(r["config"])]
        x = [100 * int(r["evidence"]) / int(r["n"]) for r in cells]
        y = [100 * int(r["correct"]) / int(r["n"]) for r in cells]
        bounds = [wilson(int(r["correct"]), int(r["n"])) for r in cells]
        ax.errorbar(x, y, yerr=whiskers(y, [100 * lo for lo, _ in bounds], [100 * hi for _, hi in bounds]), fmt=marker, color=color,
                    capsize=3, elinewidth=1, markersize=6.5, markeredgecolor="white", markeredgewidth=0.6, label=label, zorder=2)
        for r, px, (lo, hi) in zip(cells, x, bounds, strict=True):
            k = re.search(r"k(\d+)", r["config"]).group(1)
            ax.annotate(f"$k$ = {k}", (px, 100 * (lo if side < 0 else hi)), xytext=(0, 5 * side), textcoords="offset points", ha="center",
                        va="top" if side < 0 else "bottom", fontsize=SECOND, color=MUTED)
    ax.set_xlim(35, 92)
    ax.set_ylim(25, 95)
    ax.set_xlabel("Questions with evidence in the context, %")
    ax.set_ylabel("Answer accuracy, %")
    fig.legend(loc="outside upper center", ncols=4, columnspacing=1.4, handletextpad=0.5)
    return fig


# The class keeps its color across the thesis figures. Green and pink differ little in a grey print, so a hatch is the second cue
FAILURE_COLORS = {"RET": "#128a60", "CTX": "#f2b431", "GEN": "#e06c9f"}
CLASS_WORDS = {"RET": "retrieval error", "CTX": "context error", "GEN": "generation error"}
HATCH = {"RET": None, "CTX": "....", "GEN": "////"}


def error_sources() -> plt.Figure:
    """Wrong answers of each generator by source: the picture of H4."""
    shares = {(r["generator"], r["metric"]): r for r in rows("shares.csv") if r["basis"] == "all pairs"}
    fig, ax = plt.subplots(figsize=(WIDTH, 2.3))
    left = [0, 0]
    for cls in ("RET", "CTX", "GEN"):
        widths = [int(shares[generator, f"p_{cls}"]["k"]) for generator in "AB"]
        color = FAILURE_COLORS[cls]
        ax.barh(range(2), widths, left=left, color=color, edgecolor="white", linewidth=1, height=0.62, label=CLASS_WORDS[cls], hatch=HATCH[cls])
        for i, w in enumerate(widths):
            if w:
                # The count keeps a plain patch of the part color, so the hatch does not cross the digits
                ax.text(left[i] + w / 2, i, str(w), ha="center", va="center", fontsize=9.5, color=SOLID_TEXT if cls == "RET" else INK,
                        bbox={"boxstyle": "square,pad=0.1", "facecolor": color, "edgecolor": "none"} if HATCH[cls] else None)
        left = [a + w for a, w in zip(left, widths, strict=True)]
    ax.set_yticks([0, 1], [f"generator {generator}\n($n$ = {total})" for generator, total in zip("AB", left, strict=True)])
    ax.invert_yaxis()
    ax.set_xlim(0, 45)
    ax.set_xlabel("Questions with a wrong answer")
    top_legend(fig, 3)
    return fig


# Figure 4.17 is drawn on a canvas in millimetres
W, MM = 165.0, 25.4
LINE_MM = 4.1  # pitch of a 10 pt line with spacing 1.15, in millimetres
VERDICT_WORDS = {"refuted": "refuted", "confirmed": "confirmed", "undetermined": "undetermined"}
# (hypothesis, claim, measured quantity, scale limits, labelled ticks, ticks without a label, refutation zone, threshold lines, unit as printed)
# Thresholds of thesis table 3.6 in percentage points, for H4 in percent
GAUGES = (
    ("H1", "Additional chunks\nreduce accuracy", "accuracy loss", (-2.0, 12.0), (0, 5, 10), (), (-2.0, 5.0), (5.0,), ""),
    ("H2", "Hard negatives reduce accuracy\nmore than random negatives", "difference of accuracy losses", (-10.0, 30.0), (0, 10, 20), (), (-10.0, 10.0), (10.0,), ""),
    ("H3", "The cross-encoder gain\ngrows with noise", "difference of accuracy gains", (-25.0, 45.0), (0, 10, 40), (20, 30), (-25.0, 10.0), (10.0,), ""),
    ("H4", "Most errors come from\nretrieval and context", "share of such errors", (0.0, 100.0), (0, 50, 100), (25, 75), (0.0, 50.0), (50.0,), " %"),
    ("H5", "The accuracy of generators\nA and B differs", "accuracy difference", (-20.0, 20.0), (-10, 0, 10), (), (-10.0, 10.0), (-10.0, 10.0), ""),
)


def canvas(height: float) -> tuple[plt.Figure, plt.Axes]:
    fig = plt.figure(figsize=(W / MM, height / MM))
    # The style turns constrained layout on. This figure places every element by hand
    fig.set_layout_engine("none")
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, W)
    ax.set_ylim(0, height)
    ax.axis("off")
    return fig, ax


def rule(ax: plt.Axes, xs: tuple[float, float], ys: tuple[float, float], *, color: str = RULE, width: float = 0.7) -> None:
    ax.add_artist(Line2D(xs, ys, color=color, linewidth=width, solid_capstyle="butt", zorder=1))


def estimate_mark(ax: plt.Axes, x: float, y: float, confirmed: bool, *, low: float | None = None, high: float | None = None) -> None:
    """Estimate with its interval. A filled mark is a confirmed hypothesis, an open mark a refuted one."""
    if low is not None and high is not None:
        ax.plot([low, high], [y, y], color=BLUE, linewidth=1.1, solid_capstyle="butt", zorder=3)
        for end in (low, high):
            ax.plot([end, end], [y - 0.9, y + 0.9], color=BLUE, linewidth=1.1, solid_capstyle="butt", zorder=3)
    ax.plot([x], [y], marker="o", markersize=6.5, color=BLUE, markerfacecolor=BLUE if confirmed else "white", markeredgewidth=1.5, linestyle="none", zorder=4)


def verdicts() -> plt.Figure:
    """Hypotheses H1 to H5 as a ruled table. Each row has the scale of its hypothesis: the estimate, the interval and the threshold in the units of table 4.7."""
    table = {r["h"]: r for r in rows("hypotheses.csv") if r["h"] != "H4"}
    table["H4"] = next(r for r in rows("hypotheses.csv") if r["basis"] == "A, all pairs")
    height, row_h, head_h = 101.0, 15.6, 12.0
    fig, ax = canvas(height)
    x_id, x_claim, x_value, g0, g1, x_result = 2.0, 11.0, 77.5, 93.5, 134.0, 138.5
    top = height - 9.5
    # Legend
    estimate_mark(ax, 6.5, height - 4, True, low=3.0, high=10.0)
    ax.text(12, height - 4, "estimate and 95 % confidence interval", ha="left", va="center", fontsize=SECOND, color=INK)
    rule(ax, (86.5, 86.5), (height - 6.4, height - 1.6), color=INK, width=1.1)
    ax.text(88.5, height - 4, "threshold", ha="left", va="center", fontsize=SECOND, color=INK)
    ax.add_patch(Rectangle((122.5, height - 6), 5.5, 4, facecolor=PALE, edgecolor="none"))
    ax.text(129.5, height - 4, "refutation region", ha="left", va="center", fontsize=SECOND, color=INK)
    # Column heads
    for x, head, ha in ((x_id, "Hypothesis and measured quantity", "left"), (x_value, "Estimate [CI],\npercentage points", "center"),
                        ((g0 + g1) / 2, "Scale of the hypothesis", "center"), (x_result, "Result", "left")):
        ax.text(x, top - head_h / 2, head, ha=ha, va="center", fontsize=SECOND, color=MUTED, linespacing=1.1)
    rule(ax, (1, W - 1), (top - head_h, top - head_h), color=MUTED, width=0.8)
    for i, (h, claim, quantity, (lo, hi), ticks, minor, zone, lines, unit) in enumerate(GAUGES):
        row = table[h]
        confirmed = row["status"] == "confirmed"
        y1 = top - head_h - i * row_h
        y0, yc = y1 - row_h, y1 - row_h / 2
        rule(ax, (1, W - 1), (y0, y0), color=MUTED if i == len(GAUGES) - 1 else RULE, width=0.8 if i == len(GAUGES) - 1 else 0.7)
        # Claim in ink, the measured quantity under it in muted grey
        block = (claim.count("\n") + 1) * LINE_MM + 3.9
        ax.text(x_id, yc + block / 2, h, ha="left", va="top", fontsize=10, fontweight="bold", color=INK)
        ax.text(x_claim, yc + block / 2, claim, ha="left", va="top", fontsize=10, color=INK, linespacing=1.15)
        ax.text(x_claim, yc - block / 2, quantity, ha="left", va="bottom", fontsize=SECOND, color=MUTED)
        # Estimate in ink, its interval in muted grey
        value, low, high = (pct(row[key]) for key in ("estimate", "low", "high"))
        extra = "90 % CI" if h == "H5" else ""
        shift = 2.0 if extra else 0.0
        ax.text(x_value, yc + 2.1 + shift, f"{fmt(value, 1)}{unit}", ha="center", va="center", fontsize=10, color=INK)
        ax.text(x_value, yc - 2.1 + shift, f"[{fmt(low, 1)}, {fmt(high, 1)}]{unit}", ha="center", va="center", fontsize=SECOND, color=MUTED)
        if extra:
            ax.text(x_value, yc - 6.2 + shift, extra, ha="center", va="center", fontsize=SECOND, color=MUTED)

        # Own scale: refutation zone, threshold, ticks. The estimate has no label here: its number stands in the column to the left
        def at(v: float, lo: float = lo, hi: float = hi) -> float:
            return g0 + (g1 - g0) * (v - lo) / (hi - lo)

        base, cap = yc - 2.6, yc + 4.4
        ax.add_patch(Rectangle((at(zone[0]), base), at(zone[1]) - at(zone[0]), cap - base, facecolor=PALE, edgecolor="none", zorder=0))
        rule(ax, (g0, g1), (base, base), color=RULE, width=0.8)
        for tick in ticks:
            is_limit = float(tick) in lines
            rule(ax, (at(tick), at(tick)), (base - 1.0, base), color=INK if is_limit else MUTED, width=0.8)
            ax.text(at(tick), base - 1.5, str(tick).replace("-", "−"), ha="center", va="top", fontsize=SECOND, color=INK if is_limit else MUTED)
        for tick in minor:
            rule(ax, (at(tick), at(tick)), (base - 0.7, base), color=MUTED, width=0.6)
        for limit in lines:
            rule(ax, (at(limit), at(limit)), (base, cap + 0.8), color=INK, width=1.1)
        estimate_mark(ax, at(value), (base + cap) / 2, confirmed, low=at(low), high=at(high))
        # The mark of the row repeats next to the result, so its fill needs no legend entry
        estimate_mark(ax, x_result + 1.3, yc, confirmed)
        ax.text(x_result + 4.2, yc, VERDICT_WORDS[row["status"]], ha="left", va="center", fontsize=SECOND, color=INK)
    return fig


FIGURES: dict[str, Callable[[], plt.Figure]] = {
    "e1_evidence": e1_evidence, "e1_accuracy": e1_accuracy,
    "e2_evidence": restyled(e2_evidence), "e2_noise": restyled(e2_noise),
    "ladder": restyled(ladder, y=False, x=True), "gate": restyled(gate, x=True, digits=True),
    "error_sources": restyled(error_sources), "repair": repair, "forecast": forecast, "verdicts": verdicts,
}


def main(argv: list[str] | None = None) -> int:
    chosen = (argv if argv is not None else sys.argv[1:]) or list(FIGURES)
    unknown = sorted(set(chosen) - set(FIGURES))
    if unknown:
        raise SystemExit(f"No figure {', '.join(unknown)}. Choose from: {', '.join(FIGURES)}.")
    plt.rcParams.update(STYLE)
    OUT.mkdir(parents=True, exist_ok=True)
    for name in chosen:
        fig = FIGURES[name]()
        fig.savefig(OUT / f"{name}.png", dpi=DPI, metadata={"Software": None})
        fig.savefig(OUT / f"{name}.pdf", metadata={"CreationDate": None})
        plt.close(fig)
    print(f"{len(chosen)} figures in {OUT}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
