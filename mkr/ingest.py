import argparse
import hashlib
import math
import re
import sys
import uuid
from collections.abc import Callable, Iterator, Sequence
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Self

import numpy as np
import tiktoken
from fastembed.rerank.cross_encoder import TextCrossEncoder
from langchain_core.embeddings import Embeddings
from langchain_openai import OpenAIEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from mkr.contexts import Scorer
from mkr.data import Chunk, Question, XbrlFact, load_chunks, load_questions, write_jsonl

COLLECTION = "amzn"
EMBED_MODEL = "text-embedding-3-small"
# 500 inputs of <= 450 tokens stay below the 300k tokens per request cap of the embeddings API.
EMBED_BATCH = 500
RERANK_MODEL = "BAAI/bge-reranker-base"
CHUNK_TOKENS = 400
# only for paragraphs longer than CHUNK_TOKENS: other chunks end on a paragraph or table row
OVERLAP_TOKENS = 50
# Ranks 11-50 feed the fallback distractors. Exp. 1 reranks the top 20.
POOL_DEPTH = 50
NAMESPACE = uuid.UUID("5d0b6c1e-3a52-4c55-9a0e-7f1c2b8f4d10")
# Caption: the intro sentence ending with ":" right above a table, or up to CAPTION_BLOCKS
# short title lines ("CONSOLIDATED BALANCE SHEETS", "(in millions)") within CAPTION_CHARS.
CAPTION_CHARS = 300
CAPTION_BLOCKS = 3
HEADING_CHARS = 200

# 10-K Item 7 and 10-Q Item 2 are both MD&A, so the title, not the number, keys the section.
_ITEM = re.compile(r"item\s+(\d{1,2}[a-c]?)\.?\s*(.{0,150}?)\s*$", re.IGNORECASE)
_NOTE = re.compile(r"note\s+\d{1,2}\s*[-:.—–]\s*(.{3,120}?)\s*$", re.IGNORECASE)
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
_SPACE = re.compile(r"\s+")
_DIGITS = re.compile(r"\d+(?:\.\d+)?")
# page numbers and the "Table of Contents" link on every page
_FURNITURE = re.compile(r"\d{1,3}|table of contents", re.IGNORECASE)
# end a paragraph outside tables
_BREAKS = {"div", "p", "li", "h1", "h2", "h3", "h4", "h5", "h6"}
_SKIP = {"head", "script", "style"}
_DATES = {"xbrli:startdate", "xbrli:enddate", "xbrli:instant"}
_MEMBERS = {"xbrldi:explicitmember", "xbrldi:typedmember"}

# (block, table row) of a filing. Row None: a paragraph
type Place = tuple[int, int | None]


@dataclass(slots=True)
class Block:
    """A paragraph, or a table with one flattened string per row."""

    page: int
    section: str
    text: str = ""
    rows: list[str] = field(default_factory=list)
    # leading rows with an empty label cell: column names, repeated in every chunk of the table
    header: int = 0
    table: bool = False


@dataclass(frozen=True, slots=True)
class Occurrence:
    """One visible ix:nonFraction."""

    attrs: dict[str, str]
    text: str
    block: int
    # row of a table block, None in a paragraph
    row: int | None


class Filing(HTMLParser):
    """One pass over an EDGAR inline XBRL filing: blocks, contexts, units, tagged numbers, dei cover values."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.blocks: list[Block] = []
        self.occurrences: list[Occurrence] = []
        # context id -> (period, dimension -> member)
        self.contexts: dict[str, tuple[str, dict[str, str]]] = {}
        self.units: dict[str, str] = {}
        self.dei: dict[str, str] = {}
        self._page = 1
        self._section = "front"
        self._para: list[str] = []
        self._skip = 0
        # inside ix:header: XBRL resources and hidden facts, no visible text
        self._hidden = 0
        self._table_depth = 0
        self._row: list[str] | None = None
        self._cell: list[str] | None = None
        # nested ix:nonFraction are legal, so open facts form a stack
        self._facts: list[tuple[dict[str, str], list[str]]] = []
        # ix:nonNumeric stack: dei name and text, None for other text blocks
        self._dei: list[tuple[str, list[str]] | None] = []
        self._capture: list[str] | None = None
        self._context: dict[str, str] = {}
        self._dims: dict[str, str] = {}
        self._dim = ""
        self._unit = ""
        self._measures: dict[str, list[str]] = {}
        self._part = "plain"

    @property
    def fiscal_period(self) -> str:
        """FY2025 for a 10-K, FY2026Q1 for a 10-Q, from the dei cover facts."""
        year, focus = self.dei["dei:DocumentFiscalYearFocus"], self.dei["dei:DocumentFiscalPeriodFocus"]
        return f"FY{year}" if focus == "FY" else f"FY{year}{focus}"

    def close(self) -> None:
        super().close()
        self._flush()

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in _SKIP:
            self._skip += 1
            return
        if self._skip:
            return
        a = {k: v or "" for k, v in attrs}
        style = a.get("style", "").replace(" ", "").lower()
        if "page-break-after:always" in style or "page-break-before:always" in style:
            self._flush()
            self._page += 1
        if tag == "ix:header":
            self._hidden += 1
        elif tag == "ix:nonfraction":
            self._facts.append((a, []))
        elif tag == "ix:nonnumeric":
            self._dei.append((a["name"], []) if a.get("name", "").startswith("dei:") else None)
        elif tag == "xbrli:context":
            self._context, self._dims = {"id": a["id"]}, {}
        elif tag == "xbrli:unit":
            self._unit, self._measures, self._part = a["id"], {"plain": [], "num": [], "den": []}, "plain"
        elif tag in ("xbrli:unitnumerator", "xbrli:unitdenominator"):
            self._part = "num" if tag == "xbrli:unitnumerator" else "den"
        elif tag in _DATES or tag == "xbrli:measure":
            self._capture = []
        elif tag in _MEMBERS:
            self._dim, self._capture = a["dimension"], []
        elif self._hidden:
            return
        elif tag == "table":
            self._table_depth += 1
            if self._table_depth == 1:
                self._flush()
                self.blocks.append(Block(self._page, self._section, table=True))
        elif tag == "tr" and self._table_depth == 1:
            self._row = []
        elif tag in ("td", "th") and self._table_depth == 1 and self._row is not None:
            self._cell = []
        elif tag in _BREAKS and not self._table_depth:
            self._flush()
        elif tag == "br":
            self.handle_data(" ")

    def handle_endtag(self, tag: str) -> None:
        if tag in _SKIP:
            self._skip -= 1
            return
        if self._skip:
            return
        if tag == "ix:header":
            self._hidden -= 1
        elif tag == "ix:nonfraction" and self._facts:
            attrs, text = self._facts.pop()
            if not self._hidden:
                self._occur(attrs, _clean("".join(text)))
        elif tag == "ix:nonnumeric" and self._dei:
            dei = self._dei.pop()
            if dei is not None:
                self.dei[dei[0]] = _clean("".join(dei[1]))
        elif tag in _DATES:
            self._context[tag.removeprefix("xbrli:")] = self._take()
        elif tag in _MEMBERS:
            self._dims[self._dim] = self._take()
        elif tag == "xbrli:context":
            c = self._context
            period = c.get("instant") or f"{c['startdate']}/{c['enddate']}"
            self.contexts[c["id"]] = (period, self._dims)
        elif tag == "xbrli:measure":
            self._measures[self._part].append(self._take())
        elif tag in ("xbrli:unitnumerator", "xbrli:unitdenominator"):
            self._part = "plain"
        elif tag == "xbrli:unit":
            m = self._measures
            self.units[self._unit] = f"{m['num'][0]}/{m['den'][0]}" if m["num"] else m["plain"][0]
        elif self._hidden:
            return
        elif tag == "table" and self._table_depth:
            self._table_depth -= 1
            if not self._table_depth:
                self._end_table()
        elif tag in ("td", "th") and self._table_depth == 1 and self._cell is not None and self._row is not None:
            self._row.append(_clean("".join(self._cell)))
            self._cell = None
        elif tag == "tr" and self._table_depth == 1 and self._row is not None:
            self._end_row(self._row)
            self._row = None
        elif tag in _BREAKS and not self._table_depth:
            self._flush()

    def handle_data(self, data: str) -> None:
        if self._skip:
            return
        for _, text in self._facts:
            text.append(data)
        for dei in self._dei:
            if dei is not None:
                dei[1].append(data)
        if self._capture is not None:
            self._capture.append(data)
        if self._hidden:
            return
        if self._cell is not None:
            self._cell.append(data)
        elif not self._table_depth:
            self._para.append(data)

    def _take(self) -> str:
        text = _clean("".join(self._capture or []))
        self._capture = None
        return text

    def _occur(self, attrs: dict[str, str], text: str) -> None:
        # A paragraph becomes the next block on flush. A table row joins the open table on </tr>.
        if self._table_depth:
            self.occurrences.append(Occurrence(attrs, text, len(self.blocks) - 1, len(self.blocks[-1].rows)))
        else:
            self.occurrences.append(Occurrence(attrs, text, len(self.blocks), None))

    def _end_table(self) -> None:
        table = self.blocks[-1]
        if not table.rows:
            self.blocks.pop()
            return
        # 10-K item headings are one-row layout tables: "Item 7. | Management's Discussion ..."
        text = table.rows[0].replace(" | ", " ")
        heading = _heading(text) if len(table.rows) == 1 else None
        if heading:
            self._section = heading
            self.blocks[-1] = Block(table.page, heading, text=text)

    def _end_row(self, cells: list[str]) -> None:
        text = _row_text(cells)
        if not text:
            return
        table = self.blocks[-1]
        if table.header == len(table.rows) and not cells[0]:
            table.header += 1
        table.rows.append(text)

    def _flush(self) -> None:
        text = _clean("".join(self._para))
        self._para = []
        last = self.occurrences[-1] if self.occurrences else None
        holds_fact = last is not None and last.row is None and last.block == len(self.blocks)
        if not text or (_FURNITURE.fullmatch(text) and not holds_fact):
            return
        heading = _heading(text)
        if heading:
            self._section = heading
        self.blocks.append(Block(self._page, self._section, text=text))


def _clean(text: str) -> str:
    return _SPACE.sub(" ", text).strip()


def _row_text(cells: Sequence[str]) -> str:
    """Non-empty cells joined by " | ". Currency, parentheses and percent signs stay with their number."""
    parts: list[str] = []
    for cell in filter(None, cells):
        if parts and (parts[-1] in ("$", "(", "$(") or cell[0] in ")%"):
            parts[-1] += cell
        else:
            parts.append(cell)
    return " | ".join(parts)


def _heading(text: str) -> str | None:
    if len(text) > HEADING_CHARS:
        return None
    if m := _NOTE.match(text):
        return f"Note: {_title(m[1])}"
    if m := _ITEM.match(text):
        return f"Item: {_title(m[2])}" if m[2] else f"Item {m[1].upper()}"
    return None


def _title(text: str) -> str:
    return text.replace("’", "'").upper()


def _caption(blocks: Sequence[Block], i: int) -> tuple[list[str], list[int]]:
    """Caption lines of table i in reading order, and the paragraphs they come from."""
    texts: list[str] = []
    used: list[int] = []
    for k in range(i - 1, max(-1, i - 1 - CAPTION_BLOCKS), -1):
        b = blocks[k]
        if b.section != blocks[i].section:
            break
        if b.table:
            if not texts:
                # a table right below another one continues it, e.g. the next year in the same columns
                return _caption(blocks, k)
            break
        if b.text.endswith(":"):
            # "... is as follows (in millions):" introduces only the table right below it
            if not texts:
                texts.append(_SENTENCE_END.split(b.text)[-1])
                used.append(k)
            break
        narrative = b.text.endswith(".") and not b.text.isupper()
        if narrative or sum(map(len, texts)) + len(b.text) > CAPTION_CHARS:
            break
        texts.insert(0, b.text)
        used.insert(0, k)
    return texts, used


def read_filing(path: Path) -> Filing:
    filing = Filing()
    filing.feed(path.read_text(encoding="utf-8"))
    filing.close()
    missing = {"dei:DocumentFiscalYearFocus", "dei:DocumentFiscalPeriodFocus"} - filing.dei.keys()
    if missing:
        raise ValueError(f"{path}: no {', '.join(sorted(missing))}. Give inline XBRL filings from EDGAR")
    return filing


def chunk_filing(doc: str, filing: Filing) -> tuple[list[Chunk], list[XbrlFact]]:
    """Chunks in document order, and the tagged numbers with the chunks that show them.

    A table chunk repeats the caption and the header rows, so every row keeps its period and scale.
    A paragraph chunk never crosses a table or a section heading.
    """
    encoding = tiktoken.get_encoding("o200k_base")

    def n_tokens(text: str) -> int:
        return len(encoding.encode(text))

    splitter = RecursiveCharacterTextSplitter(chunk_size=CHUNK_TOKENS, chunk_overlap=OVERLAP_TOKENS, length_function=n_tokens)
    period = filing.fiscal_period
    blocks = filing.blocks
    chunks: list[Chunk] = []
    shown: dict[Place, list[str]] = {}

    def emit(text: str, first: Block, covers: set[Place]) -> None:
        ordinal = len(chunks)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        # doc and ordinal in the name: 10-K boilerplate repeats across years and pages
        chunk_id = str(uuid.uuid5(NAMESPACE, f"{doc}:{ordinal}:{digest}"))
        chunks.append(
            Chunk(
                chunk_id=chunk_id,
                doc=doc,
                fiscal_period=period,
                section=first.section,
                page=first.page,
                ordinal=ordinal,
                text=text,
                n_tokens=n_tokens(text),
            )
        )
        for key in covers:
            shown.setdefault(key, []).append(chunk_id)

    captions = {i: _caption(blocks, i) for i, b in enumerate(blocks) if b.table}
    # caption paragraphs used whole live in the table chunks only
    consumed = {k for texts, used in captions.values() for k in used if blocks[k].text in texts}

    i = 0
    while i < len(blocks):
        if blocks[i].table:
            runs = _table_runs(blocks[i], i, captions[i], n_tokens)
            i += 1
        else:
            j = i
            while j < len(blocks) and not blocks[j].table and blocks[j].section == blocks[i].section:
                j += 1
            runs = _text_runs(blocks, range(i, j), consumed, splitter, n_tokens)
            i = j
        for text, first, covers in runs:
            emit(text, first, covers)
    text_of = {c.chunk_id: c.text for c in chunks}
    return chunks, _facts(doc, filing, shown, text_of)


def _table_runs(
    table: Block, i: int, caption: tuple[list[str], list[int]], n_tokens: Callable[[str], int]
) -> Iterator[tuple[str, Block, set[Place]]]:
    """Chunk text, first block and covered places of table i.

    Whole rows pack up to CHUNK_TOKENS with the prefix. A run always takes its first row, so the prefix can push it over the limit.
    """
    sizes = [n_tokens(r) for r in table.rows]
    header = table.header if table.header < len(table.rows) else 0
    if not header and sum(sizes) > CHUNK_TOKENS:
        # a long table without empty label cells: its first row names the columns
        header = 1
    texts, used = caption
    prefix = texts + table.rows[:header]
    fixed = {(i, r) for r in range(header)} | {(k, None) for k in used}
    for run in _pack(sizes[header:], n_tokens("\n".join(prefix))):
        yield "\n".join(prefix + [table.rows[header + x] for x in run]), table, fixed | {(i, header + x) for x in run}


def _text_runs(
    blocks: Sequence[Block],
    span: range,
    consumed: set[int],
    splitter: RecursiveCharacterTextSplitter,
    n_tokens: Callable[[str], int],
) -> Iterator[tuple[str, Block, set[Place]]]:
    """Chunk text, first block and covered places of the paragraphs in span. Only a paragraph over CHUNK_TOKENS splits."""
    units = [
        (piece, k)
        for k in span
        if k not in consumed
        for piece in (splitter.split_text(blocks[k].text) if n_tokens(blocks[k].text) > CHUNK_TOKENS else [blocks[k].text])
    ]
    for run in _pack([n_tokens(u) for u, _ in units], 0):
        yield "\n".join(units[x][0] for x in run), blocks[units[run[0]][1]], {(units[x][1], None) for x in run}


def _pack(sizes: Sequence[int], base: int) -> list[list[int]]:
    """Greedy runs of whole units within CHUNK_TOKENS. base: tokens of a prefix repeated in every run."""
    runs: list[list[int]] = [[]]
    size = base
    for i, n in enumerate(sizes):
        if runs[-1] and size + n > CHUNK_TOKENS:
            runs.append([])
            size = base
        runs[-1].append(i)
        size += n
    return [r for r in runs if r]


def _facts(doc: str, filing: Filing, shown: dict[Place, list[str]], text_of: dict[str, str]) -> list[XbrlFact]:
    """One fact per fact_id: the most precise duplicate, with the chunks of every duplicate."""
    best: dict[str, XbrlFact] = {}
    for occ in filing.occurrences:
        a = occ.attrs
        value = _number(occ.text, a)
        if value is None:
            continue
        if a["contextref"] not in filing.contexts:
            raise ValueError(f"{doc}: fact {a['name']} names unknown context {a['contextref']}")
        period, dims = filing.contexts[a["contextref"]]
        unit = filing.units.get(a.get("unitref", ""), a.get("unitref", ""))
        fact_id = "|".join([a["name"], period, ",".join(f"{d}={m}" for d, m in sorted(dims.items())), unit])
        # Split paragraphs share a block, so their chunks must also contain the shown number.
        ids = [cid for cid in shown.get((occ.block, occ.row), []) if occ.row is not None or occ.text in text_of[cid]]
        decimals = None if a.get("decimals", "INF").upper() == "INF" else int(a["decimals"])
        fact = XbrlFact(
            fact_id=fact_id,
            doc=doc,
            concept=a["name"],
            period=period,
            dims=dict(sorted(dims.items())),
            unit=unit,
            value=value,
            scale=int(a.get("scale") or 0),
            decimals=decimals,
            chunk_ids=ids,
        )
        old = best.get(fact_id)
        if old is not None:
            keep = fact if _precision(fact) > _precision(old) else old
            fact = keep.model_copy(update={"chunk_ids": list(dict.fromkeys(old.chunk_ids + ids))})
        best[fact_id] = fact
    return list(best.values())


def _number(text: str, attrs: dict[str, str]) -> float | None:
    """Shown value of one ix:nonFraction with its sign. None: a skipped format, for example number words."""
    if attrs.get("format", "").endswith("fixed-zero"):
        value = 0.0
    elif _DIGITS.fullmatch(digits := text.replace(",", "")):
        value = float(digits)
    else:
        return None
    return -value if attrs.get("sign") == "-" else value


def _precision(fact: XbrlFact) -> float:
    return math.inf if fact.decimals is None else fact.decimals


def embedder() -> Embeddings:
    """Dense model of the index and of the queries. Reads OPENAI_API_KEY from the environment."""
    # Raw text input: token-ID input needs a cl100k_base download, and no chunk nears the 8191-token input cap.
    return OpenAIEmbeddings(model=EMBED_MODEL, chunk_size=EMBED_BATCH, check_embedding_ctx_length=False, request_timeout=60)


def build_index(chunks: Sequence[Chunk], path: Path, model: Embeddings) -> None:
    """Rebuild the local collection from chunks. A rebuild calls the API again and may reorder near ties: keep the collection with the results."""
    vectors = model.embed_documents([c.text for c in chunks])
    points = [
        PointStruct(id=c.chunk_id, vector=v, payload={"doc": c.doc, "page": c.page})
        for c, v in zip(chunks, vectors, strict=True)
    ]
    client = QdrantClient(path=str(path))
    # Local mode locks the path until close
    try:
        if client.collection_exists(COLLECTION):
            client.delete_collection(COLLECTION)
        client.create_collection(COLLECTION, vectors_config=VectorParams(size=len(vectors[0]), distance=Distance.COSINE))
        client.upload_points(COLLECTION, points, wait=True)
    finally:
        client.close()


class Index:
    """Exact dense search over the local collection."""

    def __init__(self, path: Path, model: Embeddings) -> None:
        self._client = QdrantClient(path=str(path))
        self._model = model
        # E3 scores one question at 4 noise levels: one API call per question, not per level.
        self._queries: dict[str, np.ndarray] = {}

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        # Local mode holds a file lock on the path until close.
        self._client.close()

    def _query_vector(self, query: str) -> np.ndarray:
        if query not in self._queries:
            self._queries[query] = np.asarray(self._model.embed_query(query))
        return self._queries[query]

    def search(self, query: str, n: int) -> list[str]:
        # Local mode is brute force, so search is exact without SearchParams.
        hits = self._client.query_points(COLLECTION, query=self._query_vector(query).tolist(), limit=n)
        return [str(p.id) for p in hits.points]

    def dense_scorer(self) -> Scorer:
        """Cosine of the stored vectors, the same ranking as search, over a fixed candidate set."""

        def score(query: str, ids: Sequence[str]) -> list[float]:
            q = self._query_vector(query)
            points = self._client.retrieve(COLLECTION, list(ids), with_vectors=True)
            stored = {str(p.id): np.asarray(p.vector) for p in points}
            return [float(stored[i] @ q / (np.linalg.norm(stored[i]) * np.linalg.norm(q))) for i in ids]

        return score


def ce_scorer(by_id: dict[str, Chunk]) -> Scorer:
    model = TextCrossEncoder(RERANK_MODEL)
    return lambda query, ids: list(model.rerank(query, [by_id[i].text for i in ids]))


def pools(index: Index, questions: Sequence[Question], depth: int = POOL_DEPTH) -> list[dict]:
    return [{"qid": q.qid, "chunk_ids": index.search(q.question, depth)} for q in questions]


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mkr.ingest", description="Build chunks, facts, the index and candidate pools.")
    sub = p.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("build", help="EDGAR inline XBRL filings (*.htm) to chunks.jsonl, facts.jsonl and a local Qdrant collection")
    b.add_argument("filings", type=Path)
    b.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    b.add_argument("--facts", type=Path, default=Path("data/facts.jsonl"))
    b.add_argument("--index", type=Path, default=Path("data/qdrant"))
    s = sub.add_parser("pools", help="Dense top-50 chunk IDs per question")
    s.add_argument("--questions", type=Path, required=True)
    s.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    s.add_argument("--index", type=Path, default=Path("data/qdrant"))
    s.add_argument("--out", type=Path, default=Path("data/dense_top50.jsonl"))
    args = p.parse_args(argv)

    if args.cmd == "build":
        files = sorted(args.filings.glob("*.htm"))
        if not files:
            raise SystemExit(f"no .htm filings in {args.filings}")
        # Before parsing: a missing OPENAI_API_KEY fails here, not after a minute of parsing.
        model = embedder()
        chunks: list[Chunk] = []
        facts: list[XbrlFact] = []
        for f in files:
            file_chunks, file_facts = chunk_filing(f.stem, read_filing(f))
            chunks += file_chunks
            facts += file_facts
        write_jsonl(args.chunks, (c.model_dump() for c in chunks))
        write_jsonl(args.facts, (f.model_dump() for f in facts))
        build_index(chunks, args.index, model)
        print(f"{len(chunks)} chunks and {len(facts)} facts from {len(files)} filings")
    else:
        questions = load_questions(args.questions, load_chunks(args.chunks))
        with Index(args.index, embedder()) as index:
            write_jsonl(args.out, pools(index, questions))
        print(f"pools for {len(questions)} questions in {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
