import argparse
import hashlib
import json
import os
import sys
import time
import warnings
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, TextIO

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import Runnable, RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_google_genai.chat_models import _uses_fixed_sampling_and_disallows_prefill
from langchain_openai import ChatOpenAI

from mkr.data import Answer, Chunk, Item, load_chunks, load_plan, read_journal

type Fmt = Literal["structured", "answer_line"]
# (role, text) pairs in prompt order
type Messages = list[tuple[str, str]]
# plan item, its prompt and its run_key
type Call = tuple[Item, Messages, str]

SYSTEM = "You answer questions about Amazon annual reports. Be brief and exact."
RAG = "Answer the question using only the context below.\n\nContext:\n{context}\n\nQuestion: {question}"
CLOSED = "Answer the question from your own knowledge.\n\nQuestion: {question}"
ANSWER_LINE = (
    "\n\nEnd with one line: ANSWER: <final answer>. Write each number with its scale and unit."
    " Separate several parts with |. If you cannot answer, end with: ANSWER: INSUFFICIENT_CONTEXT"
)
STRUCTURED = "\n\nSet abstain to true if you cannot answer."
TERMINAL = ("ok", "refused", "truncated")
# Lower-cased finish reasons: OpenAI "length"/"content_filter", Gemini "MAX_TOKENS"/"SAFETY".
TRUNCATED = {"length", "max_tokens"}
REFUSED = {"content_filter", "safety", "prohibited_content", "blocklist", "spii", "recitation"}
# Vertex auth: GOOGLE_API_KEY alone (global endpoint), or GOOGLE_CLOUD_PROJECT with ADC.
# google-genai drops the key when GOOGLE_CLOUD_PROJECT or GOOGLE_CLOUD_LOCATION is set.
BACKEND_ENV = ("GOOGLE_GENAI_USE_VERTEXAI", "GOOGLE_GENAI_USE_ENTERPRISE")
# Budget gate estimate without a tokenizer per provider. A tight budget needs exact counts.
CHARS_PER_TOKEN = 4


@dataclass(frozen=True, slots=True)
class Generator:
    name: str
    model: str
    fmt: Fmt
    max_tokens: int
    # OpenAI reasoning_effort, Gemini 3+ thinking_level, or a Gemini 2.5 thinking budget in tokens.
    # Pinned: the default Gemini 3.6 thinking spends max_tokens = 400 before the answer.
    effort: str | None = None
    # None: not sent. Gemini 3.6 Flash and later use fixed sampling and ignore it.
    temperature: float | None = 0.0


def messages(item: Item, chunks: dict[str, Chunk], fmt: Fmt) -> Messages:
    """Prompt in context order. Synthetic chunks (conflicting) override corpus text by ID."""
    suffix = ANSWER_LINE if fmt == "answer_line" else STRUCTURED
    if item.condition == "none":
        return [("system", SYSTEM), ("human", CLOSED.format(question=item.question) + suffix)]
    texts = [item.synthetic[cid] if cid in item.synthetic else chunks[cid].text for cid in item.chunk_ids]
    context = "\n\n".join(f"[{i}] {t}" for i, t in enumerate(texts, 1))
    return [("system", SYSTEM), ("human", RAG.format(context=context, question=item.question) + suffix)]


def _sha(obj: Any) -> str:
    canonical = json.dumps(obj, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def context_hash(msgs: Messages) -> str:
    """Hash of the rendered prompt: template text, question and chunk texts in prompt order."""
    return _sha(msgs)


def run_key(gen: Generator, ctx_hash: str, repeat: int) -> str:
    """Excludes exp, so one context in two experiments costs one call."""
    schema = Answer.model_json_schema() if gen.fmt == "structured" else None
    return _sha([gen.model, gen.fmt, schema, gen.temperature, gen.effort, gen.max_tokens, ctx_hash, repeat])


def item_id(item: Item, gen: Generator) -> str:
    return f"{item.exp}/{item.condition}/{item.qid}/{gen.name}/{item.repeat}"


def chat_model(provider: str, gen: Generator, *, rpm: float | None = None, timeout: float = 60) -> BaseChatModel:
    """SDK retries 429, 5xx and timeouts with backoff. No seed: repeats measure API nondeterminism.

    rpm caps first attempts per minute for all workers together. SDK retries after a 429 bypass it.
    A free tier quota counts requests, and max_concurrency does not cap them.
    timeout is seconds per attempt. gemini-3.8-flash has a latency tail near 300 s.
    """
    common: dict[str, Any] = {"model": gen.model, "max_tokens": gen.max_tokens, "max_retries": 5, "timeout": timeout}
    if gen.temperature is not None:
        common["temperature"] = gen.temperature
    if rpm is not None:
        # Bucket of 1: no burst at start, so the first minute also stays under rpm.
        common["rate_limiter"] = InMemoryRateLimiter(requests_per_second=rpm / 60, max_bucket_size=1)
    if provider == "openai":
        model = ChatOpenAI(**common, reasoning_effort=gen.effort)
        # LangChain drops temperature for gpt-5 models unless reasoning_effort is "none".
        if model.temperature != gen.temperature:
            raise ValueError(f"{gen.model} ignores temperature {gen.temperature}. Pass --effort none or --temperature default")
        return model
    if provider in ("google", "vertex"):
        # Private LangChain helper: its allowlist names the models where Google ignores temperature.
        if gen.temperature is not None and _uses_fixed_sampling_and_disallows_prefill(gen.model):
            raise ValueError(f"{gen.model} ignores temperature {gen.temperature}. Pass --temperature default")
        # google-genai reads these variables even when LangChain passes vertexai=False.
        for name in BACKEND_ENV:
            if os.getenv(name):
                raise ValueError(f"Remove {name} from the environment. --provider picks the backend")
        if provider == "vertex" and not (os.getenv("GOOGLE_API_KEY") or os.getenv("GOOGLE_CLOUD_PROJECT")):
            raise ValueError("vertex needs GOOGLE_API_KEY, or GOOGLE_CLOUD_PROJECT with gcloud auth application-default login")
        common["vertexai"] = provider == "vertex"
        if gen.effort is not None and gen.effort.isdigit():
            return ChatGoogleGenerativeAI(**common, thinking_budget=int(gen.effort))
        return ChatGoogleGenerativeAI(**common, thinking_level=gen.effort)
    raise ValueError(f"unknown provider {provider!r}: use openai, google or vertex")


def answer_runnable(model: BaseChatModel, fmt: Fmt) -> Runnable:
    """Uniform output {raw, parsed, parsing_error} for both answer formats."""
    if fmt == "structured":
        return model.with_structured_output(Answer, include_raw=True)
    return model | RunnableLambda(lambda raw: {"raw": raw, "parsed": None, "parsing_error": None})


def load_journal(path: Path) -> list[dict]:
    """Read runs.jsonl. A torn last line from a crash is cut off before new rows are appended."""
    rows, torn = read_journal(path)
    if torn:
        warnings.warn(f"{path}: dropped a torn last line of {torn} bytes", stacklevel=2)
        path.write_bytes(path.read_bytes()[:-torn])
    return rows


def execute(
    items: Sequence[Item],
    runnable: Runnable,
    gen: Generator,
    chunks: dict[str, Chunk],
    journal: Path,
    *,
    retry_errors: bool = False,
    token_budget: int | None = None,
    max_concurrency: int = 4,
) -> int:
    """Run plan items for one generator, append one journal line per item. Returns the API call count."""
    rows = load_journal(journal)
    ids = [item_id(item, gen) for item in items]
    if len(set(ids)) != len(ids):
        raise ValueError("plan has duplicate items: exp, condition, qid and repeat must be unique")
    calls, reused = _pending(items, gen, chunks, rows, retry_errors=retry_errors)

    if token_budget is not None:
        estimate = sum(len(json.dumps(group[0][1])) // CHARS_PER_TOKEN + gen.max_tokens for group in calls.values())
        if estimate > token_budget:
            raise RuntimeError(f"estimated {estimate} tokens exceed the budget of {token_budget}. No call was made.")

    timed = RunnableLambda(_timed(runnable))
    keys = list(calls)
    with journal.open("a", encoding="utf-8") as out:
        for (item, msgs, key), source in reused:
            _append(out, _reuse(_base(item, msgs, key, gen), source))
        config = {"max_concurrency": max_concurrency}
        for i, result in timed.batch_as_completed([calls[k][0][1] for k in keys], config, return_exceptions=True):
            group = calls[keys[i]]
            first = _with_result(_base(*group[0], gen), result)
            _append(out, first)
            for item, msgs, key in group[1:]:
                row = _base(item, msgs, key, gen)
                if first["status"] in TERMINAL:
                    _append(out, _reuse(row, first))
                else:
                    _append(out, row | _empty(status="error", error=first["error"]))
    return len(keys)


def _pending(
    items: Sequence[Item], gen: Generator, chunks: dict[str, Chunk], rows: Sequence[dict], *, retry_errors: bool
) -> tuple[dict[str, list[Call]], list[tuple[Call, dict]]]:
    """Items to run: no journal row yet, or an error row with retry_errors. New calls grouped by run_key, and reuses of a terminal row with the same run_key."""
    latest = {r["item"]: r for r in rows}
    done_by_key = {r["run_key"]: r for r in rows if r["status"] in TERMINAL}
    calls: dict[str, list[Call]] = {}
    reused: list[tuple[Call, dict]] = []
    for item in items:
        prev = latest.get(item_id(item, gen))
        if prev is not None and (prev["status"] in TERMINAL or not retry_errors):
            continue
        msgs = messages(item, chunks, gen.fmt)
        key = run_key(gen, context_hash(msgs), item.repeat)
        if key in done_by_key:
            reused.append(((item, msgs, key), done_by_key[key]))
        else:
            calls.setdefault(key, []).append((item, msgs, key))
    return calls, reused


def _timed(runnable: Runnable) -> Callable[[Messages], tuple[dict, float]]:
    def call(msgs: Messages) -> tuple[dict, float]:
        start = time.perf_counter()
        out = runnable.invoke(msgs)
        return out, (time.perf_counter() - start) * 1000

    return call


def _base(item: Item, msgs: Messages, key: str, gen: Generator) -> dict:
    return {
        "run_key": key,
        "item": item_id(item, gen),
        "exp": item.exp,
        "condition": item.condition,
        "qid": item.qid,
        "generator": gen.name,
        "model": gen.model,
        "fmt": gen.fmt,
        "repeat": item.repeat,
        "chunk_ids": list(item.chunk_ids),
        "synthetic": item.synthetic,
        "context_hash": context_hash(msgs),
    }


def _with_result(row: dict, result: tuple[dict, float] | Exception) -> dict:
    if isinstance(result, Exception):
        return row | _empty(status="error", error=f"{type(result).__name__}: {result}")
    out, latency_ms = result
    raw: AIMessage = out["raw"]
    served = raw.response_metadata.get("model_name")
    # Gemini serves gemini-3.6-flash for a gemini-3.5-flash request. A pinned name is no guarantee.
    if served and not served.startswith(row["model"]):
        return row | _empty(status="error", error=f"API served {served}, not {row['model']}")
    text = str(raw.text)
    parsed = out["parsed"].model_dump() if out["parsed"] is not None else None
    finish = str(raw.response_metadata.get("finish_reason", "")).lower()
    if finish in TRUNCATED:
        status = "truncated"
    elif finish in REFUSED or raw.additional_kwargs.get("refusal") or (not text.strip() and parsed is None):
        status = "refused"
    else:
        status = "ok"
    if row["fmt"] == "answer_line":
        parse = "text"
    else:
        parse = "structured" if parsed is not None else "fallback"
    usage = raw.usage_metadata or {}
    return row | {
        "model_returned": served,
        "response": text,
        "parsed": parsed,
        "parse": parse,
        "status": status,
        "finish_reason": finish or None,
        "reused_from": None,
        "error": None if out["parsing_error"] is None else repr(out["parsing_error"]),
        "latency_ms": round(latency_ms),
        "tokens_in": usage.get("input_tokens"),
        "tokens_out": usage.get("output_tokens"),
        "ts_utc": _now(),
    }


def _empty(*, status: str, error: str | None) -> dict:
    fields = ("model_returned", "response", "parsed", "parse", "finish_reason", "reused_from")
    return dict.fromkeys(fields) | {
        "status": status,
        "error": error,
        "latency_ms": None,
        "tokens_in": None,
        "tokens_out": None,
        "ts_utc": _now(),
    }


def _reuse(row: dict, source: dict) -> dict:
    """Copy of the source response without an API call. Cost sums skip rows with reused_from."""
    copied = {k: v for k, v in source.items() if k not in row}
    return row | copied | {"reused_from": source["reused_from"] or source["item"], "ts_utc": _now()}


def _append(out: TextIO, row: dict) -> None:
    out.write(json.dumps(row, ensure_ascii=False) + "\n")
    out.flush()


def _now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m mkr.run", description="Run a context plan on one generator.")
    p.add_argument("plan", type=Path)
    p.add_argument("--chunks", type=Path, default=Path("data/chunks.jsonl"))
    p.add_argument("--journal", type=Path, default=Path("runs.jsonl"))
    p.add_argument("--generator", required=True, help="Role label, for example A or B")
    p.add_argument("--provider", choices=("openai", "google", "vertex"), required=True, help="google is the AI Studio API, vertex is Vertex AI")
    p.add_argument("--model", required=True, help="Pinned model snapshot")
    p.add_argument("--fmt", choices=("structured", "answer_line"), required=True)
    p.add_argument("--max-tokens", type=int, default=400)
    p.add_argument("--effort", required=True, help="none for gpt-5.4-mini, minimal for gemini-3.6-flash, low for gemini-3.8-flash, 0 for gemini-2.5-flash")
    p.add_argument(
        "--temperature",
        type=lambda s: None if s == "default" else float(s),
        required=True,
        help="0, or default for a model with fixed sampling such as gemini-3.6-flash",
    )
    p.add_argument("--token-budget", type=int)
    p.add_argument("--retry-errors", action="store_true")
    p.add_argument("--rpm", type=float, help="Requests per minute cap, for example the AI Studio free tier limit. Default: no cap")
    p.add_argument("--timeout", type=float, default=60, help="Seconds per API attempt. Use 300 for gemini-3.8-flash")
    args = p.parse_args(argv)
    if args.rpm is not None and args.rpm <= 0:
        p.error("--rpm must be above 0")
    if args.timeout <= 0:
        p.error("--timeout must be above 0")
    if args.max_tokens <= 0:
        p.error("--max-tokens must be above 0")
    if args.token_budget is not None and args.token_budget < 0:
        p.error("--token-budget must be 0 or above")

    gen = Generator(args.generator, args.model, args.fmt, args.max_tokens, args.effort, args.temperature)
    n = execute(
        load_plan(args.plan),
        answer_runnable(chat_model(args.provider, gen, rpm=args.rpm, timeout=args.timeout), args.fmt),
        gen,
        load_chunks(args.chunks),
        args.journal,
        retry_errors=args.retry_errors,
        token_budget=args.token_budget,
    )
    print(f"{n} API calls, journal {args.journal}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
