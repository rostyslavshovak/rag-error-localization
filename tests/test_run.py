import json
import threading
from pathlib import Path

import pytest
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from mkr.contexts import WORKING_K, plan_e1, plan_e4
from mkr.data import Answer, Chunk, Fact, FactRef, Item, Question, RefValue
from mkr.run import BACKEND_ENV, Generator, _sha, chat_model, context_hash, execute, load_journal, main, messages, run_key

GEN = Generator("A", "model-x", "answer_line", max_tokens=100)
CHUNKS = {
    cid: Chunk(chunk_id=cid, doc="AMZN-10K-2023", fiscal_period="FY2023", section="s", page=1, ordinal=i, text=text, n_tokens=3)
    for i, (cid, text) in enumerate([("c1", "alpha text"), ("c2", "beta text"), ("c3", "gamma text")])
}


class FakeModel:
    """Counts calls. Fails on prompts that contain any text from `fail_on`."""

    def __init__(
        self, *, finish: str = "stop", content: str = "ANSWER: $1 billion", fail_on: tuple[str, ...] = (), served: str = "model-x"
    ):
        self.calls = 0
        self._lock = threading.Lock()
        self.finish = finish
        self.content = content
        self.fail_on = fail_on
        self.served = served

    def __call__(self, msgs: list[tuple[str, str]]) -> dict:
        with self._lock:
            self.calls += 1
        if any(f in msgs[-1][1] for f in self.fail_on):
            raise TimeoutError("simulated timeout after SDK retries")
        raw = AIMessage(
            content=self.content,
            response_metadata={"finish_reason": self.finish, "model_name": self.served},
            usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        )
        return {"raw": raw, "parsed": None, "parsing_error": None}


def _item(exp: str = "E4", condition: str = "gold", qid: str = "q1", repeat: int = 0, chunk_ids=("c1",)) -> Item:
    return Item(exp, condition, qid, f"question {qid}?", repeat, tuple(chunk_ids))


def _run(items, model: FakeModel, journal: Path, **kwargs) -> int:
    return execute(items, RunnableLambda(model), GEN, CHUNKS, journal, **kwargs)


def test_prompt_holds_exactly_the_state_chunks_in_order() -> None:
    prompt = messages(_item(chunk_ids=("c3", "c1")), CHUNKS, "answer_line")[-1][1]
    assert prompt.index("gamma") < prompt.index("alpha")
    assert "beta" not in prompt
    closed = messages(_item(condition="none", chunk_ids=()), CHUNKS, "answer_line")[-1][1]
    assert "Context" not in closed


def test_synthetic_chunk_replaces_text() -> None:
    item = Item("E2", "conflicting", "q1", "q?", 0, ("c1", "syn:1"), {"syn:1": "perturbed text"})
    assert "perturbed text" in messages(item, CHUNKS, "answer_line")[-1][1]


def test_second_run_makes_no_calls(tmp_path: Path) -> None:
    journal = tmp_path / "runs.jsonl"
    items = [_item(repeat=r) for r in range(3)]
    model = FakeModel()
    assert _run(items, model, journal) == 3  # repeat is part of the key
    assert _run(items, model, journal) == 0
    assert model.calls == 3
    assert len(load_journal(journal)) == 3


def test_same_context_in_another_experiment_is_reused(tmp_path: Path) -> None:
    journal = tmp_path / "runs.jsonl"
    model = FakeModel()
    _run([_item(exp="E1", condition="k1_off")], model, journal)
    _run([_item(exp="E4", condition="gold")], model, journal)
    rows = load_journal(journal)
    assert model.calls == 1
    assert rows[1]["reused_from"] == rows[0]["item"]
    assert rows[1]["response"] == rows[0]["response"]


def test_e1_off_at_working_k_is_e4_ret_repeat_0() -> None:  # H1 noise floor
    q = Question(qid="q1", question="q?", answer_type="numeric", reference=[RefValue(value=1, unit="USD")],
                 reference_text="1", q_type="single", facts=[Fact(fact_id="f1", chunk_ids=["c2"])])
    pools = {"q1": ["c3", "c2", "c1"]}
    e1 = next(i for i in plan_e1([q], pools, lambda _, ids: [0.0] * len(ids)) if i.condition == f"k{WORKING_K}_off")
    e4 = next(i for i in plan_e4([q], CHUNKS, {"f1": FactRef(q.reference[0], frozenset())}, pools, k=WORKING_K) if i.condition == "ret" and i.repeat == 0)

    def key(item: Item) -> str:
        return run_key(GEN, context_hash(messages(item, CHUNKS, GEN.fmt)), item.repeat)

    assert key(e1) == key(e4)


def test_duplicate_contexts_in_one_plan_cost_one_call(tmp_path: Path) -> None:
    journal = tmp_path / "runs.jsonl"
    model = FakeModel()
    assert _run([_item(condition="dense"), _item(condition="ce")], model, journal) == 1
    assert [r["reused_from"] is None for r in load_journal(journal)] == [True, False]


def test_error_is_logged_and_plan_continues(tmp_path: Path) -> None:
    journal = tmp_path / "runs.jsonl"
    model = FakeModel(fail_on=("question q2",))
    _run([_item(qid="q1"), _item(qid="q2"), _item(qid="q3")], model, journal)
    status = {r["qid"]: r["status"] for r in load_journal(journal)}
    assert status == {"q1": "ok", "q2": "error", "q3": "ok"}
    assert _run([_item(qid="q2")], FakeModel(), journal) == 0
    assert _run([_item(qid="q2")], FakeModel(), journal, retry_errors=True) == 1


def test_torn_last_line_is_repaired_without_duplicates(tmp_path: Path) -> None:
    journal = tmp_path / "runs.jsonl"
    items = [_item(qid=f"q{i}") for i in range(3)]
    _run(items[:2], FakeModel(), journal)
    text = journal.read_text(encoding="utf-8")
    journal.write_text(text[: len(text) - 40], encoding="utf-8")  # crash inside the second row
    with pytest.warns(UserWarning, match="torn last line"):
        _run(items, FakeModel(), journal)
    item_ids = [r["item"] for r in load_journal(journal)]
    assert sorted(item_ids) == sorted(set(item_ids))
    assert len(item_ids) == 3


@pytest.mark.parametrize(
    ("finish", "content", "status"),
    [("length", "ANSWER: 1", "truncated"), ("MAX_TOKENS", "x", "truncated"), ("SAFETY", "", "refused"), ("stop", "", "refused")],
)
def test_status_from_finish_reason(tmp_path: Path, finish: str, content: str, status: str) -> None:
    journal = tmp_path / "runs.jsonl"
    _run([_item()], FakeModel(finish=finish, content=content), journal)
    assert load_journal(journal)[0]["status"] == status


def test_budget_gate_stops_before_any_call(tmp_path: Path) -> None:
    model = FakeModel()
    with pytest.raises(RuntimeError, match="exceed the budget"):
        _run([_item()], model, tmp_path / "runs.jsonl", token_budget=10)
    assert model.calls == 0


def test_key_covers_generation_settings() -> None:
    other = Generator("A", "model-x", "answer_line", max_tokens=200)
    assert run_key(GEN, "sha256:c", 0) != run_key(other, "sha256:c", 0)
    assert run_key(GEN, "sha256:c", 0) != run_key(GEN, "sha256:c", 1)
    thinking = Generator("A", "model-x", "answer_line", max_tokens=100, effort="minimal")
    assert run_key(GEN, "sha256:c", 0) != run_key(thinking, "sha256:c", 0)


def test_answer_schema_matches_the_journal() -> None:
    # Every structured run_key in runs.jsonl hashes this schema, docstrings and Field descriptions included
    assert _sha(Answer.model_json_schema()) == "sha256:da45a68545ba111f2e838bbea310b78af8101a22ebd186fe9a49822bcb656205"


def test_rerouted_model_is_an_error_not_an_answer(tmp_path: Path) -> None:
    _run([_item()], FakeModel(served="model-y"), tmp_path / "runs.jsonl")
    [row] = load_journal(tmp_path / "runs.jsonl")
    assert row["status"] == "error" and "model-y" in row["error"]
    _run([_item(qid="q2")], FakeModel(served="model-x-2026-03-17"), tmp_path / "runs.jsonl")
    assert load_journal(tmp_path / "runs.jsonl")[-1]["status"] == "ok"


def test_generation_settings_reach_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("OPENAI_API_KEY", "test")
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    with pytest.raises(ValueError, match="ignores temperature"):
        chat_model("openai", Generator("A", "gpt-5.4-mini-2026-03-17", "structured", 400, effort=None))
    assert chat_model("openai", Generator("A", "gpt-5.4-mini-2026-03-17", "structured", 400, effort="none")).temperature == 0.0
    assert chat_model("google", Generator("B", "gemini-2.5-flash", "structured", 400, effort="0")).thinking_budget == 0
    fixed = chat_model("google", Generator("B", "gemini-3.6-flash", "structured", 400, effort="minimal", temperature=None))
    assert fixed.thinking_level == "minimal"
    with pytest.raises(ValueError, match="ignores temperature"):
        chat_model("google", Generator("B", "gemini-3.6-flash", "structured", 400, effort="minimal"))


GEMINI = Generator("B", "gemini-3.6-flash", "structured", 1024, effort="minimal", temperature=None)


@pytest.fixture
def clean_google_env(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    for name in ("GOOGLE_API_KEY", "GEMINI_API_KEY", "GOOGLE_CLOUD_PROJECT", "GOOGLE_CLOUD_LOCATION", *BACKEND_ENV):
        monkeypatch.delenv(name, raising=False)
    return monkeypatch


@pytest.mark.parametrize("name", BACKEND_ENV)
def test_backend_env_is_refused(clean_google_env: pytest.MonkeyPatch, name: str) -> None:
    # google-genai would switch google to Vertex behind LangChain's back.
    clean_google_env.setenv("GOOGLE_API_KEY", "test")
    clean_google_env.setenv(name, "true")
    with pytest.raises(ValueError, match=f"Remove {name}"):
        chat_model("google", GEMINI)


def test_vertex_takes_a_key_or_a_project(clean_google_env: pytest.MonkeyPatch) -> None:
    with pytest.raises(ValueError, match="vertex needs GOOGLE_API_KEY"):
        chat_model("vertex", GEMINI)
    clean_google_env.setenv("GOOGLE_API_KEY", "test")
    assert not chat_model("google", GEMINI).client.vertexai
    keyed = chat_model("vertex", GEMINI).client
    assert (keyed.vertexai, keyed._api_client.api_key, keyed._api_client.project) == (True, "test", None)
    clean_google_env.setenv("GOOGLE_CLOUD_PROJECT", "test-project")
    clean_google_env.setenv("GOOGLE_CLOUD_LOCATION", "europe-west4")
    # Project and location win over the key, and auth falls to ADC.
    adc = chat_model("vertex", GEMINI).client._api_client
    assert (adc.project, adc.location, adc.api_key) == ("test-project", "europe-west4", None)


def test_rpm_caps_the_request_rate(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GOOGLE_API_KEY", "test")
    gen = Generator("B", "gemini-3.6-flash", "structured", 1024, effort="minimal", temperature=None)
    assert chat_model("google", gen).rate_limiter is None
    limiter = chat_model("google", gen, rpm=10).rate_limiter
    assert limiter.requests_per_second == pytest.approx(10 / 60)
    assert limiter.max_bucket_size == 1


def test_duplicate_plan_items_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="duplicate items"):
        _run([_item(), _item()], FakeModel(), tmp_path / "runs.jsonl")


def test_journal_rows_are_json_lines(tmp_path: Path) -> None:
    journal = tmp_path / "runs.jsonl"
    _run([_item()], FakeModel(), journal)
    row = json.loads(journal.read_text(encoding="utf-8").splitlines()[0])
    assert row["tokens_in"] == 10
    assert row["model_returned"] == "model-x"
    assert row["parse"] == "text"


@pytest.mark.parametrize(("option", "value"), [("--max-tokens", "0"), ("--token-budget", "-1"), ("--timeout", "0"), ("--rpm", "0")])
def test_cli_rejects_a_bound_before_any_model(option: str, value: str, capsys: pytest.CaptureFixture[str]) -> None:
    args = ["plan.jsonl", "--generator", "A", "--provider", "openai", "--model", "m", "--fmt", "structured", "--effort", "none", "--temperature", "0"]
    with pytest.raises(SystemExit):
        main([*args, option, value])
    # Any argparse error exits, so the message must name the rejected option
    assert f"{option} must be" in capsys.readouterr().err
