# Error source localization in RAG

**Which stage of a RAG system broke the answer: retrieval, context or generation?**

![Python 3.12](https://img.shields.io/badge/python-3.12-blue) ![Code: MIT](https://img.shields.io/badge/code-MIT-green) ![Data: CC BY 4.0](https://img.shields.io/badge/data-CC%20BY%204.0-lightgrey)

This repository holds the code, data and full run journal of a method that answers that question for every wrong answer. Each question runs in three contexts: none, the retrieved chunks and the reference chunks. The chunk identifiers show whether the evidence reached the generator. A numeric scoring rule grades the answers, so no language model judges another.

Master's thesis *Оцінювання якості RAG-систем із локалізацією джерел похибок*, Lviv Polytechnic National University, 2026. Test bed: 100 questions about five Amazon 10-K and 10-Q filings, two generators, five experiments.

## At a glance

| Value | Finding | Thesis |
| --- | --- | --- |
| **39 of 43** | wrong answers of generator A come from retrieval | Fig. 4.9 |
| **37 of 39** | retrieval errors corrected by adding the missing chunks. A control arm with other chunks corrects 0 of 39 | Table 4.6 |
| **1.3 pp** | mean gap between predicted and measured accuracy over 9 retrieval configurations, 3.0 pp at most | Fig. 4.16 |
| **κ = 0.976** | agreement of the scoring rule with a label check of 100 answers (1.000 on 50 more) | Table 4.6 |

## How the method classifies a wrong answer

| Class | Retrieved context | Evidence in it | Reference context |
| --- | :---: | :---: | :---: |
| `RET` retrieval error | wrong | no | correct |
| `CTX` context error | wrong | yes | correct |
| `GEN` generation error | wrong | any | wrong |

An answer is correct when its amount is within 1 % of the reference and within one unit of its last stated digit. A percentage must be within 0.1 pp. Three repeats per context give the outcome by majority. A correct answer is `OK` with the evidence in the context, or `OK_MASKED` without it. `mkr.analyze.RULES` holds the full table.

## Quick start

Python 3.12 and [uv](https://docs.astral.sh/uv/). No API key: every result rebuilds offline from `runs.jsonl`.

```bash
uv sync
uv run python -m mkr.data negatives --pools data/dense_top50.jsonl --out data/questions_with_hard_negatives.jsonl
uv run python -m mkr.analyze
uv run python scripts/exploratory/explore.py tables
git diff --exit-code results/                     # all 32 tables match the committed ones
uv run pytest                                     # 251 passed
uv run python scripts/checks/reliability.py       # table 4.6, rows 3 to 6
uv run python scripts/checks/scoring_agreement.py # G1: Cohen κ on y 0.976
uv run python scripts/checks/scoring_agreement.py data/h6/h6_check.jsonl  # H6: 1.000
uv run python scripts/figures/make_figures.py     # 10 figures in results/figures/
```

The first test run downloads the `o200k_base` vocabulary of `tiktoken`.

## What is inside

```text
mkr/                 scoring rule, parsing and index, context plans, generator calls, analysis
scripts/dataset/     question set assembly
scripts/exploratory/ additional tables
scripts/checks/      checks of table 4.6
scripts/figures/     result figures
tests/               offline tests
data/                filings, chunks, facts, questions, vector index, label checks
plans/               context plans of the eight runs
runs.jsonl           every generator answer: 4798 records
results/             result tables
```

[`data/README.md`](data/README.md) describes each data file and its record format.

<details>
<summary><b>Pipeline</b></summary>

The stages inside the box call a model, so the repository keeps their outputs.

```mermaid
flowchart LR
    accTitle: Pipeline from the filings to the result tables
    subgraph STORED ["Stages with model calls: outputs stored"]
        BUILD["mkr.ingest build"] -->|"chunks, facts, index"| POOLS["mkr.ingest pools"]
        POOLS -->|"dense_top50.jsonl"| PLANS["mkr.contexts"]
        PLANS -->|"plans/*.jsonl"| RUN["mkr.run"]
    end
    EDGAR[("data/edgar/<br>5 filings")] -->|"iXBRL HTML"| BUILD
    BUILD -->|"facts"| QSET["scripts/dataset/"]
    QSET -->|"questions.jsonl"| POOLS
    RUN -->|"runs.jsonl"| ANALYZE["mkr.analyze<br>explore.py tables"]
    ANALYZE -->|"results/*.csv"| REPORT["scripts/checks/<br>scripts/figures/"]
```

</details>

<details>
<summary><b>Experiments and models</b></summary>

| Run | Items | Varies |
| --- | ---: | --- |
| E1 | 800 | k = 1, 3, 5, 10 chunks, without and with reranking of the top 20 |
| E2 | 710 | Missing, incomplete and conflicting evidence. 5 random negatives. 2, 5 and 10 hard negatives |
| E3 | 768 | 0, 2, 5 and 10 hard negatives ranked with the evidence by dense and cross-encoder scores |
| E4, E5 | 900 each | No context, retrieved context and reference context for generator A (E4) and B (E5) |
| E1X | 100 | Hybrid retrieval: BM25 and dense lists joined by reciprocal rank fusion, k = 5 |
| E2B | 181 | Generator B on missing and conflicting evidence |
| E4A | 234 | The 39 retrieval errors of A with the missing chunks added, and a control arm with other chunks |

Generator A is `gpt-5.4-mini-2026-03-17` at temperature 0, generator B is `gemini-3.6-flash` on Vertex AI. Embeddings come from `text-embedding-3-small`, reranking and cross-encoder scores from `BAAI/bge-reranker-base`. E1X, E2B and E4A ran against predictions frozen before the run.

</details>

<details>
<summary><b>Where each thesis result comes from</b></summary>

| Thesis | File |
| --- | --- |
| Figures 4.1, 4.2 | `results/e1.csv` |
| Table 4.2, figures 4.4, 4.5 | `results/e2.csv` |
| Table 4.3, figures 4.8, 4.9 | `results/classes.csv`, `results/shares.csv` |
| Table 4.7, figure 4.17 | `results/hypotheses.csv` |
| Figures 4.13, 4.15, 4.16 | `results/exploratory/journal_gate.csv`, `repair.csv`, `forecast.csv` |
| Table 4.6 | `scripts/checks/scoring_agreement.py`, `scripts/checks/reliability.py` |

Numbers such as `(2.9)` in code comments are the formulas of thesis chapter 2.

</details>

<details>
<summary><b>Rerunning the model stages</b></summary>

A new embedding run can reorder near-tie chunks, and a repeated generator request can return another answer. `mkr.run` skips each request that already stands in `runs.jsonl`, so a rerun of a stored plan makes no call. New calls read their keys from `.env` through `uv run --env-file .env`.

| Variable | Required | Default | Meaning |
| --- | --- | --- | --- |
| `OPENAI_API_KEY` | For new embeddings or generator A requests | none | OpenAI key |
| `GOOGLE_API_KEY` | For new generator B requests | none | Google Cloud key for Vertex AI |

To rebuild the question set from the facts, run `uv run python -m mkr.data facts`, then `scripts/dataset/select_facts.py`, `write_drafts.py` and `apply_review.py`. The chain writes `data/questions.jsonl` with the same bytes.

</details>

## License and citation

Code: [MIT](LICENSE). Data produced by this work: [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The SEC filings in `data/edgar/` are public documents of Amazon.com, Inc., stored unchanged and outside these licenses.

Shovak R. *Оцінювання якості RAG-систем із локалізацією джерел похибок*: master's thesis. Lviv Polytechnic National University, 2026. GitHub reads the same record from [`CITATION.cff`](CITATION.cff).
