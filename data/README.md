# Data

The data set has three layers: the source filings, the question set built from them, and the run plans and journal of the experiments. The [main README](../README.md) shows the pipeline that connects them and the commands that rebuild each file.

## Source filings

`data/edgar/` holds five filings of Amazon.com, Inc. (CIK 0001018724) in inline XBRL, unchanged from SEC EDGAR. A chunk identifier is `uuid5` of the file stem, the chunk position and the SHA-256 of the chunk text, so `mkr.ingest build` reproduces `chunks.jsonl` only from these exact bytes.

| File | Form | Period end | SHA-256 |
| --- | --- | --- | --- |
| `amzn-20231231.htm` | 10-K | 2023-12-31 | `1b36ed079366252db5677723a47eeaa61e8b7c88264e4eb745bed466ecaaba92` |
| `amzn-20241231.htm` | 10-K | 2024-12-31 | `09c45c6d0b71cdb10ab69c198ee5fbb7d778d69945fb21ae9f9eb7ce9011f196` |
| `amzn-20251231.htm` | 10-K | 2025-12-31 | `6cccbb8fb9573f13a2939042245cdfebd0db9ea7e4cbf342f6a3ef3a8effb05c` |
| `amzn-20260331.htm` | 10-Q | 2026-03-31 | `2347b6d30f17c8af8f1b03448aca1e39d835d11cbccae0338d3e1ba5242beda3` |
| `amzn-20260630.htm` | 10-Q | 2026-06-30 | `b011783d454f1ee6926a51b258e1a83f3142b9a24b97d25a16bcb67421d2dce0` |

## Files

| File | Records | Content | Produced by |
| --- | ---: | --- | --- |
| `chunks.jsonl` | 1126 | Chunk text with `chunk_id`, `doc`, `fiscal_period`, `section`, `page`, `ordinal`, `n_tokens` | `mkr.ingest build` |
| `facts.jsonl` | 5489 | iXBRL facts: `fact_id` (`concept\|period\|dims\|unit`), value, scale, decimals, `chunk_ids` of the chunks that tag it | `mkr.ingest build` |
| `qdrant/` | 1126 vectors | Local Qdrant collection `amzn`: 1536-dimension embeddings, cosine distance | `mkr.ingest build` |
| `questions.jsonl` | 100 | The question set (format below) | `scripts/dataset/` |
| `pilot/questions.jsonl` | 20 | The pilot questions as accepted before the main set. The selection chain reads them | Kept as accepted |
| `question_wording_by_anchor.jsonl` | 82 | Question wording per anchor fact concept | Input of `write_drafts.py` |
| `review_decisions.json` | 52 | Decision per anchor fact: which untagged chunks also state the value, and wording changes | Input of `apply_review.py` |
| `review_skips.jsonl` | 1 | A fact left out of the selection, with its reason | Input of `select_facts.py` |
| `dense_top50.jsonl` | 100 | The 50 nearest chunks per question, in rank order | `mkr.ingest pools` |
| `e1x_prediction.csv`, `e4a_prediction.csv` | 100, 78 | Outcomes predicted per question before the E1X and E4A runs | Frozen before the run |
| `pilot/g1_check.jsonl` | 100 | Label check G1: pilot answers, scorer label and check label | Frozen sample |
| `h6/h6_check.jsonl` | 50 | Label check H6: answers of E4 outside the pilot set, scorer label and check label | Frozen sample |
| `../plans/*.jsonl` | 4593 | Context plans of E1 to E5, E1X, E2B, E4A. `E2.skipped.jsonl` lists 25 E2 items without a valid defect | `mkr.contexts`, `explore.py` |
| `../runs.jsonl` | 4798 | Run journal (format below) | `mkr.run` |

`questions_with_hard_negatives.jsonl` and `facts.csv` stand outside the repository: `mkr.data negatives` and `mkr.data facts` rebuild them with the same bytes.

## Record formats

**Question** (`questions.jsonl`, model `mkr.data.Question`):

| Field | Content |
| --- | --- |
| `qid` | `p01` to `p20` for the pilot set, `q021` to `q100` for the main set |
| `question`, `q_type` | The question text, and `single`, `multi` or `comparison` |
| `answer_type`, `options`, `answer_choice` | `numeric` or `choice`, with the options and the correct option of a choice question |
| `reference`, `reference_text` | The reference values (`value`, `scale`, `unit`, `period`) and their text as the filing states them |
| `facts` | Each fact of the answer with the `chunk_ids` that hold it: the evidence set behind the flag `e` |
| `hard_negative_ids` | Empty in this file. `mkr.data negatives` fills it for E3 |

**Journal record** (`runs.jsonl`): `item` (`exp/condition/qid/generator/repeat`), `chunk_ids` of the context, `model`, `fmt`, `run_key`, `response` and `parsed` answer, `status`, `tokens_in`, `tokens_out`, `ts_utc`. The journal only grows, and the latest record per `item` counts. `reused_from` names the record whose answer a later experiment reused for the same context.

**Label check** (`g1_check.jsonl`, `h6_check.jsonl`): one sampled card per line.

| Field | Content |
| --- | --- |
| `id`, `qid` | The card and its question |
| `scorer`, `label` | The scoring rule outcome and the check label: `correct`, `wrong`, `abstain` or `ambiguous` |
| `note` | The comment of the check label, empty for most cards |
| `items`, `n_rows` | The journal items that the card stands for, and their number |
| `stratum` | The size of the scorer stratum that the card came from. `scripts/checks/scoring_agreement.py` weights each card by it |

## License

The data that this work produced is under CC BY 4.0. The filings in `edgar/` stay outside the repository licenses. The [main README](../README.md#license) gives the details.
