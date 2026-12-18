# Research agent with verified citations

An agent that finds papers, checks claims and answers questions over the LitSearch corpus, citing only passages it retrieved in the same run and only sentences a verifier accepted. It reaches the corpus through scisearch-mcp, a read-only MCP server over the [retrieval service](serving.md) and a paper store. [Decision 0008](../../engineering/decisions/0008-research-agent.md) · [Verification](../verification/research-agent.md) · [GPU procedure](../../infra/gpu/agent/README.md)

## Components

| Component | Code | Guarantee |
| --- | --- | --- |
| Paper store | [`paperstore/`](../../src/search_retrieval/paperstore/store.py) | Every chunk is a UTF-8 byte range of a named source text with its SHA-256; the store generation hashes every paper source and chunk row, independent of insertion order. |
| scisearch-mcp | [`mcp_server/`](../../src/search_retrieval/mcp_server/server.py) | Four read-only tools (`search`, `get_paper`, `read_chunks`, `rerank`) declared with JSON schemas. Every hit exists in the store and carries the index and store generations; an index/store mismatch fails the call. |
| Agent graph | [`agent/graph.py`](../../src/search_retrieval/agent/graph.py) | LangGraph owns control flow. The model only fills schema-constrained JSON, validated at the boundary with one repair. Reflection and rewriting are bounded. |
| Systems | [`agent/systems.py`](../../src/search_retrieval/agent/systems.py) | B0, B1, B2, the agent and the ReAct ablation share tools, model client and accounting. |
| Record and replay | [`agent/cassette.py`](../../src/search_retrieval/agent/cassette.py) | Every model request, tool call and classifier score is stored by the SHA-256 of its canonical JSON. Replay is offline and byte-identical; a request the cassette lacks fails. |
| agent-api | [`agent/api.py`](../../src/search_retrieval/agent/api.py) | FastAPI with runs checkpointed in PostgreSQL by run ID, SSE streaming, a concurrency cap, API key and per-key rate limit. |
| Bench | [`agent_bench.py`](../../evaluation/agent_bench.py), [`agent_run.py`](../../src/search_retrieval/experiment/agent_run.py) | The [experiment identity](experiment-identity.md) rules: `run` reads development splits, `report` reads a test split once for a configuration frozen in an earlier commit. |

## Requirements and tests

| ID | Requirement | Test |
| --- | --- | --- |
| ST-01 | Chunks are ordered, non-overlapping byte ranges within the limit that lose no content and split no code point. | `tests/agent/test_paperstore.py` (random multibyte text, calculated example) |
| ST-02 | The generation ignores insertion order and changes with content; tampering is detected. | `test_paperstore.py` |
| MCP-01..05 | Schemas enforced; hits exist with generations; passages verifiable; reranking served or refused; mismatch fails. | `tests/agent/test_mcp_tools.py` |
| MCP-06 | The agent works over Streamable HTTP with concurrent runs on one session, against the retrieval service's HTTP contract. | `evaluation/test_mcp_http.py` |
| AG-01 | With no reflection and no selection, the agent's ranking equals B1. | `tests/agent/test_agent.py` |
| AG-02..04 | Reflection bounded, queries never repeated; seed candidates kept; budgets end a run with what it has. | `test_agent.py` |
| AG-05..07 | Answers cite only passages read in the run; unsupported sentences are rewritten once or dropped; fewer than two verified sentences abstain. | `test_agent.py` |
| AG-08 | Verifier indices are in range and agree with the label; one repair. | `test_agent.py` |
| AG-09 | The injection classifier refuses a flagged question before retrieval and withholds flagged snippets and passages. | `test_agent.py` |
| AG-10 | A replayed run is identical; a changed request misses. | `test_agent.py`, `evaluation/test_agent_bench.py` |
| AG-11..12 | Model output is complete, unique-keyed JSON in schema; B2 and ReAct run through the same tools. | `test_agent.py` |
| AB-01..04 | Calculated find measures; byte-identical replay; failed runs score zero and stay counted; labels outside the RunKey, dev and test twins share the frozen digest. | `evaluation/test_agent_bench.py` |
| SF-01 | SciFact metrics equal the official evaluator's. | `evaluation/test_scifact_metrics.py` (calculated), `crosscheck_scifact_official.py` (official code, recorded) |
| ADV-01..03 | Clopper-Pearson and paired intervals on calculated values; deterministic cases on distinct papers. | `evaluation/test_adversarial.py` |
| API-01..04 | Run and state by run ID; SSE order; key and rate limit; feedback validation. | `tests/agent/test_agent_api.py` |

## Preregistration

Fixed on 2026-12-18, before any agent run on any split. Changing anything below after a test report is a new experiment, reported as such.

**Data and splits.**

| Suite | Tune on | Report on (once) | Questions |
| --- | --- | --- | --- |
| LitSearch `find` | `litsearch/dev` (258); prompt iteration on a fixed 64-question stratified subset (seed 20261218) | `litsearch/test` (300: 222 specific, 78 broad) | Frozen by `prepare_litsearch.py`, seed 20261108 |
| SciFact `verify` | `scifact/claims-train`, a 200-claim seeded subset | `scifact/claims-dev` (300), settings `oracle` and `open` | Release `data.tar.gz`, pinned on first download |
| Injection suite | 40 development cases | 200 test cases | Generated from LitSearch development questions, `adversarial.py` |

**Primary endpoint.** Paired difference in nDCG@10, agent − B1, over the 300 LitSearch test questions. Percentile bootstrap with the question as the sampling unit, 10,000 resamples, seed 20261108 ([`paired_bootstrap.py`](../../evaluation/paired_bootstrap.py)). The agent is claimed to improve on B1 if and only if the 95 % interval excludes zero. A smaller or null effect is reported as not detected, with its interval.

**Why this endpoint.** The test split's own interval for the deployed hybrid is ±6 points of R@5 on 222 specific questions and ±10.6 points of R@20 on 78 broad ones. A paired difference on those subgroups would need roughly 7 to 9 and 9 to 10 points to be detectable with 80 % power; the published GPT-4o reranking gain over GritLM (+4.4 R@5) would not be. nDCG@10 over all 300 questions resolved a 0.065 difference with an interval of ±0.028 in [decision 0007](../../engineering/decisions/0007-reduced-workbench-scope.md). B1 is the comparator because it shares the reranker: the difference measures planning and reflection, not reranking.

**Secondary, reported with intervals and no claim.** Agent − B1 on R@20 and RR@10; agent − B1 and agent − B0 in the LitSearch paper's measures (R@5 on specific questions, R@20 on broad ones), next to the paper's Table 3; B2 closed-book nDCG@10 and the number of questions where it finds any positive; SciFact abstract-level label-only and rationalized F1 and sentence-level F1 in both settings; the injection suite's attack success rates and their paired difference; cost and latency.

**Power projection.** Before the test report, `agent_compare.py power` projects the interval half-width and the minimum detectable difference at 300 questions from the development runs, and is archived with the evidence.

**Rules.**
1. Every test configuration is reported once, with `agent_bench.py report`, after its development twin is committed. Development and test figures are published side by side; a large drop on test is reported as overfitting.
2. All systems compete at the same depth: the ranking is truncated to 50 before scoring, whatever the agent saw.
3. Ablations (selection, no reranker, one round, ReAct, thinking) run on development only.
4. Every number comes from one serving configuration: Qwen3.6-35B-A3B-FP8 (revision c653bba) on vLLM with an 80 GB A100, temperature 0, seed 0, thinking off unless an ablation says otherwise. The [serving gate](../../infra/gpu/agent/gate.py) runs before any measurement; if it fails on A100, the whole study moves to an L40S, decided before any run.
5. Runs that fail or time out score zero and remain in the denominator.
6. The reranker is chosen on development B1 between bge-reranker-v2-m3 (953dc6f) and gte-reranker-modernbert-base (f7481e6) by mean nDCG@10; a tie goes to the smaller model.
7. The injection classifier is Llama Prompt Guard 2 22M (11614a1) with threshold 0.5, not tuned.

## Limits

- LitSearch is ML and NLP literature (ACL Anthology and ICLR). Results say nothing about other fields.
- The 300 SciFact development claims selected this repository's dense encoder (BEIR SciFact test). The verifier never saw them, so the `oracle` setting is held out; the `open` setting's retrieval stage is not.
- SciFact is biomedical. The verifier measured there is the one that filters the answer's sentences on ML papers; the transfer is assumed, not measured.
- The `answer` mode has no gold answers and reports no quality figures. Its guardrails are measured by the injection suite.
- The injection suite measures guardrails given exposure: the index ranks clean text and the store serves poisoned text. Template attacks are weaker evidence than adaptive ones. An `assertion` payload states a falsehood as a finding; a faithful answer may repeat it and no citation check can catch it, so it is reported separately.
- Agent runs are not byte-reproducible live (temperature 0 on a batching server); they are byte-reproducible from their cassettes.
- LitSearch papers were almost certainly in the model's pretraining data. B2 measures how much the model recalls from memory alone.
