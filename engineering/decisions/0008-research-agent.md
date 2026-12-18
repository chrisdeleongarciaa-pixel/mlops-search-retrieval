# 0008 · Research agent with verified citations

Decided by the project owner on 2026-12-18. [Contract and preregistration](../../docs/contracts/research-agent.md)

## Decision

| Choice | Alternatives considered | Why |
| --- | --- | --- |
| The graph owns control flow; the model fills schema-constrained JSON (vLLM guided decoding). | A free ReAct agent with native tool calling. | Evaluable node by node, cheaper, and fails less with an open model. ReAct stays as a development ablation over the same MCP tools. |
| Plan and sufficiency in one `plan` call that sees the current top results, the queries already run and returns facets and new queries. | Separate planner and sufficiency judge. | One call per round instead of two; the planner cannot repeat a search it can see. Duplicates are also removed in code. |
| The original question is always the first search; pooled candidates are RRF-fused and reranked against the original question. | Searching only the decomposed queries. | Decomposing a question that already names its paper tends to lose it. With no reflection the agent equals B1 by construction (AG-01). |
| Reranking in scisearch-mcp, by a cross-encoder served by TEI. | Reranking in the agent process. | B1 and the agent share one implementation, so the comparison isolates the agent. |
| A SQLite paper store with full texts and byte-range chunks; `read_chunks` ranks within one paper by BM25. | Indexing all full-text chunks in Vespa. | Only papers the agent opens are read: no 64,183-paper full-text projection on a US$15 budget. The index keeps ranking title + abstract, so B0 is unchanged. |
| One verifier prompt for SciFact `verify` and for the answer's sentences. | An LLM attribution judge calibrated on hand labels. | SciFact's public labels and rationales measure the verifier directly; no hand labelling, and the guardrail's error rate is a published-benchmark figure. |
| Record and replay of every model and tool exchange. | Claiming determinism at temperature 0. | Batching servers are not bitwise deterministic. Cassettes make every reported run reproducible offline. |
| LangGraph 1.3.5, MCP Python SDK 2.3.0 (`MCPServer`, `Client`), FastAPI 0.168.3, OpenTelemetry 1.46.2 with OpenInference for LangGraph, Phoenix as the trace backend. | `langchain-mcp-adapters` 0.3.x. | The adapters fail to import with MCP 2.x (issue #578); the ReAct ablation calls the MCP client directly instead of the beta `langchain[mcp]` replacement. |
| Qwen3.6-35B-A3B-FP8 on vLLM, one 80 GB A100, all reported figures. | An H100 (native FP8). | The budget: about 18 A100 hours against about 8 H100 hours at November's vast.ai medians. FP8 MoE on Ampere runs weight-only and is gated before any measurement. |

## Verification

CPU: 50 new tests across the unit, contract and evaluation suites, the SciFact metrics against the official evaluator on 200 generated prediction sets (maximum difference 0.0), and the MCP server over real Streamable HTTP. GPU figures: none yet. [Verification record](../../docs/verification/research-agent.md)

## Reopen when

- The serving gate fails on A100 (the study moves to L40S before any run), or TEI cannot serve Prompt Guard 2.
- The development power projection shows a minimum detectable nDCG@10 difference above 0.06: then report the test as underpowered or enlarge the held-out set before reading test.
- A second corpus or a second serving configuration is needed.
