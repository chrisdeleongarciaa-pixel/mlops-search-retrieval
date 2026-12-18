# Verification: research agent

[Contract](../contracts/research-agent.md) · [Decision 0008](../../engineering/decisions/0008-research-agent.md)

## Executed on CPU (2026-12-18)

Runtime: CPython 3.12, the CPU, PDF, ANN and agent locks installed together with `--require-hashes` in a fresh virtual environment (the Tests workflow's install). The agent lock conflicts with the dense-encoder lock (packaging, idna), so the witness workflow runs `tests/agent` in a separate environment.

| Check | Outcome |
| --- | --- |
| `python -m unittest discover -s tests/unit` and `-s tests/contract` | 49 and 27 tests, OK (unchanged suites) |
| `python -m unittest discover -s tests/agent` | 36 tests, OK (new: store, MCP tool contract through the SDK client, graph, API) |
| `python -m unittest discover -s evaluation` | 127 tests, OK (14 new: SciFact metrics, bench, injection suite, MCP over Streamable HTTP) |
| SciFact metrics against the official evaluator (allenai/scifact 68b98a5, `verisci/evaluate/lib/metrics.py`), 200 generated gold/prediction sets | Maximum absolute difference 0.0 on all twelve precision, recall and F1 values. `evaluation/crosscheck_scifact_official.py` |
| Record → replay of a concurrent agent run (two questions, reflection on) | `run.trec` and `per-query.jsonl` byte-identical; a request changed by one space fails the replay |
| Agent ↔ scisearch-mcp over Streamable HTTP (uvicorn), four concurrent runs on one session, retrieval through the service's HTTP contract | Identical rankings; 12 retrieval calls, as derived (3 searches × 4 runs) |
| `bash -n` on `infra/gpu/run-all.sh` and `infra/gpu/agent/phase.sh` | OK. The phase has not run on a GPU host. |

## Not executed

Nothing on a GPU has run. In particular:

- **FP8 MoE on Ampere.** The Qwen3.6-35B-A3B FP8 checkpoint on an A100 relies on vLLM's weight-only FP8 path; vLLM's recipe for this model lists H100/H200 and Blackwell, not A100. The serving gate decides before any measurement.
- **TEI and Prompt Guard 2.** The model is DeBERTa-v2 and tagged for TEI on its card; the pinned TEI 1.9.4 image has not loaded it here. Access to `meta-llama/Llama-Prompt-Guard-2-22M` is gated and must be granted to the token on the host.
- **Label names of Prompt Guard 2** in TEI's `/predict` (`LABEL_1` assumed malicious) are checked by the gate on a known injection and a benign sentence.
- **SciFact release hashes** are written on first download and committed before any run (`prepare_scifact.py`); the archive could not be fetched from this environment.
- No quality, latency or cost figure exists yet.
