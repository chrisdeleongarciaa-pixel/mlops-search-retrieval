# Running the research agent on a rented A100

Three sessions on one vast.ai VM with an 80 GB A100, under the existing launcher, guard and monitor ([infra/gpu/README.md](../README.md)). Stop the instance between sessions (the disk persists and every stage resumes from `var/stages`); destroy it only after session C. [Contract and preregistration](../../../docs/contracts/research-agent.md)

## Budget: US$15 in total

Planning figures from November's vast.ai medians (A100 SXM4 ≈ US$0.84/h); the guard's `BUDGET_USD` binds, not these numbers.

| Session | Phase | What runs | Cap |
| --- | --- | --- | --- |
| A | `AGENT-A` | Projection and retrieval service, stores, vLLM, rerankers, Prompt Guard, MCP servers, **serving gate**, reranker choice on B1 dev, declarations, B0/B1/B2 dev, the agent on dev-iter64 | 4 h, US$4 |
| B | `AGENT-B` | Prompt iteration on dev-iter64 (one commit per change), then the agent and ablations on full dev, SciFact train subset, injection dev cases, power projection | 4 h, US$4 |
| C | `AGENT-C` | Every test configuration once, the preregistered analysis | 3 h, US$3 |
| — | — | Reserve for a failed gate or a restart | US$4 |

What makes it fit: stores are built on CPU while vLLM downloads; prompt iteration uses 64 questions; the thinking ablation runs on 64 questions only; B0 and B1 call no model.

## Host

| Requirement | Why |
| --- | --- |
| One A100 80 GB (`vast.py offers --phase AGENT-A` filters on it) | vLLM takes 80 % of GPU memory for the FP8 weights (≈ 36 GB) and KV cache; the TEI encoder, two rerankers and Prompt Guard share the rest. |
| 60 GB RAM, 160 GB disk, 12 cores | The LitSearch full texts (≈ 1.3 GB parquet), the stores, the Vespa projection, images and weights. |
| `HF_TOKEN` with access granted to `meta-llama/Llama-Prompt-Guard-2-22M` | The model is gated; request access before renting. |

## Procedure

```bash
python infra/gpu/vast/vast.py offers --phase AGENT-A
python infra/gpu/vast/vast.py create OFFER --phase AGENT-A --authorized-key ~/.ssh/id_ed25519.pub
VAST_API_KEY_FILE=... HF_TOKEN_FILE=... bash infra/gpu/vast/launch.sh INSTANCE HOST PORT PRICE 4 4 AGENT-A
python infra/gpu/vast/vast.py monitor INSTANCE --out var/agent-a --max-hours 4
```

Session A ends with `var/reports/serving-gate.json` and a commit that declares every configuration under `config/runs/agent/`. Pull that commit back before session B. **If the gate fails** (invalid JSON, under 300 output tokens/s at concurrency 16, or Prompt Guard / reranker checks), stop: no measurement has been made, so the study moves to an L40S (FP8 native, 48 GB; set `GPU_SHARE=0.85`) and every number will come from that configuration.

Session B: between iterations, change a prompt in `src/search_retrieval/agent/prompts/`, commit, and rerun `agent_run config/runs/agent/agent.dev-iter64.toml var/runs/agent.dev-iter64.$(git rev-parse --short HEAD)`. A prompt change is a code change: re-declare the configurations at the new commit (`declare_agent`) before the full-dev runs, so the dev twins that test reports check against carry the final code commit.

Session C reads the test splits. It runs only after the development configurations it reports are committed; `agent_bench.py report` refuses otherwise.

## Outputs

`var/runs/NAME.SPLIT/` holds `run.trec`, `per-query.jsonl`, `manifest.json`, `timings.json`, `questions.jsonl` and `cassette.jsonl.gz`. The cassette replays the run offline: `python evaluation/agent_bench.py replay var/runs/NAME.SPLIT --data-dir var/data`. Selected evidence is copied to `evaluation/evidence/` with hashes; cassettes of test runs go to a release asset.
