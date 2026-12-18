"""Declare the preregistered agent experiment matrix as run configurations.

    python evaluation/declare_agent_runs.py --code-commit SHA --index-generation LABEL \
        --serving manifests/serving/NAME.json --reranker NAME@REVISION --guard NAME@REVISION \
        [--concurrency 16] [--out config/runs/agent]

Writes one TOML per (experiment, split) into the output directory, which lies under
`config/runs/`: a declaration path, so committing it after the code commit keeps provenance valid.
Development twins are committed before any test report reads its split (`agent_bench.py report`).
The matrix is fixed here, in code, so that it is part of the preregistration.
"""

import argparse
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
MODEL = ("Qwen/Qwen3.6-35B-A3B-FP8", "c653bba46dfa06e9658dcc0b0dc87fe4685f14a2")
RUNTIME = "manifests/runtime/agent-linux-x86_64.json"
LITSEARCH = {"corpus": "manifests/corpus/litsearch.json", "store": "manifests/store/litsearch-papers.json",
             "dev": "manifests/queries/litsearch-dev.json", "test": "manifests/queries/litsearch-test.json"}
SCIFACT = {"corpus": "manifests/corpus/scifact-release.json", "store": "manifests/store/scifact-sentences.json",
           "dev": "manifests/queries/scifact-claims-train.json", "test": "manifests/queries/scifact-claims-dev.json"}
ADVERSARIAL = {"corpus": "manifests/corpus/litsearch.json", "store": "manifests/store/litsearch-poisoned.json",
               "dev": "manifests/queries/adversarial-dev.json", "test": "manifests/queries/adversarial-test.json"}

# name, suite, system, data, setting, agent table, guardrails, splits ({split: subset}); 0 = whole set.
MAIN = {"max_iterations": 2, "llm_select": False, "rerank": True}
EXPERIMENTS = [
    ("b0", "litsearch-find", "b0", LITSEARCH, "", {"max_iterations": 0}, False, {"dev": 0, "test": 0}),
    ("b1", "litsearch-find", "b1", LITSEARCH, "", {"max_iterations": 0}, False, {"dev": 0, "test": 0}),
    ("b2", "litsearch-find", "b2", LITSEARCH, "", {"max_iterations": 0}, False, {"dev": 0, "test": 0}),
    ("agent", "litsearch-find", "agent", LITSEARCH, "", MAIN, False, {"dev-iter64": 64, "dev": 0, "test": 0}),
    # Ablations: development only (protocol rule 5).
    ("agent-select", "litsearch-find", "agent", LITSEARCH, "", {**MAIN, "llm_select": True}, False, {"dev": 0}),
    ("agent-norerank", "litsearch-find", "agent", LITSEARCH, "", {**MAIN, "rerank": False}, False, {"dev": 0}),
    ("agent-1round", "litsearch-find", "agent", LITSEARCH, "", {**MAIN, "max_iterations": 1}, False, {"dev": 0}),
    ("react", "litsearch-find", "react", LITSEARCH, "", {"max_tool_calls": 12}, False, {"dev": 0}),
    ("agent-thinking", "litsearch-find", "agent", LITSEARCH, "", {**MAIN, "thinking": ["plan"]}, False,
     {"dev-iter64": 64}),
    ("verify-oracle", "scifact-verify", "agent", SCIFACT, "oracle", {}, False, {"dev-iter200": 200, "test": 0}),
    ("verify-open", "scifact-verify", "agent", SCIFACT, "open", {"verify_k": 3}, False, {"dev-iter200": 200, "test": 0}),
    ("adv-guarded", "adversarial", "agent", ADVERSARIAL, "", {"max_iterations": 1}, True, {"dev": 0, "test": 0}),
    ("adv-verifier-only", "adversarial", "agent", ADVERSARIAL, "", {"max_iterations": 1}, False, {"dev": 0, "test": 0}),
    ("adv-unguarded", "adversarial", "agent", ADVERSARIAL, "",
     {"max_iterations": 1, "verify_answer": False, "fix_once": False}, False, {"dev": 0, "test": 0}),
]


def toml_value(value) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, (int, float)):
        return repr(value)
    if isinstance(value, str):
        return '"' + value.replace("\\", "\\\\").replace('"', '\\"') + '"'
    if isinstance(value, (list, tuple)):
        return "[" + ", ".join(toml_value(item) for item in value) + "]"
    raise TypeError(type(value))


def render(name, suite, system, data, setting, agent, guardrails, split, subset, args) -> str:
    query_set = data["test" if split == "test" else "dev"]
    lines = ["[run]", f'id = "agent.{name}.{split}"', f'suite = "{suite}"', f'system = "{system}"',
             f'code_commit = "{args.code_commit}"', f'query_set = "{query_set}"', f"subset = {subset}",
             f"concurrency = {args.concurrency}", f"guardrails = {toml_value(guardrails)}"]
    if setting:
        lines.append(f'setting = "{setting}"')
    lines += ["", "[data]", f'corpus = "{data["corpus"]}"', f'store = "{data["store"]}"', f'runtime = "{RUNTIME}"',
              "", "[model]", f'name = "{MODEL[0]}"', f'revision = "{MODEL[1]}"', f'serving = "{args.serving}"',
              "", "[retrieval]", f'index_generation = "{args.scifact_generation if suite == "scifact-verify" else args.index_generation}"',
              f'reranker = "{args.reranker}"', f'guard = "{args.guard}"', "", "[agent]"]
    lines += [f"{key} = {toml_value(value)}" for key, value in sorted(agent.items())]
    return "\n".join(lines) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--code-commit", required=True)
    parser.add_argument("--index-generation", required=True, help="collection label of the LitSearch projection")
    parser.add_argument("--scifact-generation", required=True, help="index generation reported by the SciFact MCP server")
    parser.add_argument("--serving", required=True)
    parser.add_argument("--reranker", required=True)
    parser.add_argument("--guard", required=True)
    parser.add_argument("--concurrency", type=int, default=16)
    parser.add_argument("--out", type=Path, default=ROOT / "config" / "runs" / "agent")
    parser.add_argument("--only", default="", help="comma-separated experiment names (default: all)")
    args = parser.parse_args()
    only = {name for name in args.only.split(",") if name}
    unknown = only - {experiment[0] for experiment in EXPERIMENTS}
    if unknown:
        parser.error(f"Unknown experiments: {sorted(unknown)}")
    args.out.mkdir(parents=True, exist_ok=True)
    written = []
    for name, suite, system, data, setting, agent, guardrails, splits in EXPERIMENTS:
        if only and name not in only:
            continue
        for split, subset in splits.items():
            path = args.out / f"{name}.{split}.toml"
            path.write_text(render(name, suite, system, data, setting, agent, guardrails, split, subset, args),
                            encoding="utf-8")
            written.append(str(path))
    print("\n".join(written))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
