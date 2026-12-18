"""The preregistered analysis (docs/contracts/research-agent.md, section "Preregistration").

    python evaluation/agent_compare.py primary --agent RUN_DIR --b1 RUN_DIR [--b0 RUN_DIR] [--b2 RUN_DIR] \
        [--react RUN_DIR] [--out FILE]
    python evaluation/agent_compare.py power --agent DEV_RUN_DIR --b1 DEV_RUN_DIR --test-questions 300

`primary` reads per-query.jsonl files only. The primary endpoint is the paired difference in
nDCG@10, agent − B1, over the 300 LitSearch test questions: 10,000 query resamples, seed
20261108 (the repository's bootstrap). An improvement is claimed only if the 95 % interval
excludes zero. Everything else is secondary and reported with its interval and no claim.

`power` projects, from development runs, the interval half-width and the smallest difference
detectable with 80 % power at the test size: SE_test = SD(paired difference on dev) / √n_test,
MDE = (1.96 + 0.84) × SE_test. It is run before the test report and written to the evidence.
"""

import argparse
import json
from math import sqrt
from pathlib import Path
from statistics import fmean, stdev
import sys

from paired_bootstrap import paired_interval


PRIMARY = "nDCG@10"
SECONDARY_MEASURES = ("R@20", "RR@10")


def per_query(run_dir: Path) -> dict[str, dict]:
    rows = [json.loads(line) for line in (run_dir / "per-query.jsonl").read_text(encoding="utf-8").splitlines()]
    result = {row["qid"]: row["metrics"] for row in rows}
    if len(result) != len(rows):
        raise ValueError(f"Duplicate query IDs in {run_dir}")
    return result


def split_of(run_dir: Path) -> str:
    return json.loads((run_dir / "manifest.json").read_text(encoding="utf-8"))["split"]


def paired(left: dict, right: dict, measure: str, subset=None) -> dict:
    ids = sorted(subset if subset is not None else left)
    return paired_interval({q: left[q][measure] for q in ids}, {q: right[q][measure] for q in ids})


def paper_measure(left: dict, right: dict, name: str) -> dict:
    ids = [q for q in left if left[q]["paper_measure_name"] == name]
    result = paired_interval({q: left[q]["paper_measure"] * 100 for q in ids},
                             {q: right[q]["paper_measure"] * 100 for q in ids})
    return {"questions": len(ids), **result}


def primary(args) -> int:
    agent, b1 = per_query(args.agent), per_query(args.b1)
    if agent.keys() != b1.keys():
        raise ValueError("Agent and B1 answered different questions")
    if {split_of(args.agent), split_of(args.b1)} != {"test"} and not args.allow_dev:
        raise ValueError("The primary endpoint is computed on test runs (use --allow-dev to rehearse on dev)")
    result = paired(agent, b1, PRIMARY)
    report = {"endpoint": f"paired {PRIMARY}, agent − B1", "questions": len(agent),
              "primary": result, "claim": result["left_minus_right"]["ci95"][0] > 0,
              "secondary": {}}
    others = {"b0": args.b0, "b2": args.b2, "react": args.react}
    report["secondary"]["agent_minus_b1"] = {m: paired(agent, b1, m) for m in SECONDARY_MEASURES}
    report["secondary"]["agent_minus_b1_paper"] = {name: paper_measure(agent, b1, name)
                                                   for name in ("specific_R@5", "broad_R@20")}
    for name, directory in others.items():
        if directory:
            other = per_query(directory)
            report["secondary"][f"agent_minus_{name}"] = paired(agent, other, PRIMARY)
            report["secondary"][f"agent_minus_{name}_paper"] = {
                label: paper_measure(agent, other, label) for label in ("specific_R@5", "broad_R@20")}
    if args.b2 and args.b0:
        b2, b0 = per_query(args.b2), per_query(args.b0)
        report["secondary"]["closed_book"] = {
            "b2_mean_nDCG@10": fmean(r[PRIMARY] for r in b2.values()),
            "b2_found_any_positive": sum(r["R@50"] > 0 for r in b2.values()),
            "note": "Recall from memory alone. A high value means part of any gain may be memorization."}
    text = json.dumps(report, indent=2)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0


def power(args) -> int:
    agent, b1 = per_query(args.agent), per_query(args.b1)
    differences = [agent[q][PRIMARY] - b1[q][PRIMARY] for q in sorted(agent)]
    sd = stdev(differences)
    se = sd / sqrt(args.test_questions)
    report = {"dev_questions": len(differences), "dev_mean_difference": fmean(differences), "sd_difference": sd,
              "projected_test_ci95_halfwidth": 1.96 * se, "mde_80pct_power": 2.8 * se,
              "discordant_fraction": sum(d != 0 for d in differences) / len(differences)}
    print(json.dumps(report, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    p = commands.add_parser("primary")
    for name in ("agent", "b1"):
        p.add_argument(f"--{name}", type=Path, required=True)
    for name in ("b0", "b2", "react"):
        p.add_argument(f"--{name}", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--allow-dev", action="store_true")
    w = commands.add_parser("power")
    w.add_argument("--agent", type=Path, required=True)
    w.add_argument("--b1", type=Path, required=True)
    w.add_argument("--test-questions", type=int, default=300)
    args = parser.parse_args()
    return primary(args) if args.command == "primary" else power(args)


if __name__ == "__main__":
    sys.exit(main())
