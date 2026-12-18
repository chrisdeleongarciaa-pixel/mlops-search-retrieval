"""Agent bench: scoring on calculated examples and record → replay byte identity (requirement AB-01..AB-04).

AB-01 find scoring: ir_measures and the LitSearch paper measure per question.
AB-02 a recorded run replays offline into byte-identical run.trec and per-query.jsonl.
AB-03 a failed run is scored as an empty answer, never dropped from the denominator.
AB-04 configuration identity: labels do not change the RunKey; dev and test twins share the frozen digest.
"""

import asyncio
from hashlib import sha256
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "agent"))

from search_retrieval.agent.cassette import Cassette  # noqa: E402
from search_retrieval.agent.graph import AgentConfig, AgentResult  # noqa: E402
from search_retrieval.agent.guardrails import GuardPolicy  # noqa: E402
from search_retrieval.agent.llm import RecordingChat  # noqa: E402
from search_retrieval.agent.tools import McpTools, RecordingTools  # noqa: E402
from search_retrieval.experiment.agent_run import AgentRun, load  # noqa: E402
from search_retrieval.experiment.manifests import seal  # noqa: E402

from agent_fixtures import ScriptedChat, make_store, server  # noqa: E402
import agent_bench  # noqa: E402


ROWS = [{"id": "q1", "query": "dense passage retrieval embeddings", "corpusids": ["p1"], "specificity": 1},
        {"id": "q2", "query": "reranking with cross-encoders", "corpusids": ["p3", "p2"], "specificity": 0}]


def fake_run(system="agent", suite="litsearch-find", **agent) -> AgentRun:
    config = {"run": {"id": f"fixture.{system}", "suite": suite, "system": system, "code_commit": "0" * 40,
                      "query_set": "q.json", "concurrency": 2},
              "retrieval": {"index_generation": "fixture-collection"}, "model": {"name": "scripted"}}
    return AgentRun("fixture.toml", config, AgentConfig(**agent), {"split": "dev"}, "q", {}, {}, {}, {}, {}, "k", "f")


def result(ranking, terminal="ok") -> AgentResult:
    return AgentResult("q", "find", terminal, ranking, [], [], [], [], 0, [], 0, 0, 0, 0, 0, 0, 1.0, [])


class Scoring(unittest.TestCase):
    def test_ab01_calculated_find_measures(self):
        results = {"q1": result(["p2", "p1"] + [f"x{i}" for i in range(20)]),
                   "q2": result([f"x{i}" for i in range(19)] + ["p3"])}
        _, metrics, aggregate = agent_bench.score_find(ROWS, results)
        self.assertEqual(metrics["q1"]["RR@10"], 0.5)
        self.assertEqual(metrics["q1"]["paper_measure"], 1.0)      # specific: p1 within the top 5
        self.assertEqual(metrics["q2"]["paper_measure"], 0.5)      # broad: one of two positives within 20
        self.assertEqual(metrics["q2"]["R@10"], 0.0)
        self.assertEqual(aggregate["specific_R@5"], {"mean": 100.0, "questions": 1})
        self.assertEqual(aggregate["broad_R@20"], {"mean": 50.0, "questions": 1})

    def test_ab03_failed_runs_score_zero_and_stay_counted(self):
        results = {"q1": result([], "failed:ToolFailed"), "q2": result(["p3", "p2"])}
        _, metrics, aggregate = agent_bench.score_find(ROWS, results)
        self.assertEqual(metrics["q1"]["nDCG@10"], 0.0)
        self.assertAlmostEqual(aggregate["nDCG@10"], (0.0 + 1.0) / 2)


class RecordReplay(unittest.TestCase):
    def test_ab02_replay_is_byte_identical(self):
        with TemporaryDirectory() as temp:
            temp = Path(temp)
            store = make_store(temp)
            run = fake_run(max_iterations=1)
            plans = [{"done": False, "missing_facets": [], "queries": ["BERT cross-encoder"]}] * 2

            async def live():
                cassette = Cassette(temp / "live" / agent_bench.CASSETTE, "record")
                async with McpTools(server(store)) as session:
                    results = await agent_bench.execute(
                        run, ROWS, RecordingChat(ScriptedChat(plans=list(plans)), cassette),
                        RecordingTools(session, cassette), GuardPolicy(), concurrency=2, store=store)
                return agent_bench.write_outputs(temp / "live", run, ROWS, results, cassette_sha=cassette.save(),
                                                 wall_s=1.0, price_per_hour=0.84, observed={})

            recorded = asyncio.run(live())
            replayed_results = asyncio.run(agent_bench.replay_results(run, ROWS, temp / "live", store))
            replayed = agent_bench.write_outputs(temp / "replay", run, ROWS, replayed_results, cassette_sha=None,
                                                 wall_s=None, price_per_hour=None, observed={})
            for name in ("run.trec", "per-query.jsonl"):
                self.assertEqual(recorded["files"][name], replayed["files"][name])
                self.assertEqual((temp / "live" / name).read_bytes(), (temp / "replay" / name).read_bytes())
            timings = json.loads((temp / "live" / "timings.json").read_text())
            self.assertAlmostEqual(timings["usd_per_run"], 0.84 / 3600 / 2)


CONFIG = """
[run]
id = "{id}"
suite = "litsearch-find"
system = "agent"
code_commit = "{commit}"
query_set = "{query_set}"
concurrency = {concurrency}

[data]
corpus = "m/corpus.json"
store = "m/store.json"
runtime = "m/runtime.json"

[model]
name = "Qwen/Qwen3.6-35B-A3B-FP8"
revision = "{revision}"
serving = "m/serving.json"

[retrieval]
index_generation = "collection-1"
reranker = "BAAI/bge-reranker-v2-m3"

[agent]
max_iterations = 2
thinking = ["synthesize"]
"""


class Identity(unittest.TestCase):
    def test_ab04_labels_and_query_sets(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            (root / "m").mkdir()
            for name, kind, body in (("corpus", "corpus", {"name": "c"}), ("store", "store", {"file": "s"}),
                                     ("runtime", "runtime", {"python": "3.12"}), ("serving", "serving", {"gpu": "A100"}),
                                     ("dev", "query-set", {"split": "dev"}), ("test", "query-set", {"split": "test"})):
                (root / "m" / f"{name}.json").write_text(json.dumps(seal(kind, body)))

            def write(name, **values):
                text = CONFIG.format(**{"id": name, "commit": "a" * 40, "query_set": "m/dev.json", "concurrency": 4,
                                        "revision": "b" * 40, **values})
                (root / f"{name}.toml").write_text(text)
                return load(root, f"{name}.toml")

            base = write("dev")
            relabelled = write("dev2", concurrency=16)
            test = write("test", query_set="m/test.json")
            other = write("other", revision="c" * 40)
            self.assertEqual(base.run_key, relabelled.run_key)
            self.assertNotEqual(base.run_key, test.run_key)
            self.assertEqual(base.frozen_digest, test.frozen_digest)
            self.assertNotEqual(base.frozen_digest, other.frozen_digest)
            self.assertEqual(base.agent.thinking, ("synthesize",))
            self.assertEqual(test.split, "test")
            with self.assertRaises(ValueError):
                write("bad", revision="<model revision>")


if __name__ == "__main__":
    unittest.main()
