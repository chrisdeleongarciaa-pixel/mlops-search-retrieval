"""agent-api over FastAPI's test client, with the in-memory MCP server and a scripted model (API-01..API-04).

API-01 A run returns its result with run ID, tokens, tool calls and latency; the checkpointed state is readable by run ID.
API-02 The stream emits start, one event per node, then the result.
API-03 The API key is required when configured; the per-key rate limit answers 429.
API-04 Feedback must name an existing answer sentence.
"""

import asyncio
from contextlib import asynccontextmanager
from tempfile import TemporaryDirectory
import json
import unittest

from fastapi.testclient import TestClient
from langgraph.checkpoint.memory import InMemorySaver

from search_retrieval.agent.api import Services, create_app
from search_retrieval.agent.graph import AgentConfig
from search_retrieval.agent.guardrails import GuardPolicy
from search_retrieval.agent.tools import McpTools

from agent_fixtures import ScriptedChat, make_store, server


DRAFT = {"sentences": [{"text": "We train a dual encoder for passage retrieval.", "citations": ["p1:0"]},
                       {"text": "Dense retrieval uses learned embeddings.", "citations": ["p1:2"]}]}


def client(temp, *, key=None, rate=30):
    store = make_store(temp)

    @asynccontextmanager
    async def factory():
        async with McpTools(server(store)) as tools:
            yield Services(ScriptedChat(draft=DRAFT), tools, AgentConfig(max_iterations=0), GuardPolicy(),
                           InMemorySaver(), asyncio.Semaphore(4), key, rate_per_minute=rate, usd_per_mtok=0.5)
    return TestClient(create_app(factory))


class Api(unittest.TestCase):
    def test_api01_run_and_state(self):
        with TemporaryDirectory() as temp, client(temp) as http:
            response = http.post("/v1/runs", json={"mode": "answer", "question": "How do dense retrievers work?"})
            self.assertEqual(response.status_code, 200, response.text)
            run = response.json()
            self.assertEqual(run["terminal"], "ok")
            self.assertEqual(len(run["answer"]), 2)
            self.assertGreater(run["tokens"], 0)
            self.assertAlmostEqual(run["cost_usd_estimate"], run["tokens"] * 0.5 / 1e6)
            state = http.get(f"/v1/runs/{run['run_id']}").json()
            self.assertEqual(state["answer"], run["answer"])
            self.assertEqual(http.get("/v1/runs/unknown").status_code, 404)

    def test_api02_stream(self):
        with TemporaryDirectory() as temp, client(temp) as http:
            with http.stream("POST", "/v1/runs/stream", json={"mode": "find", "question": "dense retrieval"}) as stream:
                events = [line.split(": ", 1)[1] for line in stream.iter_lines() if line.startswith("event: ")]
            self.assertEqual(events[0], "start")
            self.assertEqual(events[-1], "result")
            self.assertGreaterEqual(events.count("node"), 4)  # guard, seed, fuse, plan, finish

    def test_api03_key_and_rate_limit(self):
        with TemporaryDirectory() as temp, client(temp, key="secret", rate=2) as http:
            payload = {"mode": "find", "question": "dense retrieval"}
            self.assertEqual(http.post("/v1/runs", json=payload).status_code, 401)
            headers = {"X-API-Key": "secret"}
            codes = [http.post("/v1/runs", json=payload, headers=headers).status_code for _ in range(3)]
            self.assertEqual(codes, [200, 200, 429])

    def test_api04_feedback(self):
        with TemporaryDirectory() as temp, client(temp) as http:
            run = http.post("/v1/runs", json={"mode": "answer", "question": "dense retrievers?"}).json()
            ok = http.post(f"/v1/runs/{run['run_id']}/feedback", json={"sentence": 1, "rating": -1, "comment": "vague"})
            self.assertEqual(ok.status_code, 201)
            missing = http.post(f"/v1/runs/{run['run_id']}/feedback", json={"sentence": 7, "rating": 1})
            self.assertEqual(missing.status_code, 404)
            self.assertEqual(http.post("/v1/runs", json={"mode": "chat", "question": "x"}).status_code, 422)


if __name__ == "__main__":
    unittest.main()
