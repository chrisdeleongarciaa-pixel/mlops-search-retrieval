"""scisearch-mcp over real Streamable HTTP, in front of an HTTP fake of the retrieval service (MCP-06).

The server runs under uvicorn in a thread; the agent connects by URL as it does on the GPU host,
so this exercises the transport, the SDK's session handling under concurrent calls, and
`HttpRetrieval` against the `POST /search` / `GET /health` contract of the retrieval service.
"""

import asyncio
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import logging
from pathlib import Path
import socket
import sys
from tempfile import TemporaryDirectory
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests" / "agent"))

from search_retrieval.agent.graph import run_agent  # noqa: E402
from search_retrieval.agent.tools import McpTools  # noqa: E402
from search_retrieval.mcp_server.backends import HttpRetrieval  # noqa: E402
from search_retrieval.mcp_server.server import Catalog, create_server  # noqa: E402

from agent_fixtures import LexicalBackend, LexicalReranker, ScriptedChat, context, make_store  # noqa: E402


logging.getLogger("httpx").setLevel(logging.WARNING)


def free_port() -> int:
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]


class RetrievalFake:
    """The retrieval service's HTTP contract over BM25; one /search call per request is counted."""

    def __init__(self, backend: LexicalBackend):
        fake = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *_):
                pass

            def _reply(self, body):
                data = json.dumps(body).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._reply({"collection": "fixture-collection"})

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                fake.requests.append(request)
                self._reply({"hits": backend.search(request["query"], request["k"], request["route"]),
                             "stages_ms": {}, "removed_by_authority": 0})

        self.requests = []
        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"


class StreamableHttp(unittest.TestCase):
    def test_mcp06_agent_over_http(self):
        import uvicorn

        with TemporaryDirectory() as temp:
            store = make_store(temp)
            retrieval = RetrievalFake(LexicalBackend(store))
            app = create_server(Catalog(store, HttpRetrieval(retrieval.url), LexicalReranker())).streamable_http_app()
            port = free_port()
            server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
            thread = threading.Thread(target=server.run, daemon=True)
            thread.start()
            for _ in range(100):
                if server.started:
                    break
                time.sleep(0.05)

            async def go():
                async with McpTools(f"http://127.0.0.1:{port}/mcp") as tools:
                    plans = [{"done": False, "missing_facets": [], "queries": ["BERT reranking", "RAG generator"]}]
                    ctxs = [context(ScriptedChat(plans=list(plans)), tools, max_iterations=1) for _ in range(4)]
                    return await asyncio.gather(*[run_agent(ctx, "dense retrieval over BM25", "find") for ctx in ctxs])

            try:
                results = asyncio.run(go())
            finally:
                server.should_exit = True
                thread.join(timeout=10)
                retrieval.httpd.shutdown()
            self.assertTrue(all(r.terminal == "ok" for r in results))
            self.assertEqual(len({tuple(r.ranking) for r in results}), 1)
            self.assertEqual(results[0].index_generations, ["fixture-collection"])
            self.assertEqual(len(retrieval.requests), 4 * 3)  # seed + two planned searches, four concurrent runs


if __name__ == "__main__":
    unittest.main()
