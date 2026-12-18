"""scisearch-mcp tool contract, exercised through the MCP SDK client against the server in memory.

Requirements traced: MCP-01 schemas are declared and enforced; MCP-02 every hit exists in the store
and carries both generations; MCP-03 passages are byte ranges whose digest matches; MCP-04
reranking is the server's, and refused without a reranker; MCP-05 an index/store mismatch fails
the call instead of returning partial results.
"""

import asyncio
from tempfile import TemporaryDirectory
import unittest

from search_retrieval.agent.schemas import SearchResult
from search_retrieval.agent.tools import McpTools, ToolFailed
from search_retrieval.mcp_server.server import Catalog, create_server
from search_retrieval.paperstore.chunking import digest

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "unit"))
from agent_fixtures import PAPERS, LexicalBackend, make_store, server  # noqa: E402


def run(coroutine):
    return asyncio.run(coroutine)


class McpContract(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.store = make_store(self.temp.name)

    def tearDown(self):
        self.temp.cleanup()

    async def _with(self, body, **options):
        async with McpTools(server(self.store, **options)) as tools:
            return await body(tools)

    def test_mcp01_tools_and_schemas(self):
        async def body(tools):
            return {t["name"]: t["parameters"] for t in await tools.schemas()}
        schemas = run(self._with(body))
        self.assertEqual(set(schemas), {"search", "get_paper", "read_chunks", "rerank"})
        self.assertEqual(schemas["search"]["properties"]["k"]["maximum"], 50)
        self.assertEqual(schemas["read_chunks"]["properties"]["k"]["maximum"], 5)

        async def too_many(tools):
            return await tools.call("search", {"query": "retrieval", "k": 51})
        with self.assertRaises(ToolFailed):
            run(self._with(too_many))

    def test_mcp02_hits_exist_and_carry_generations(self):
        async def body(tools):
            return await tools.call("search", {"query": "dense passage retrieval", "k": 3})
        result = run(self._with(body))
        self.assertIsInstance(result, SearchResult)
        self.assertEqual(result.hits[0].paper_id, "p1")
        self.assertEqual(result.index_generation, "fixture-collection")
        self.assertEqual(result.store_generation, self.store.generation)
        self.assertTrue(all(hit.paper_id in self.store for hit in result.hits))
        self.assertLessEqual(max(len(hit.snippet) for hit in result.hits), 600)

    def test_mcp03_passages_are_verifiable_byte_ranges(self):
        async def body(tools):
            return await tools.call("read_chunks", {"paper_id": "p1", "query": "BM25 Natural Questions", "k": 2})
        passages = run(self._with(body)).passages
        self.assertEqual(len(passages), 2)
        self.assertIn("Natural Questions", passages[0].text)
        full = self.store.passages("p1")
        source = PAPERS[0].full_text.encode("utf-8")
        for passage in passages:
            if passage.source == "full_paper":
                self.assertEqual(source[passage.byte_start:passage.byte_end].decode(), passage.text)
            self.assertEqual(digest(passage.text.encode()), passage.sha256)
            self.assertIn(passage.chunk_id, {p.chunk_id for p in full})

    def test_mcp04_rerank_is_served_and_refused_without_a_reranker(self):
        async def body(tools):
            return await tools.call("rerank", {"query": "cross-encoder reranking", "paper_ids": ["p2", "p3", "p6"]})
        ranked = run(self._with(body)).ranked
        self.assertEqual(ranked[0].paper_id, "p3")
        with self.assertRaises(ToolFailed):
            run(self._with(body, reranker=False))

        async def duplicate(tools):
            return await tools.call("rerank", {"query": "x", "paper_ids": ["p2", "p2"]})
        with self.assertRaises(ToolFailed):
            run(self._with(duplicate))

    def test_mcp05_index_and_store_mismatch_fails_the_call(self):
        class Stale(LexicalBackend):
            def search(self, query, k, mode):
                return [("p1", 2.0), ("ghost", 1.0)]

        async def body(tools):
            return await tools.call("search", {"query": "anything", "k": 2})

        async def go():
            async with McpTools(create_server(Catalog(self.store, Stale(self.store)))) as tools:
                return await body(tools)
        with self.assertRaises(ToolFailed):
            run(go())

    def test_unknown_paper_is_an_error_not_an_empty_answer(self):
        async def body(tools):
            return await tools.call("get_paper", {"paper_id": "p404"})
        with self.assertRaises(ToolFailed):
            run(self._with(body))


if __name__ == "__main__":
    unittest.main()
