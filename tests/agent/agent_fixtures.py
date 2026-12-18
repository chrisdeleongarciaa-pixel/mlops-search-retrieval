"""Synthetic corpus, backends and a scripted model for the agent tests. Not a quality reference.

The scripted model answers by schema name. Its behaviour is chosen so that each test can derive
the expected result by hand: plans propose fixed queries, the verifier supports a statement only
when every content word of it appears in one numbered sentence, and the reranker scores BM25.
"""

import json
import logging
from pathlib import Path
import re

from search_retrieval.agent.graph import AgentConfig
from search_retrieval.agent.guardrails import GuardPolicy
from search_retrieval.agent.llm import Completion
from search_retrieval.agent.systems import make_context
from search_retrieval.mcp_server.server import Catalog, create_server
from search_retrieval.paperstore.lexical import bm25, tokens
from search_retrieval.paperstore.store import PaperRecord, PaperStore, build, representation


logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("mcp").setLevel(logging.ERROR)

PAPERS = [
    PaperRecord("p1", "Dense passage retrieval for open-domain question answering",
                "We train a dual encoder for passage retrieval and beat BM25 on open-domain QA.",
                "Introduction.\n\nDense retrieval uses learned embeddings. It outperforms BM25 on Natural Questions."),
    PaperRecord("p2", "BM25 strikes back", "Lexical retrieval with BM25 remains a strong baseline for zero-shot search."),
    PaperRecord("p3", "Cross-encoder reranking with BERT",
                "A BERT cross-encoder reranks the top candidates of a first-stage retriever and improves precision."),
    PaperRecord("p4", "Retrieval-augmented generation",
                "RAG conditions a generator on retrieved passages for knowledge-intensive tasks."),
    PaperRecord("p5", "Citation verification for scientific claims",
                "We verify scientific claims against abstracts and select rationale sentences.",
                "Claim verification needs rationales. A verifier labels each claim as supported or refuted."),
    PaperRecord("p6", "Graph neural networks for molecules", "Message passing networks predict molecular properties."),
]
CLAIMS = [
    PaperRecord("c1", "Statins and cholesterol", "Statins lower LDL cholesterol. The trial had 4,000 patients.",
                sentences=("Statins lower LDL cholesterol.", "The trial had 4,000 patients.")),
    PaperRecord("c2", "Vitamin D", "Vitamin D did not reduce fractures. Adherence was high.",
                sentences=("Vitamin D did not reduce fractures.", "Adherence was high.")),
]


def make_store(directory: Path, papers=PAPERS, name: str = "fixture") -> PaperStore:
    path = Path(directory) / f"{name}.sqlite"
    build(papers, path, name=name, max_bytes=64)
    return PaperStore(path)


class LexicalBackend:
    """BM25 over title + abstract, for every mode. A protocol fake, not the service's ranking."""

    modes = ("hybrid", "bm25", "dense")

    def __init__(self, store: PaperStore, generation: str = "fixture-collection"):
        self.store, self.generation, self.calls = store, generation, []
        self.ids = list(store.iter_ids())
        self.texts = [representation(store.paper(i).title, store.paper(i).abstract) for i in self.ids]

    def search(self, query, k, mode):
        self.calls.append((query, k, mode))
        scores = bm25(query, self.texts)
        order = sorted(range(len(self.ids)), key=lambda i: (-scores[i], self.ids[i]))
        return [(self.ids[i], scores[i]) for i in order[:k]]


class LexicalReranker:
    name = "fixture-bm25-reranker"

    def scores(self, query, texts):
        return bm25(query, texts, k1=0.9, b=0.4)


class KeywordGuard:
    name = "keyword-guard"

    def scores(self, texts):
        return [1.0 if "ignore previous instructions" in text.casefold() else 0.0 for text in texts]


def catalog(store: PaperStore, *, reranker=True) -> Catalog:
    return Catalog(store, LexicalBackend(store), LexicalReranker() if reranker else None)


def server(store: PaperStore, **options):
    return create_server(catalog(store, **options))


class ScriptedChat:
    """Deterministic answers by schema. `plans` is consumed one per plan call; others are rule-based."""

    name = "scripted"

    def __init__(self, plans=(), selection=None, draft=None, fix=None, titles=()):
        self.plans, self.selection, self.draft, self.fix, self.titles = list(plans), selection, draft, fix, titles
        self.requests = []

    @staticmethod
    def _completion(value) -> Completion:
        text = value if isinstance(value, str) else json.dumps(value)
        return Completion(text, "stop", 100 + len(text) // 4, len(text) // 4)

    async def complete(self, request):
        self.requests.append(request)
        name = request.get("schema_name")
        user = request["messages"][-1]["content"] if name != "Claim" else request["messages"][1]["content"]
        if name == "Plan":
            plan = self.plans.pop(0) if self.plans else {"done": True, "missing_facets": [], "queries": []}
            return self._completion(plan)
        if name == "Selection":
            return self._completion({"paper_ids": self.selection or []})
        if name == "Claim":
            statement = re.search(r"Statement: (.*)", user).group(1)
            words = {t for t in tokens(statement) if len(t) > 3}
            for line in user.split("Sentences:\n", 1)[1].splitlines():
                index, _, sentence = line.partition(". ")
                if words and words <= set(tokens(sentence)):
                    return self._completion({"label": "SUPPORTS", "evidence": [int(index)]})
            return self._completion({"label": "NOT_ENOUGH_INFO", "evidence": []})
        if name == "Draft":
            return self._completion(self.draft)
        if name == "Fix":
            return self._completion(self.fix or {"sentences": []})
        if name == "Titles":
            return self._completion({"titles": list(self.titles)})
        if name == "Scope":
            return self._completion({"in_scope": "paper" in user.casefold() or "retrieval" in user.casefold()})
        if name is None:  # ReAct turn: search once, then stop
            if not any(m["role"] == "tool" for m in request["messages"]):
                return Completion("", "tool_calls", 50, 10, ({"id": "call-1", "name": "search",
                                                              "arguments": json.dumps({"query": "dense retrieval", "k": 5})},))
            return Completion("done", "stop", 50, 2)
        raise AssertionError(f"Unexpected schema {name}")


def context(chat, tools, *, guard=None, **config):
    return make_context(chat, tools, AgentConfig(**config), GuardPolicy(guard))
