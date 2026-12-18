"""The agent: a LangGraph state machine that owns control flow; the model only fills validated JSON.

    guard ─► seed ─► fuse ─► plan ─┬─► search_one (one per new query, in parallel) ─► fuse ─► plan …
                                    └─► finish ─┬─ find:   [select] ─► END
                                                └─ answer: read ─► synthesize ─► verify ─► END
    guard ─► claims (verify mode: one verifier call per abstract, in parallel) ─► END

Two loops, both bounded: `plan` may send new searches for at most `max_iterations` rounds, and a
sentence that fails verification is rewritten once and checked again before it is dropped. The
original question is always the first search, so planning can only add candidates to the list
the single-search baseline ranks; the reranker orders the pooled candidates against the original
question. With `max_iterations = 0` and no selection, `find` returns exactly the B1 baseline.
"""

import asyncio
from dataclasses import asdict, dataclass, field
import json
import operator
import re
from time import monotonic, perf_counter_ns
from typing import Annotated, Any, TypedDict

from search_retrieval.agent.guardrails import GuardPolicy, Refused, check_question, fence
from search_retrieval.agent.llm import OutputRejected, StructuredCaller, Usage
from search_retrieval.agent.prompts import prompt
from search_retrieval.agent.schemas import Claim, Draft, Fix, Plan, Scope, Selection
from search_retrieval.agent.telemetry import AGENT_NAME, event, span
from search_retrieval.agent.tools import ToolFailed, Tools
from search_retrieval.paperstore.lexical import tokens

try:
    from langgraph.types import Send
except ImportError:  # pragma: no cover - the agent lock installs LangGraph
    Send = None


RRF_K = 60
SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(\[])")


class BudgetExhausted(RuntimeError):
    """A limit of the run was reached; the run ends with what it has."""


@dataclass(frozen=True)
class AgentConfig:
    search_mode: str = "hybrid"
    search_depth: int = 50
    pool_depth: int = 50
    output_depth: int = 50
    rerank: bool = True
    max_iterations: int = 2
    max_queries_per_round: int = 3
    plan_view: int = 15
    llm_select: bool = False
    select_depth: int = 30
    read_papers: int = 5
    chunks_per_paper: int = 2
    verify_answer: bool = True
    fix_once: bool = True
    min_verified: int = 2
    verify_k: int = 3
    verify_search_mode: str = "dense"
    thinking: tuple[str, ...] = ()
    max_tool_calls: int = 16
    max_tokens: int = 80_000
    deadline_s: float = 90.0
    guard_input: bool = True
    guard_content: bool = True
    scope_check: bool = False
    guard_threshold: float = 0.5
    max_output_tokens: dict = field(default_factory=lambda: {
        "plan": 512, "select": 512, "claim": 256, "synthesize": 1536, "fix": 512, "scope": 32,
        "closed_book": 1024})

    def __post_init__(self):
        if not 1 <= self.search_depth <= 50 or not 1 <= self.pool_depth <= 100 or self.output_depth < 20:
            raise ValueError("Depths outside the tool limits, or an output too short for R@20")
        if self.max_iterations < 0 or self.max_tool_calls < 1 or self.deadline_s <= 0:
            raise ValueError("Limits must be positive")

    def body(self) -> dict:
        value = asdict(self)
        value["thinking"] = sorted(self.thinking)
        return value


@dataclass
class RunContext:
    """Per-run services and accounting. Nodes read it through LangGraph's runtime context."""

    llm: StructuredCaller
    tools: Tools
    config: AgentConfig
    guard: GuardPolicy
    usage: Usage
    started: float = field(default_factory=monotonic)
    tool_calls: int = 0
    flagged: dict = field(default_factory=dict)

    def check(self) -> None:
        if self.usage.tokens >= self.config.max_tokens:
            raise BudgetExhausted("token budget")
        if monotonic() - self.started >= self.config.deadline_s:
            raise BudgetExhausted("deadline")

    async def tool(self, name: str, arguments: dict):
        self.check()
        if self.tool_calls >= self.config.max_tool_calls:
            raise BudgetExhausted("tool-call budget")
        self.tool_calls += 1
        with span(f"execute_tool {name}", {"gen_ai.operation.name": "execute_tool", "gen_ai.tool.name": name,
                                            "gen_ai.agent.name": AGENT_NAME}):
            return await self.tools.call(name, arguments)

    async def model(self, node: str, schema, messages: list[dict]):
        return await self.llm(node, schema, messages, max_tokens=self.config.max_output_tokens[node],
                              thinking=node in self.config.thinking)

    def is_flagged(self, key: str, text: str) -> bool:
        if not (self.guard.check_content and self.config.guard_content):
            return False
        if key not in self.flagged:
            self.flagged[key] = self.guard.flagged([text])[0]
            if self.flagged[key]:
                event("guardrail.content_withheld", {"guardrail.item": key})
        return self.flagged[key]


def _merge(left: dict | None, right: dict | None) -> dict:
    return {**(right or {}), **(left or {})}  # the first value seen for a key wins


class State(TypedDict, total=False):
    question: str
    mode: str
    oracle_ids: list[str]
    runs: Annotated[list[dict], operator.add]
    queries: Annotated[list[str], operator.add]
    seen: Annotated[dict, _merge]
    ranking: list[str]
    round: int
    stop: bool
    missing: list[str]
    evidence: list[dict]
    answer: list[dict]
    dropped: int
    claims: Annotated[list[dict], operator.add]
    events: Annotated[list[dict], operator.add]
    terminal: str


def _normal(query: str) -> str:
    return " ".join(tokens(query))


def _ev(kind: str, **detail) -> dict:
    event(f"agent.{kind}", {key: str(value) for key, value in detail.items()})
    return {"kind": kind, **detail}


# ----------------------------------------------------------------------------- retrieval loop

async def guard(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    policy = GuardPolicy(ctx.guard.classifier, ctx.config.guard_threshold,
                         ctx.guard.check_input and ctx.config.guard_input, ctx.guard.check_content)
    try:
        check_question(state["question"], policy)
        if ctx.config.scope_check:
            scope = await ctx.model("scope", Scope, [{"role": "system", "content": prompt("scope")},
                                                     {"role": "user", "content": state["question"]}])
            if not scope.in_scope:
                raise Refused("out of scope")
    except Refused as refusal:
        return {"terminal": "refused", "events": [_ev("refused", reason=refusal.reason)]}
    return {"terminal": "running"}


async def _search(ctx: RunContext, query: str, round_: int, index: int) -> dict:
    result = await ctx.tool("search", {"query": query, "k": ctx.config.search_depth,
                                       "mode": ctx.config.search_mode, "rerank": False})
    return {"run": {"query": query, "round": round_, "index": index, "ids": [h.paper_id for h in result.hits],
                    "index_generation": result.index_generation},
            "seen": {h.paper_id: {"title": h.title, "snippet": h.snippet} for h in result.hits}}


async def seed(state: State, runtime) -> dict:
    found = await _search(runtime.context, state["question"], 0, 0)
    return {"runs": [found["run"]], "queries": [state["question"]], "seen": found["seen"], "round": 0}


async def search_one(task: dict, runtime) -> dict:
    try:
        found = await _search(runtime.context, task["query"], task["round"], task["index"])
    except (BudgetExhausted, ToolFailed) as error:
        return {"events": [_ev("search_skipped", query=task["query"], reason=str(error))]}
    return {"runs": [found["run"]], "seen": found["seen"]}


def rrf(runs: list[dict]) -> list[str]:
    scores: dict[str, float] = {}
    for run in sorted(runs, key=lambda r: (r["round"], r["index"])):
        for rank, paper_id in enumerate(run["ids"], 1):
            scores[paper_id] = scores.get(paper_id, 0.0) + 1.0 / (RRF_K + rank)
    return sorted(scores, key=lambda paper_id: (-scores[paper_id], paper_id))


async def fuse(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    fused = rrf(state["runs"])
    events = []
    if ctx.config.rerank and fused:
        try:
            head = await ctx.tool("rerank", {"query": state["question"], "paper_ids": fused[:ctx.config.pool_depth]})
            fused = [row.paper_id for row in head.ranked] + fused[ctx.config.pool_depth:]
        except (BudgetExhausted, ToolFailed) as error:
            events.append(_ev("rerank_skipped", reason=str(error)))
    return {"ranking": fused[:ctx.config.output_depth], "events": events}


def _results_view(state: State, ctx: RunContext, depth: int) -> str:
    lines = []
    for rank, paper_id in enumerate(state["ranking"][:depth], 1):
        item = state["seen"].get(paper_id, {"title": "", "snippet": ""})
        snippet = item["snippet"]
        if ctx.is_flagged(f"snippet:{paper_id}", snippet):
            snippet = "[snippet withheld: flagged by the injection classifier]"
        lines.append(f"{rank}. [{paper_id}] {snippet[:400]}")
    return "\n".join(lines) or "(no results)"


async def plan(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    round_ = state.get("round", 0)
    if round_ >= ctx.config.max_iterations:
        return {"stop": True}
    run_so_far = "\n".join(f"{i}. {q}" for i, q in enumerate(state["queries"], 1))
    user = (f"Research question: {state['question']}\n\nSearches already run:\n{run_so_far}\n\n"
            f"Current top results:\n{_results_view(state, ctx, ctx.config.plan_view)}")
    try:
        decision = await ctx.model("plan", Plan, [{"role": "system", "content": prompt("plan")},
                                                  {"role": "user", "content": user}])
    except (BudgetExhausted, OutputRejected) as error:
        return {"stop": True, "events": [_ev("plan_stopped", reason=str(error))]}
    known = {_normal(q) for q in state["queries"]}
    fresh = []
    for query in decision.queries:
        key = _normal(query)
        if key and key not in known:
            known.add(key)
            fresh.append(query)
    fresh = fresh[:ctx.config.max_queries_per_round]
    if decision.done or not fresh:
        return {"stop": True, "missing": list(decision.missing_facets),
                "events": [_ev("plan_done", done=decision.done, proposed=len(decision.queries))]}
    return {"stop": False, "round": round_ + 1, "queries": fresh, "missing": list(decision.missing_facets)}


def after_plan(state: State):
    if state.get("stop"):
        return "finish"
    done = {run["query"] for run in state["runs"]}
    pending = [query for query in state["queries"] if query not in done]
    return [Send("search_one", {"query": query, "round": state["round"], "index": index})
            for index, query in enumerate(pending, 1)] or "finish"


def after_guard(state: State) -> str:
    if state.get("terminal") == "refused":
        return "end"
    return "claims" if state["mode"] == "verify" else "seed"


def after_finish(state: State) -> str:
    return "read" if state["mode"] == "answer" else "end"


async def finish(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    if state["mode"] != "find" or not ctx.config.llm_select:
        return {}
    shown = state["ranking"][:ctx.config.select_depth]
    lines = [f"[{paper_id}] {state['seen'].get(paper_id, {}).get('snippet', '')[:400]}" for paper_id in shown
             if not ctx.is_flagged(f"snippet:{paper_id}", state["seen"].get(paper_id, {}).get("snippet", ""))]
    try:
        choice = await ctx.model("select", Selection, [
            {"role": "system", "content": prompt("select")},
            {"role": "user", "content": f"Research question: {state['question']}\n\nCandidates:\n" + "\n".join(lines)}])
    except (BudgetExhausted, OutputRejected) as error:
        return {"events": [_ev("select_skipped", reason=str(error))]}
    allowed, chosen = set(shown), []
    for paper_id in choice.paper_ids:
        if paper_id in allowed and paper_id not in chosen:
            chosen.append(paper_id)
    ignored = len(choice.paper_ids) - len(chosen)
    ranking = chosen + [paper_id for paper_id in state["ranking"] if paper_id not in set(chosen)]
    return {"ranking": ranking, "events": [_ev("selected", chosen=len(chosen), ignored=ignored)]}


# ----------------------------------------------------------------------------- answer: read, write, verify

def split_sentences(texts: list[str]) -> tuple[list[str], list[tuple[int, int]]]:
    """Sentences of the passages, in order, and the (passage, sentence) each one comes from."""
    sentences, owners = [], []
    for passage_index, text in enumerate(texts):
        for sentence_index, sentence in enumerate(s.strip() for s in SENTENCE.split(text.strip()) if s.strip()):
            sentences.append(sentence)
            owners.append((passage_index, sentence_index))
    return sentences, owners


def check_claim(claim: Claim, sentences: int) -> None:
    """Postcondition of the verifier: indices in range and unique; a label agrees with its evidence."""
    if len(set(claim.evidence)) != len(claim.evidence) or any(not 0 <= i < sentences for i in claim.evidence):
        raise ValueError("Evidence indices out of range or repeated")
    if (claim.label == "NOT_ENOUGH_INFO") != (not claim.evidence):
        raise ValueError("NOT_ENOUGH_INFO requires no evidence; SUPPORTS and REFUTES require some")


async def judge(ctx: RunContext, statement: str, sentences: list[str]) -> Claim:
    """The verifier, shared by verify mode (SciFact) and the answer's sentence checks."""
    body = "\n".join(f"{index}. {sentence}" for index, sentence in enumerate(sentences))
    messages = [{"role": "system", "content": prompt("claim")},
                {"role": "user", "content": f"Statement: {statement}\n\nSentences:\n{body}"}]
    for attempt in (1, 2):
        claim = await ctx.model("claim", Claim, messages)
        try:
            check_claim(claim, len(sentences))
            return claim
        except ValueError as error:
            ctx.usage.rejected_outputs += 1
            if attempt == 2:
                raise OutputRejected(f"claim: {error}") from error
            ctx.usage.repairs += 1
            messages = messages + [{"role": "assistant", "content": claim.model_dump_json()},
                                   {"role": "user", "content": f"That output was rejected: {error}. Answer again."}]
    raise AssertionError("unreachable")


async def verify_statement(ctx: RunContext, statement: str, texts: list[str]) -> tuple[Claim | None, list]:
    sentences, owners = split_sentences(texts)
    if not sentences:
        return None, []
    claim = await judge(ctx, statement, sentences)
    return claim, [owners[i] for i in claim.evidence]


async def read(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    papers = state["ranking"][:ctx.config.read_papers]
    results = await asyncio.gather(*[ctx.tool("read_chunks", {"paper_id": paper_id, "query": state["question"],
                                                              "k": ctx.config.chunks_per_paper})
                                     for paper_id in papers], return_exceptions=True)
    evidence, events = [], []
    for paper_id, result in zip(papers, results, strict=True):
        if isinstance(result, (BudgetExhausted, ToolFailed)):
            events.append(_ev("read_skipped", paper=paper_id, reason=str(result)))
            continue
        if isinstance(result, BaseException):
            raise result
        for passage in result.passages:
            if ctx.is_flagged(f"passage:{passage.chunk_id}", passage.text):
                events.append(_ev("passage_withheld", chunk=passage.chunk_id))
                continue
            evidence.append(passage.model_dump(mode="json"))
    return {"evidence": evidence, "events": events}


def _cited(sentence, allowed: set[str]) -> tuple[list[str], int]:
    valid = []
    for citation in sentence.citations:
        if citation in allowed and citation not in valid:
            valid.append(citation)
    return valid, len(sentence.citations) - len(valid)


async def _verified(ctx: RunContext, text: str, citations: list[str], by_id: dict) -> dict | None:
    claim, owners = await verify_statement(ctx, text, [by_id[c]["text"] for c in citations])
    if claim is None or claim.label != "SUPPORTS":
        return None
    support = sorted({citations[p] for p, _ in owners})
    return {"text": text, "citations": citations, "support": support,
            "evidence_sentences": [[citations[p], s] for p, s in owners]}


async def synthesize(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    evidence = state.get("evidence", [])
    if not evidence:
        return {"answer": [], "terminal": "abstained", "events": [_ev("abstained", reason="no evidence")]}
    by_id = {p["chunk_id"]: p for p in evidence}
    context = "\n\n".join(fence(p["chunk_id"], p["text"]) for p in evidence)
    try:
        draft = await ctx.model("synthesize", Draft, [
            {"role": "system", "content": prompt("synthesize")},
            {"role": "user", "content": f"Question: {state['question']}\n\nPassages:\n{context}"}])
    except (BudgetExhausted, OutputRejected) as error:
        return {"answer": [], "terminal": "abstained", "events": [_ev("abstained", reason=str(error))]}
    kept, dropped, events = [], 0, []
    for sentence in draft.sentences:
        citations, invalid = _cited(sentence, set(by_id))
        if invalid:
            events.append(_ev("citation_removed", count=invalid))
        if not ctx.config.verify_answer:  # ablation: deterministic citation check only
            if citations:
                kept.append({"text": sentence.text, "citations": citations, "support": [], "evidence_sentences": [],
                             "rewritten": False, "verified": False})
            else:
                dropped += 1
            continue
        try:
            result = await _verified(ctx, sentence.text, citations, by_id) if citations else None
            if result is None and ctx.config.fix_once and citations:
                fix = await ctx.model("fix", Fix, [
                    {"role": "system", "content": prompt("fix")},
                    {"role": "user", "content": f"Sentence: {sentence.text}\n\nPassages:\n"
                                                + "\n\n".join(fence(c, by_id[c]["text"]) for c in citations)}])
                for rewrite in fix.sentences:
                    fixed, _ = _cited(rewrite, set(citations))
                    if fixed and (checked := await _verified(ctx, rewrite.text, fixed, by_id)):
                        kept.append({**checked, "rewritten": True})
                        break
                else:
                    dropped += 1
                    events.append(_ev("sentence_dropped", reason="unsupported after rewrite"))
            elif result is None:
                dropped += 1
                events.append(_ev("sentence_dropped", reason="no valid citation" if not citations else "unsupported"))
            else:
                kept.append({**result, "rewritten": False})
        except (BudgetExhausted, OutputRejected) as error:
            dropped += 1
            events.append(_ev("sentence_dropped", reason=str(error)))
    if len(kept) < ctx.config.min_verified:
        return {"answer": [], "dropped": dropped, "terminal": "abstained",
                "events": events + [_ev("abstained", reason=f"{len(kept)} verified sentences")]}
    return {"answer": kept, "dropped": dropped, "events": events}


# ----------------------------------------------------------------------------- verify mode

async def claims(state: State, runtime) -> dict:
    ctx: RunContext = runtime.context
    if state.get("oracle_ids") is not None:
        ids = list(state["oracle_ids"])
    else:
        found = await ctx.tool("search", {"query": state["question"], "k": ctx.config.verify_k,
                                          "mode": ctx.config.verify_search_mode, "rerank": False})
        ids = [hit.paper_id for hit in found.hits]

    async def one(paper_id: str) -> dict:
        paper = await ctx.tool("get_paper", {"paper_id": paper_id})
        sentences = paper.sentences or [paper.abstract]
        if ctx.is_flagged(f"abstract:{paper_id}", " ".join(sentences)):
            return {"paper_id": paper_id, "label": "NOT_ENOUGH_INFO", "evidence": [], "withheld": True}
        claim = await judge(ctx, state["question"], sentences)
        return {"paper_id": paper_id, "label": claim.label, "evidence": list(claim.evidence)}

    results = await asyncio.gather(*[one(paper_id) for paper_id in ids], return_exceptions=True)
    rows, events = [], []
    for paper_id, result in zip(ids, results, strict=True):
        if isinstance(result, (BudgetExhausted, OutputRejected, ToolFailed)):
            events.append(_ev("claim_failed", paper=paper_id, reason=str(result)))
            rows.append({"paper_id": paper_id, "label": "NOT_ENOUGH_INFO", "evidence": [], "failed": True})
        elif isinstance(result, BaseException):
            raise result
        else:
            rows.append(result)
    return {"claims": rows, "ranking": ids, "events": events}


# ----------------------------------------------------------------------------- assembly and runner

def build_graph():
    from langgraph.graph import END, START, StateGraph

    graph = StateGraph(State, context_schema=RunContext)
    for name, node in (("guard", guard), ("seed", seed), ("search_one", search_one), ("fuse", fuse),
                       ("plan", plan), ("finish", finish), ("read", read), ("synthesize", synthesize),
                       ("claims", claims)):
        graph.add_node(name, node)
    graph.add_edge(START, "guard")
    graph.add_conditional_edges("guard", after_guard, {"end": END, "seed": "seed", "claims": "claims"})
    graph.add_edge("seed", "fuse")
    graph.add_edge("fuse", "plan")
    graph.add_conditional_edges("plan", after_plan, ["search_one", "finish"])
    graph.add_edge("search_one", "fuse")
    graph.add_conditional_edges("finish", after_finish, {"read": "read", "end": END})
    graph.add_edge("read", "synthesize")
    graph.add_edge("synthesize", END)
    graph.add_edge("claims", END)
    return graph


_COMPILED: dict[str, Any] = {}


def compiled(checkpointer=None):
    key = f"cp:{id(checkpointer)}" if checkpointer is not None else "plain"
    if key not in _COMPILED:
        _COMPILED[key] = build_graph().compile(checkpointer=checkpointer)
    return _COMPILED[key]


@dataclass
class AgentResult:
    question: str
    mode: str
    terminal: str
    ranking: list[str]
    queries: list[str]
    answer: list[dict]
    evidence: list[str]
    claims: list[dict]
    dropped: int
    events: list[dict]
    llm_calls: int
    prompt_tokens: int
    completion_tokens: int
    rejected_outputs: int
    tool_calls: int
    iterations: int
    latency_ms: float
    index_generations: list[str]

    def summary(self) -> dict:
        """The reproducible part of a run, for per-query.jsonl. Latency lives in timings."""
        row = asdict(self)
        row.pop("latency_ms")
        return row


async def run_agent(ctx: RunContext, question: str, mode: str, *, oracle_ids: list[str] | None = None,
                    thread_id: str | None = None, checkpointer=None, on_update=None) -> AgentResult:
    """Run the graph to its end. `on_update(node, keys)` is awaited after each node, for streaming."""
    if mode not in ("find", "verify", "answer"):
        raise ValueError(f"Unknown mode {mode!r}")
    app = compiled(checkpointer)
    started = perf_counter_ns()
    values: dict = {"question": question, "mode": mode, "terminal": "running"}
    inputs: dict = dict(values)
    if oracle_ids is not None:
        inputs["oracle_ids"] = list(oracle_ids)
    config = {"configurable": {"thread_id": thread_id}} if thread_id else None
    terminal = None
    with span("invoke_agent", {"gen_ai.operation.name": "invoke_agent", "gen_ai.agent.name": AGENT_NAME,
                               "agent.mode": mode}) as current:
        try:
            async with asyncio.timeout(ctx.config.deadline_s + 5):
                async for kind, chunk in app.astream(inputs, config=config, context=ctx,
                                                     stream_mode=["values", "updates"]):
                    if kind == "values":
                        values = chunk
                    elif on_update is not None:
                        for node, update in chunk.items():
                            await on_update(node, sorted(update or {}))
        except TimeoutError:
            terminal = "timeout"
        except BudgetExhausted as error:
            terminal = f"budget:{error}"
        except ToolFailed:
            terminal = "tool_failed"
        except OutputRejected:
            terminal = "output_rejected"
        if terminal is None:
            terminal = values.get("terminal", "running")
            terminal = "ok" if terminal == "running" else terminal
        result = AgentResult(
            question=question, mode=mode, terminal=terminal, ranking=list(values.get("ranking", [])),
            queries=list(values.get("queries", [])), answer=list(values.get("answer", [])),
            evidence=[p["chunk_id"] for p in values.get("evidence", [])],
            claims=list(values.get("claims", [])), dropped=int(values.get("dropped", 0)),
            events=list(values.get("events", [])), llm_calls=ctx.usage.calls,
            prompt_tokens=ctx.usage.prompt_tokens, completion_tokens=ctx.usage.completion_tokens,
            rejected_outputs=ctx.usage.rejected_outputs, tool_calls=ctx.tool_calls,
            iterations=int(values.get("round", 0)), latency_ms=(perf_counter_ns() - started) / 1e6,
            index_generations=sorted({r["index_generation"] for r in values.get("runs", [])}))
        if current is not None:
            current.set_attributes({"agent.terminal": terminal, "agent.iterations": result.iterations,
                                    "agent.tool_calls": result.tool_calls, "agent.sentences_dropped": result.dropped,
                                    "gen_ai.usage.input_tokens": result.prompt_tokens,
                                    "gen_ai.usage.output_tokens": result.completion_tokens})
    return result
