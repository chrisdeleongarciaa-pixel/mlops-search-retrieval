"""The systems compared on LitSearch, all through the same tools, model client and accounting.

| System | What it does |
| --- | --- |
| `b0` | One hybrid search for the original question (the deployed service). |
| `b1` | B0 with its top 50 reranked by the cross-encoder in scisearch-mcp. |
| `b2` | Closed book: the model lists titles from memory, matched exactly against the corpus. |
| `agent` | The graph in `graph.py`. |
| `react` | Ablation: the model drives the same MCP tools with native tool calling. |
"""

import json
from time import perf_counter_ns

from search_retrieval.agent.graph import AgentConfig, AgentResult, BudgetExhausted, RunContext, run_agent
from search_retrieval.agent.guardrails import GuardPolicy
from search_retrieval.agent.llm import ChatModel, OutputRejected, StructuredCaller, Usage
from search_retrieval.agent.prompts import prompt
from search_retrieval.agent.schemas import Selection, Titles
from search_retrieval.agent.tools import ToolFailed, Tools


SYSTEMS = ("b0", "b1", "b2", "agent", "react")


def make_context(chat: ChatModel, tools: Tools, config: AgentConfig, guard: GuardPolicy) -> RunContext:
    usage = Usage()
    holder: dict = {}
    caller = StructuredCaller(chat, usage, before_call=lambda: holder["ctx"].check())
    holder["ctx"] = context = RunContext(llm=caller, tools=tools, config=config, guard=guard, usage=usage)
    return context


def _result(ctx: RunContext, question: str, ranking: list[str], started: int, *, terminal: str = "ok",
            queries=(), events=(), generations=()) -> AgentResult:
    return AgentResult(question=question, mode="find", terminal=terminal, ranking=ranking[:ctx.config.output_depth],
                       queries=list(queries), answer=[], evidence=[], claims=[], dropped=0, events=list(events),
                       llm_calls=ctx.usage.calls, prompt_tokens=ctx.usage.prompt_tokens,
                       completion_tokens=ctx.usage.completion_tokens, rejected_outputs=ctx.usage.rejected_outputs,
                       tool_calls=ctx.tool_calls, iterations=0, latency_ms=(perf_counter_ns() - started) / 1e6,
                       index_generations=sorted(set(generations)))


async def single_search(ctx: RunContext, question: str, *, rerank: bool) -> AgentResult:
    started = perf_counter_ns()
    found = await ctx.tool("search", {"query": question, "k": ctx.config.search_depth,
                                      "mode": ctx.config.search_mode, "rerank": rerank})
    return _result(ctx, question, [hit.paper_id for hit in found.hits], started, queries=[question],
                   generations=[found.index_generation])


async def closed_book(ctx: RunContext, question: str, resolve) -> AgentResult:
    """`resolve(title) -> [paper_id]` matches a normalized title exactly; unmatched titles are dropped."""
    started = perf_counter_ns()
    try:
        titles = await ctx.model("closed_book", Titles, [{"role": "system", "content": prompt("closed_book")},
                                                         {"role": "user", "content": question}])
    except OutputRejected:
        return _result(ctx, question, [], started, terminal="output_rejected")
    ranking: list[str] = []
    for title in titles.titles:
        for paper_id in resolve(title):
            if paper_id not in ranking:
                ranking.append(paper_id)
    return _result(ctx, question, ranking, started,
                   events=[{"kind": "titles", "listed": len(titles.titles), "matched": len(ranking)}])


def _tool_message(name: str, value) -> str:
    """Compact tool output for the ReAct transcript: what a model needs, bounded in size."""
    data = value.model_dump(mode="json")
    if name == "search":
        data = {"hits": [{"paper_id": h["paper_id"], "snippet": h["snippet"][:300]} for h in data["hits"]]}
    return json.dumps(data, ensure_ascii=False)[:6000]


async def react(ctx: RunContext, question: str, *, max_steps: int = 8) -> AgentResult:
    """Ablation: native tool calling over the MCP tool list, then one structured selection."""
    started = perf_counter_ns()
    listed = await ctx.tools.schemas()
    tools = [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                                "parameters": t["parameters"]}} for t in listed]
    messages = [{"role": "system", "content": prompt("react")}, {"role": "user", "content": question}]
    seen: list[str] = []
    queries, generations, terminal = [], set(), "ok"
    try:
        for _ in range(max_steps):
            ctx.check()
            completion = await ctx.llm.chat.complete({"messages": messages, "tools": tools, "max_tokens": 1024,
                                                      "thinking": "react" in ctx.config.thinking})
            ctx.usage.add("react", completion)
            if not completion.tool_calls:
                break
            messages.append({"role": "assistant", "content": completion.text or None, "tool_calls": [
                {"id": c["id"], "type": "function", "function": {"name": c["name"], "arguments": c["arguments"]}}
                for c in completion.tool_calls]})
            for call in completion.tool_calls:
                try:
                    arguments = json.loads(call["arguments"])
                    value = await ctx.tool(call["name"], arguments)
                    content = _tool_message(call["name"], value)
                    if call["name"] == "search":
                        queries.append(arguments.get("query", ""))
                        generations.add(value.index_generation)
                        seen.extend(h.paper_id for h in value.hits if h.paper_id not in seen)
                except (ToolFailed, ValueError, TypeError) as error:
                    content = f"error: {error}"
                messages.append({"role": "tool", "tool_call_id": call["id"], "content": content})
        choice = await ctx.model("select", Selection, messages + [
            {"role": "user", "content": "List the IDs of the papers that satisfy the question, most relevant first."}])
        chosen = [paper_id for paper_id in dict.fromkeys(choice.paper_ids) if paper_id in seen]
    except BudgetExhausted as error:
        chosen, terminal = [], f"budget:{error}"
    except OutputRejected:
        chosen, terminal = [], "output_rejected"
    ranking = chosen + [paper_id for paper_id in seen if paper_id not in chosen]
    return _result(ctx, question, ranking, started, terminal=terminal, queries=queries, generations=generations)


def failed(ctx: RunContext, question: str, mode: str, error: Exception) -> AgentResult:
    """A run that could not finish: empty output, scored as zero, with the cause in its terminal state."""
    result = _result(ctx, question, [], perf_counter_ns(), terminal=f"failed:{type(error).__name__}")
    result.mode, result.latency_ms = mode, 0.0
    result.events = [{"kind": "failed", "reason": str(error)[:300]}]
    return result


async def run_system(system: str, ctx: RunContext, question: str, *, resolve=None) -> AgentResult:
    if system == "b0":
        return await single_search(ctx, question, rerank=False)
    if system == "b1":
        return await single_search(ctx, question, rerank=True)
    if system == "b2":
        return await closed_book(ctx, question, resolve)
    if system == "agent":
        return await run_agent(ctx, question, "find")
    if system == "react":
        return await react(ctx, question)
    raise ValueError(f"Unknown system {system!r}; expected one of {SYSTEMS}")
