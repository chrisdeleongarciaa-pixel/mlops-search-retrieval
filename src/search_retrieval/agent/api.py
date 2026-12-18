"""agent-api: the compiled graph behind FastAPI, with persistent runs in PostgreSQL.

    AGENT_LLM_URL=http://127.0.0.1:8000 AGENT_MODEL=Qwen/Qwen3.6-35B-A3B-FP8 AGENT_MCP_URL=http://127.0.0.1:8765/mcp \
    AGENT_POSTGRES_DSN=postgresql://... AGENT_API_KEY=... uvicorn search_retrieval.agent.api:app

| Endpoint | Behaviour |
| --- | --- |
| `POST /v1/runs` | Run one mode; returns the result, citations, run and trace IDs, tokens, tool calls, cost estimate, latency. |
| `POST /v1/runs/stream` | The same as Server-Sent Events: one event per finished node, then the result. |
| `GET /v1/runs/{run_id}` | The run's last checkpointed state. |
| `POST /v1/runs/{run_id}/feedback` | A rating of one answer sentence, stored for later review. |
| `GET /healthz`, `GET /readyz` | Liveness; readiness checks the model server, the MCP server and PostgreSQL. |

Each run's ID is its LangGraph thread ID, so a run survives a restart and can be inspected step
by step. Concurrency is capped by a semaphore sized to what the model server sustains: without
it a burst fills vLLM's queue and every run times out together. The API key and the per-key rate
limit are a minimum, not an authorization model.
"""

import asyncio
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
import hmac
import json
import os
from time import monotonic
from typing import Literal
import uuid

from pydantic import BaseModel, Field

from search_retrieval.agent.graph import AgentConfig, compiled, run_agent
from search_retrieval.agent.guardrails import GuardPolicy, TeiPromptGuard
from search_retrieval.agent.llm import OpenAIChat
from search_retrieval.agent.systems import make_context
from search_retrieval.agent.telemetry import configure
from search_retrieval.agent.tools import McpTools


class RunRequest(BaseModel):
    mode: Literal["find", "verify", "answer"]
    question: str = Field(min_length=1, max_length=2000)
    oracle_ids: list[str] | None = Field(default=None, max_length=20)


class Feedback(BaseModel):
    sentence: int = Field(ge=0, le=20)
    rating: Literal[-1, 1]
    comment: str = Field(default="", max_length=1000)


@dataclass
class Services:
    chat: object
    tools: object
    config: AgentConfig
    guard: GuardPolicy
    checkpointer: object
    semaphore: asyncio.Semaphore
    api_key: str | None
    rate_per_minute: int = 30
    usd_per_mtok: float | None = None
    feedback: list = field(default_factory=list)
    buckets: dict = field(default_factory=dict)
    readiness: dict = field(default_factory=dict)
    store_feedback: object = None  # async callable(row); defaults to the in-memory list

    def allow(self, key: str) -> bool:
        tokens, last = self.buckets.get(key, (float(self.rate_per_minute), monotonic()))
        now = monotonic()
        tokens = min(self.rate_per_minute, tokens + (now - last) * self.rate_per_minute / 60)
        if tokens < 1:
            self.buckets[key] = (tokens, now)
            return False
        self.buckets[key] = (tokens - 1, now)
        return True


def create_app(services_factory):
    """`services_factory` is an async context manager yielding Services; tests inject fakes."""
    from fastapi import Depends, FastAPI, Header, HTTPException
    from fastapi.responses import StreamingResponse

    @asynccontextmanager
    async def lifespan(app):
        async with services_factory() as services:
            app.state.services = services
            compiled(services.checkpointer)  # compile once at start-up
            yield

    app = FastAPI(title="agent-api", version="0.1.0", lifespan=lifespan)

    def services() -> Services:
        return app.state.services

    def authorized(x_api_key: str | None = Header(default=None), s: Services = Depends(services)) -> str:
        if s.api_key and not (x_api_key and hmac.compare_digest(x_api_key, s.api_key)):
            raise HTTPException(401, "missing or invalid API key")
        key = x_api_key or "anonymous"
        if not s.allow(key):
            raise HTTPException(429, "rate limit")
        return key

    def body(result, run_id: str, s: Services) -> dict:
        tokens = result.prompt_tokens + result.completion_tokens
        return {"run_id": run_id, "trace_id": _trace_id(), "mode": result.mode, "terminal": result.terminal,
                "ranking": result.ranking, "answer": result.answer, "claims": result.claims,
                "queries": result.queries, "events": result.events, "tokens": tokens,
                "llm_calls": result.llm_calls, "tool_calls": result.tool_calls, "iterations": result.iterations,
                "latency_ms": round(result.latency_ms, 1),
                "cost_usd_estimate": tokens * s.usd_per_mtok / 1e6 if s.usd_per_mtok else None}

    async def execute(request: RunRequest, s: Services, run_id: str, on_update=None):
        async with s.semaphore:
            ctx = make_context(s.chat, s.tools, s.config, s.guard)
            return await run_agent(ctx, request.question, request.mode, oracle_ids=request.oracle_ids,
                                   thread_id=run_id, checkpointer=s.checkpointer, on_update=on_update)

    @app.post("/v1/runs")
    async def create_run(request: RunRequest, _: str = Depends(authorized), s: Services = Depends(services)):
        run_id = str(uuid.uuid4())
        return body(await execute(request, s, run_id), run_id, s)

    @app.post("/v1/runs/stream")
    async def stream_run(request: RunRequest, _: str = Depends(authorized), s: Services = Depends(services)):
        run_id = str(uuid.uuid4())
        queue: asyncio.Queue = asyncio.Queue()

        async def on_update(node, keys):
            await queue.put(("node", {"node": node, "updated": keys}))

        async def worker():
            try:
                result = await execute(request, s, run_id, on_update)
                await queue.put(("result", body(result, run_id, s)))
            except Exception as error:  # reported to the client, then the stream ends
                await queue.put(("error", {"error": type(error).__name__, "detail": str(error)[:300]}))
            await queue.put(None)

        async def events():
            yield f"event: start\ndata: {json.dumps({'run_id': run_id})}\n\n"
            task = asyncio.create_task(worker())
            while (item := await queue.get()) is not None:
                kind, data = item
                yield f"event: {kind}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"
            await task

        return StreamingResponse(events(), media_type="text/event-stream")

    @app.get("/v1/runs/{run_id}")
    async def get_run(run_id: str, _: str = Depends(authorized), s: Services = Depends(services)):
        state = await compiled(s.checkpointer).aget_state({"configurable": {"thread_id": run_id}})
        if not state.values:
            raise HTTPException(404, "unknown run")
        values = state.values
        return {"run_id": run_id, "next": list(state.next), "terminal": values.get("terminal"),
                "question": values.get("question"), "mode": values.get("mode"),
                "queries": values.get("queries", []), "ranking": values.get("ranking", []),
                "answer": values.get("answer", []), "claims": values.get("claims", [])}

    @app.post("/v1/runs/{run_id}/feedback", status_code=201)
    async def feedback(run_id: str, item: Feedback, _: str = Depends(authorized), s: Services = Depends(services)):
        state = await compiled(s.checkpointer).aget_state({"configurable": {"thread_id": run_id}})
        answer = (state.values or {}).get("answer", [])
        if item.sentence >= len(answer):
            raise HTTPException(404, "unknown run or sentence")
        row = {"run_id": run_id, **item.model_dump(), "sentence_text": answer[item.sentence]["text"]}
        if s.store_feedback is not None:
            await s.store_feedback(row)
        else:
            s.feedback.append(row)
        return {"stored": True}

    @app.get("/healthz")
    async def healthz():
        return {"ok": True}

    @app.get("/readyz")
    async def readyz(s: Services = Depends(services)):
        checks = {}
        for name, probe in s.readiness.items():
            try:
                await probe()
                checks[name] = "ok"
            except Exception as error:
                checks[name] = f"failed: {type(error).__name__}"
        ready = all(value == "ok" for value in checks.values())
        if not ready:
            raise HTTPException(503, checks)
        return checks

    return app


def _trace_id() -> str | None:
    try:
        from opentelemetry import trace

        context = trace.get_current_span().get_span_context()
        return format(context.trace_id, "032x") if context.trace_id else None
    except ImportError:
        return None


FEEDBACK_TABLE = """CREATE TABLE IF NOT EXISTS agent_feedback (
    id BIGSERIAL PRIMARY KEY, run_id TEXT NOT NULL, sentence INTEGER NOT NULL, rating SMALLINT NOT NULL
        CHECK (rating IN (-1, 1)), comment TEXT NOT NULL, sentence_text TEXT NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now())"""


@asynccontextmanager
async def production_services():
    """Services from the environment: vLLM, scisearch-mcp, PostgreSQL checkpoints, Prompt Guard."""
    import httpx
    from langgraph.checkpoint.memory import InMemorySaver

    configure("agent-api")
    env = os.environ
    chat = OpenAIChat(env["AGENT_LLM_URL"], env["AGENT_MODEL"])
    guard_url = env.get("AGENT_GUARD_URL")
    classifier = TeiPromptGuard(guard_url, env.get("AGENT_GUARD_MODEL", "prompt-guard")) if guard_url else None
    config = AgentConfig(scope_check=True, **json.loads(env.get("AGENT_CONFIG_JSON", "{}")))
    async with McpTools(env["AGENT_MCP_URL"]) as tools:
        dsn = env.get("AGENT_POSTGRES_DSN")
        if dsn:
            from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver

            async with AsyncPostgresSaver.from_conn_string(dsn) as checkpointer:
                await checkpointer.setup()
                async with checkpointer.conn.cursor() as cursor:
                    await cursor.execute(FEEDBACK_TABLE)
                services = _services(chat, tools, config, classifier, checkpointer, env, httpx)

                async def store(row):
                    async with checkpointer.conn.cursor() as cursor:
                        await cursor.execute(
                            "INSERT INTO agent_feedback (run_id, sentence, rating, comment, sentence_text) "
                            "VALUES (%s, %s, %s, %s, %s)",
                            (row["run_id"], row["sentence"], row["rating"], row["comment"], row["sentence_text"]))
                services.store_feedback = store
                yield services
        else:
            yield _services(chat, tools, config, classifier, InMemorySaver(), env, httpx)


def _services(chat, tools, config, classifier, checkpointer, env, httpx) -> Services:
    async def model():
        async with httpx.AsyncClient(timeout=3) as client:
            (await client.get(env["AGENT_LLM_URL"].rstrip("/") + "/v1/models")).raise_for_status()

    async def mcp():
        await tools.schemas()

    readiness = {"model": model, "mcp": mcp}
    if hasattr(checkpointer, "conn"):
        async def postgres():
            async with checkpointer.conn.cursor() as cursor:
                await cursor.execute("SELECT 1")
        readiness["postgres"] = postgres
    return Services(chat, tools, config, GuardPolicy(classifier), checkpointer,
                    asyncio.Semaphore(int(env.get("AGENT_MAX_CONCURRENCY", "16"))), env.get("AGENT_API_KEY"),
                    int(env.get("AGENT_RATE_PER_MINUTE", "30")),
                    float(env["AGENT_USD_PER_MTOK"]) if env.get("AGENT_USD_PER_MTOK") else None,
                    readiness=readiness)


def __getattr__(name):  # `uvicorn search_retrieval.agent.api:app` builds the production app lazily
    if name == "app":
        return create_app(production_services)
    raise AttributeError(name)
