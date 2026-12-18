"""Model calls: an OpenAI-compatible client, its recording wrappers, and the structured-output caller.

Graph nodes never use tool calling. Each asks for one JSON object constrained by a Pydantic
model's schema (guided decoding in vLLM, a grammar in llama.cpp) and validates it at the boundary:
complete generation (`finish_reason == "stop"`), no duplicate keys, no unknown fields, values in
range. An invalid output earns one repair request that quotes the validation error; a second
failure is counted and raised. Only the ReAct ablation sends `tools`.
"""

from dataclasses import dataclass, field
import json
from time import perf_counter_ns
from typing import Protocol

from pydantic import BaseModel, ValidationError

from search_retrieval.agent.cassette import Cassette
from search_retrieval.agent.telemetry import AGENT_NAME, capture_content, span


class ModelUnavailable(RuntimeError):
    """The model server failed or answered something that is not a completion."""


class OutputRejected(ValueError):
    """The model's output failed validation twice."""


@dataclass(frozen=True)
class Completion:
    text: str
    finish_reason: str
    prompt_tokens: int
    completion_tokens: int
    tool_calls: tuple[dict, ...] = ()

    def to_json(self) -> dict:
        return {"text": self.text, "finish_reason": self.finish_reason, "prompt_tokens": self.prompt_tokens,
                "completion_tokens": self.completion_tokens, "tool_calls": list(self.tool_calls)}

    @classmethod
    def from_json(cls, value: dict) -> "Completion":
        return cls(value["text"], value["finish_reason"], value["prompt_tokens"], value["completion_tokens"],
                   tuple(value.get("tool_calls", ())))


class ChatModel(Protocol):
    name: str

    async def complete(self, request: dict) -> Completion: ...


class OpenAIChat:
    """POST /v1/chat/completions on vLLM or llama.cpp's server. Temperature 0 and a fixed seed."""

    def __init__(self, base_url: str, name: str, *, api_key: str | None = None, timeout: float = 120.0,
                 seed: int = 0, client=None):
        import httpx

        self.url, self.name, self.seed = base_url.rstrip("/") + "/v1/chat/completions", name, seed
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self._client = client or httpx.AsyncClient(timeout=timeout, headers=headers)

    async def complete(self, request: dict) -> Completion:
        import httpx

        payload = {"model": self.name, "messages": request["messages"], "max_tokens": request["max_tokens"],
                   "temperature": 0, "seed": self.seed,
                   "chat_template_kwargs": {"enable_thinking": bool(request.get("thinking", False))}}
        if request.get("schema") is not None:
            payload["response_format"] = {"type": "json_schema", "json_schema": {
                "name": request["schema_name"], "schema": request["schema"], "strict": True}}
        if request.get("tools"):
            payload["tools"], payload["tool_choice"] = request["tools"], "auto"
        try:
            response = await self._client.post(self.url, json=payload)
            response.raise_for_status()
            body = response.json()
            choice, usage = body["choices"][0], body["usage"]
            message = choice["message"]
            calls = tuple({"id": call["id"], "name": call["function"]["name"],
                           "arguments": call["function"]["arguments"]} for call in message.get("tool_calls") or ())
            return Completion(message.get("content") or "", choice["finish_reason"] or "",
                              int(usage["prompt_tokens"]), int(usage["completion_tokens"]), calls)
        except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError) as error:
            raise ModelUnavailable(f"Model call failed: {error}") from error


class RecordingChat:
    def __init__(self, inner: ChatModel, cassette: Cassette):
        self.inner, self.cassette, self.name = inner, cassette, inner.name

    async def complete(self, request: dict) -> Completion:
        completion = await self.inner.complete(request)
        await self.cassette.store("llm", request, completion.to_json())
        return completion


class ReplayChat:
    def __init__(self, cassette: Cassette, name: str):
        self.cassette, self.name = cassette, name

    async def complete(self, request: dict) -> Completion:
        return Completion.from_json(self.cassette.lookup("llm", request))


@dataclass
class Usage:
    calls: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    rejected_outputs: int = 0
    repairs: int = 0
    by_node: dict = field(default_factory=dict)

    def add(self, node: str, completion: Completion) -> None:
        self.calls += 1
        self.prompt_tokens += completion.prompt_tokens
        self.completion_tokens += completion.completion_tokens
        row = self.by_node.setdefault(node, [0, 0, 0])
        row[0] += 1
        row[1] += completion.prompt_tokens
        row[2] += completion.completion_tokens

    @property
    def tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens


def _unique(pairs):
    value = {}
    for key, item in pairs:
        if key in value:
            raise ValueError(f"Duplicate field {key!r}")
        value[key] = item
    return value


def parse(model: type[BaseModel], completion: Completion) -> BaseModel:
    if completion.finish_reason != "stop":
        raise ValueError(f"Incomplete generation ({completion.finish_reason or 'no finish reason'})")
    json.loads(completion.text, object_pairs_hook=_unique)
    return model.model_validate_json(completion.text)


def schema_of(model: type[BaseModel]) -> dict:
    return model.model_json_schema()


class StructuredCaller:
    def __init__(self, chat: ChatModel, usage: Usage, *, before_call=None):
        self.chat, self.usage, self.before_call = chat, usage, before_call

    async def __call__(self, node: str, model: type[BaseModel], messages: list[dict], *, max_tokens: int,
                       thinking: bool = False) -> BaseModel:
        request = {"messages": messages, "schema_name": model.__name__, "schema": schema_of(model),
                   "max_tokens": max_tokens, "thinking": thinking}
        for attempt in (1, 2):
            if self.before_call:
                self.before_call()
            attributes = {"gen_ai.operation.name": "chat", "gen_ai.request.model": self.chat.name,
                          "gen_ai.agent.name": AGENT_NAME, "agent.node": node, "agent.attempt": attempt}
            with span(f"chat {self.chat.name}", attributes) as current:
                started = perf_counter_ns()
                completion = await self.chat.complete(request)
                self.usage.add(node, completion)
                if current is not None:
                    current.set_attributes({"gen_ai.usage.input_tokens": completion.prompt_tokens,
                                            "gen_ai.usage.output_tokens": completion.completion_tokens,
                                            "agent.latency_ms": (perf_counter_ns() - started) / 1e6})
                    if capture_content():
                        current.set_attribute("gen_ai.output.text", completion.text[:4000])
            try:
                return parse(model, completion)
            except (ValueError, ValidationError) as error:
                self.usage.rejected_outputs += 1
                if attempt == 2:
                    raise OutputRejected(f"{node}: {error}") from error
                self.usage.repairs += 1
                message = str(error).splitlines()[0][:300]
                request = {**request, "messages": messages + [
                    {"role": "assistant", "content": completion.text[:2000]},
                    {"role": "user", "content": f"That output was rejected: {message}. "
                                                f"Answer again with one JSON object that matches the schema."}]}
        raise AssertionError("unreachable")
