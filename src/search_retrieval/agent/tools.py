"""The agent's view of scisearch-mcp: typed calls that validate what comes back.

`McpTools` talks to the server through the MCP SDK client (Streamable HTTP, or in memory in
tests). `RecordingTools` and `ReplayTools` share the cassette with the model calls. Every call
counts against the run's tool budget before it is sent.
"""

from typing import Protocol

from pydantic import BaseModel

from search_retrieval.agent.cassette import Cassette
from search_retrieval.agent.schemas import Paper, Passages, Reranked, SearchResult


class ToolFailed(RuntimeError):
    """The server answered with an error, or with content that fails the tool's schema."""


RESULTS: dict[str, type[BaseModel]] = {"search": SearchResult, "get_paper": Paper, "read_chunks": Passages,
                                       "rerank": Reranked}


class Tools(Protocol):
    async def call(self, name: str, arguments: dict) -> BaseModel: ...

    async def schemas(self) -> list[dict]: ...


class McpTools:
    """An open MCP client session. Use `async with McpTools(target) as tools`."""

    def __init__(self, target, *, timeout: float = 30.0):
        from mcp.client import Client

        self._client = Client(target, raise_exceptions=False, read_timeout_seconds=timeout)

    async def __aenter__(self):
        await self._client.__aenter__()
        return self

    async def __aexit__(self, *exc):
        # Close the session normally and let the caller's exception propagate as it was raised,
        # not wrapped in the client's task-group exception group.
        await self._client.__aexit__(None, None, None)
        return False

    async def call(self, name, arguments):
        if name not in RESULTS:
            raise ToolFailed(f"Unknown tool {name!r}")
        result = await self._client.call_tool(name, arguments)
        if result.is_error:
            text = " ".join(getattr(item, "text", "") for item in result.content)[:500]
            raise ToolFailed(f"{name}: {text}")
        try:
            return RESULTS[name].model_validate(result.structured_content)
        except Exception as error:
            raise ToolFailed(f"{name} returned content outside its schema: {error}") from error

    async def schemas(self):
        listed = await self._client.list_tools()
        return [{"name": tool.name, "description": tool.description or "", "parameters": tool.input_schema}
                for tool in listed.tools]


class RecordingTools:
    def __init__(self, inner: Tools, cassette: Cassette):
        self.inner, self.cassette = inner, cassette

    async def call(self, name, arguments):
        request = {"name": name, "arguments": arguments}
        try:
            value = await self.inner.call(name, arguments)
        except ToolFailed as error:
            await self.cassette.store("tool", request, {"error": str(error)})
            raise
        await self.cassette.store("tool", request, {"result": value.model_dump(mode="json")})
        return value

    async def schemas(self):
        listed = await self.inner.schemas()
        await self.cassette.store("tool-schemas", {}, {"tools": listed})
        return listed


class ReplayTools:
    def __init__(self, cassette: Cassette):
        self.cassette = cassette

    async def call(self, name, arguments):
        response = self.cassette.lookup("tool", {"name": name, "arguments": arguments})
        if "error" in response:
            raise ToolFailed(response["error"])
        return RESULTS[name].model_validate(response["result"])

    async def schemas(self):
        return self.cassette.lookup("tool-schemas", {})["tools"]
