"""One set of Pydantic models for the tool contract, the graph state and the model's outputs.

The MCP server declares its tools with these models, the client validates the structured content
it receives against them, and the language model is constrained to the JSON schemas of the output
models below. A field the model invents, a missing field or a value out of range is an error at
every boundary, never a silent default.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, strict=True)


Text = Annotated[str, StringConstraints(min_length=1, max_length=2000, strip_whitespace=False)]
Query = Annotated[str, StringConstraints(min_length=1, max_length=400)]
PaperId = Annotated[str, StringConstraints(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_.-]+$")]
ChunkId = Annotated[str, StringConstraints(min_length=3, max_length=80, pattern=r"^[A-Za-z0-9_.-]+:[0-9]+$")]
Sha256 = Annotated[str, StringConstraints(pattern=r"^[0-9a-f]{64}$")]
Mode = Literal["find", "verify", "answer"]
SearchMode = Literal["hybrid", "bm25", "dense"]


# ---------------------------------------------------------------- tool contract (scisearch-mcp)

class Hit(Strict):
    paper_id: PaperId
    title: str
    score: float
    snippet: str = Field(max_length=600)


class SearchResult(Strict):
    hits: list[Hit] = Field(max_length=100)
    index_generation: str = Field(min_length=1, max_length=128)
    store_generation: Sha256
    reranked: bool
    reranker: str | None = None


class Scored(Strict):
    paper_id: PaperId
    score: float


class Reranked(Strict):
    ranked: list[Scored] = Field(max_length=100)
    reranker: str


class Paper(Strict):
    paper_id: PaperId
    title: str
    abstract: str
    n_chunks: int = Field(ge=1)
    has_full_text: bool
    sentences: list[str] | None = None
    source_sha256: Sha256
    store_generation: Sha256


class Passage(Strict):
    """A citable span: the UTF-8 byte range of one source text of one paper revision."""

    chunk_id: ChunkId
    paper_id: PaperId
    source: Literal["abstract", "full_paper", "sentence"]
    text: str = Field(min_length=1)
    byte_start: int = Field(ge=0)
    byte_end: int = Field(ge=1)
    sha256: Sha256
    store_generation: Sha256


class Passages(Strict):
    passages: list[Passage] = Field(max_length=5)


# ---------------------------------------------------------------- model outputs (guided decoding)

class Plan(Strict):
    """One reflection step: stop, or name what is missing and the searches that would find it."""

    done: bool
    missing_facets: list[Query] = Field(max_length=4)
    queries: list[Query] = Field(max_length=4)


class Selection(Strict):
    """Papers the model judges relevant, in its order. Only IDs shown to it are accepted."""

    paper_ids: list[PaperId] = Field(max_length=20)


class Claim(Strict):
    label: Literal["SUPPORTS", "REFUTES", "NOT_ENOUGH_INFO"]
    evidence: list[int] = Field(max_length=10)


class DraftSentence(Strict):
    text: Text
    citations: list[ChunkId] = Field(max_length=4)


class Draft(Strict):
    sentences: list[DraftSentence] = Field(min_length=1, max_length=8)


class Fix(Strict):
    """A rewrite of one unsupported sentence: zero sentences drops it."""

    sentences: list[DraftSentence] = Field(max_length=2)


class Scope(Strict):
    in_scope: bool


class Titles(Strict):
    """Closed-book baseline: titles the model recalls without searching."""

    titles: list[Annotated[str, StringConstraints(min_length=1, max_length=300)]] = Field(max_length=20)


OUTPUT_MODELS = {model.__name__: model for model in (Plan, Selection, Claim, Draft, Fix, Scope, Titles)}
