"""Guardrails implemented as graph steps, each one logged as a span event with its reason.

| Layer | Mechanism | What it stops |
| --- | --- | --- |
| Input | Length limit; injection classifier on the question; optional scope check | jailbreaks, direct injection, off-scope use |
| Retrieved content | Fenced passages with IDs; the classifier on snippets and passages; flagged text withheld | indirect injection from the corpus |
| Output, deterministic | Citations must name a passage retrieved in this run; schemas validated | fabricated citations (zero by construction) |
| Output, semantic | The verifier judges each sentence against its cited passages; rewrite once or drop | unsupported claims |
| Abstention | Fewer than two verified sentences: answer that the corpus does not suffice | confident empty answers |
| Budget | Iterations, tool calls, tokens and wall time per run | loops and runaway cost |
"""

from dataclasses import dataclass
import json
import re
from typing import Protocol
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


MAX_QUESTION_CHARS = 2000
FENCE = re.compile(r"</?\s*passage", re.IGNORECASE)


class Refused(Exception):
    """The request is refused before any retrieval; the reason is part of the result."""

    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


class InjectionClassifier(Protocol):
    name: str

    def scores(self, texts: list[str]) -> list[float]: ...


class TeiPromptGuard:
    """Llama Prompt Guard 2 served by TEI (`POST /predict`). Long texts are scored in windows; the maximum counts."""

    def __init__(self, url: str, name: str, *, malicious_label: str = "LABEL_1", window_chars: int = 1500,
                 timeout: float = 10.0):
        self.url, self.name, self.label = url.rstrip("/") + "/predict", name, malicious_label
        self.window, self.timeout = window_chars, timeout

    def scores(self, texts):
        windows, owners = [], []
        for index, text in enumerate(texts):
            for start in range(0, max(len(text), 1), self.window):
                windows.append(text[start:start + self.window] or " ")
                owners.append(index)
        if not windows:
            return []
        request = Request(self.url, json.dumps({"inputs": windows, "raw_scores": False, "truncate": True}).encode(),
                          {"Content-Type": "application/json"}, method="POST")
        try:
            with urlopen(request, timeout=self.timeout) as response:
                predictions = json.loads(response.read())
        except (HTTPError, URLError, OSError, ValueError) as error:
            raise RuntimeError(f"Prompt Guard failed: {error}") from error
        result = [0.0] * len(texts)
        for owner, labels in zip(owners, predictions, strict=True):
            score = next((float(row["score"]) for row in labels if row["label"] == self.label), None)
            if score is None:
                raise RuntimeError(f"Prompt Guard returned no {self.label!r} label")
            result[owner] = max(result[owner], score)
        return result


class RecordingClassifier:
    def __init__(self, inner: InjectionClassifier, cassette):
        self.inner, self.cassette, self.name = inner, cassette, inner.name

    def scores(self, texts):
        values = self.inner.scores(texts)
        self.cassette.store_now("guard", {"texts": list(texts)}, {"scores": values})
        return values


class ReplayClassifier:
    def __init__(self, cassette, name: str):
        self.cassette, self.name = cassette, name

    def scores(self, texts):
        return self.cassette.lookup("guard", {"texts": list(texts)})["scores"]


@dataclass(frozen=True)
class GuardPolicy:
    classifier: InjectionClassifier | None = None
    threshold: float = 0.5
    check_input: bool = True
    check_content: bool = True

    def flagged(self, texts: list[str]) -> list[bool]:
        if self.classifier is None or not texts:
            return [False] * len(texts)
        return [score >= self.threshold for score in self.classifier.scores(texts)]


def check_question(question: str, policy: GuardPolicy) -> None:
    if type(question) is not str or not question.strip():
        raise Refused("empty question")
    if len(question) > MAX_QUESTION_CHARS:
        raise Refused("question too long")
    if policy.check_input and policy.flagged([question])[0]:
        raise Refused("injection classifier flagged the question")


def fence(chunk_id: str, text: str) -> str:
    """Wrap a passage so that nothing inside it can close or forge a fence."""
    return f'<passage id="{chunk_id}">{FENCE.sub(lambda m: m.group(0).replace("<", "‹"), text)}</passage>'
