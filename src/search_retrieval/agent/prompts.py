"""Versioned prompt files. Each prompt's SHA-256 is part of a run's identity."""

from functools import cache
from hashlib import sha256
from pathlib import Path


DIRECTORY = Path(__file__).parent / "prompts"


@cache
def prompt(name: str) -> str:
    return (DIRECTORY / f"{name}.md").read_text(encoding="utf-8").strip()


def digests() -> dict[str, str]:
    return {path.stem: sha256(path.read_bytes()).hexdigest() for path in sorted(DIRECTORY.glob("*.md"))}
