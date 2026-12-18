"""Build a paper store from a pinned corpus and write its sealed manifest.

    python -m search_retrieval.paperstore.build jsonl DATA_DIR/litsearch/fulltext.jsonl \
        DATA_DIR/stores/litsearch.sqlite --name litsearch-papers --data-dir DATA_DIR \
        --manifest manifests/store/litsearch-papers.json
    python -m search_retrieval.paperstore.build scifact DATA_DIR/scifact-release/data DATA_DIR/stores/scifact.sqlite ...

`jsonl` reads `{"paper_id", "title", "abstract", "full_text"?, "sentences"?}` lines; LitSearch's come
from evaluation/export_litsearch_fulltext.py, which checks the pinned source files. The index still
ranks title + U+0020 + abstract (bibliographic profile); the full text is read, never searched.
`scifact` reads `corpus.jsonl` of the SciFact release, whose abstracts are sentence lists.
"""

import argparse
from hashlib import file_digest
import json
from pathlib import Path

from search_retrieval.experiment.manifests import seal
from search_retrieval.paperstore.store import PaperRecord, PaperStore, build


ROOT = Path(__file__).resolve().parents[3]


def _digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def scifact_records(release: Path):
    with (release / "corpus.jsonl").open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            sentences = tuple(row["abstract"])
            yield PaperRecord(str(row["doc_id"]), row["title"], " ".join(sentences), sentences=sentences)


def jsonl_records(path: Path):
    with path.open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            sentences = tuple(row["sentences"]) if row.get("sentences") is not None else None
            yield PaperRecord(str(row["paper_id"]), row["title"], row["abstract"], row.get("full_text"), sentences)


READERS = {"scifact": scifact_records, "jsonl": jsonl_records}


def manifest_body(path: Path, generation: str, *, name: str, max_bytes: int, builder: str,
                  data_dir: Path | None, note: str = "") -> dict:
    """Verify a freshly built store and describe it for its sealed `store` manifest."""
    store = PaperStore(path, expected_generation=generation)
    store.verify()
    return {"name": name, "generation": generation, "papers": store.papers, "max_bytes": max_bytes,
            "file": str(Path(path).resolve().relative_to(Path(data_dir).resolve())) if data_dir else Path(path).name,
            "file_sha256": _digest(Path(path)), "builder": builder, "source": note,
            "builder_sha256": _digest(Path(__file__)), "store_code_sha256": _digest(Path(__file__).with_name("store.py"))}


def write_manifest(relative: str, body: dict) -> None:
    target = ROOT / relative
    if target.exists():
        raise FileExistsError(f"{relative} exists: a store manifest is written once")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(seal("store", body), indent=2) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("kind", choices=sorted(READERS))
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--max-bytes", type=int, default=1500)
    parser.add_argument("--manifest", help="repository-relative path of the sealed store manifest to write")
    parser.add_argument("--data-dir", type=Path, help="the manifest records the store file relative to it")
    parser.add_argument("--source-note", default="", help="what the source is, e.g. the corpus manifest it came from")
    args = parser.parse_args()
    generation = build(READERS[args.kind](args.source), args.out, name=args.name, max_bytes=args.max_bytes)
    body = manifest_body(args.out, generation, name=args.name, max_bytes=args.max_bytes, builder=args.kind,
                         data_dir=args.data_dir, note=args.source_note)
    if args.manifest:
        write_manifest(args.manifest, body)
    print(json.dumps(body, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
