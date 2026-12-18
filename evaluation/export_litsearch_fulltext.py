"""Export LitSearch papers with their full text as JSON lines, for the paper store.

    python evaluation/export_litsearch_fulltext.py SOURCE_DIR OUT.jsonl

Reads the six pinned `corpus_clean` files (config/litsearch-source.json, checked by size and
SHA-256) and writes `{"paper_id", "title", "abstract", "full_text"}` per paper in file order. Runs in
the embedding environment, which has pyarrow; the store is then built in the agent environment:
`python -m search_retrieval.paperstore.build jsonl OUT.jsonl STORE.sqlite ...`.
"""

from hashlib import file_digest
import json
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    import pyarrow.parquet as parquet

    source, out = Path(sys.argv[1]), Path(sys.argv[2])
    pinned = json.loads((ROOT / "config" / "litsearch-source.json").read_text())
    for row in pinned["files"]:
        path = source / row["path"]
        with path.open("rb") as stream:
            if path.stat().st_size != row["bytes"] or file_digest(stream, "sha256").hexdigest() != row["sha256"]:
                raise ValueError(f"{row['path']} differs from the pinned LitSearch file")
    if out.exists():
        raise FileExistsError(out)
    papers = with_text = 0
    with open(out.with_suffix(".partial"), "w", encoding="utf-8", newline="\n") as target:
        for row in sorted(pinned["files"], key=lambda r: r["path"]):
            if not row["path"].startswith("corpus_clean/"):
                continue
            table = parquet.read_table(source / row["path"], columns=["corpusid", "title", "abstract", "full_paper"])
            for paper in table.to_pylist():
                text = paper["full_paper"] or None
                target.write(json.dumps({"paper_id": str(paper["corpusid"]), "title": paper["title"] or "",
                                         "abstract": paper["abstract"] or "", "full_text": text},
                                        ensure_ascii=False) + "\n")
                papers += 1
                with_text += text is not None
    out.with_suffix(".partial").rename(out)
    print(json.dumps({"papers": papers, "with_full_text": with_text}))
    return 0 if papers == 64183 else 1


if __name__ == "__main__":
    raise SystemExit(main())
