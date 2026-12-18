"""Pin the SciFact release, write its corpus and claim manifests, and build its sentence store.

    python evaluation/prepare_scifact.py --data-dir DIR [--download]

The release archive (allenai/scifact, data.tar.gz) holds corpus.jsonl (5,183 abstracts as sentence
lists) and claims_{train,dev,test}.jsonl. Test claims have no public labels, so:

| Query set | Claims | Split here | Use |
| --- | --- | --- | --- |
| scifact/claims-train | 809 | dev | prompt and parameter selection (a seeded subset per iteration) |
| scifact/claims-dev | 300 | test | reported once with `agent_bench.py report` |

The 300 development claims are the queries of BEIR SciFact test, which this repository already
used to select the dense encoder. The verifier never saw them, so the `oracle` setting (cited
abstracts given) is held out; the `open` setting's retrieval stage is not, and is reported as such.

First use writes the archive's SHA-256 into the manifests (trust on first use, then pinned).
Later runs verify every file against them. The manifests are committed before any run.
"""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
import shutil
import tarfile
from urllib.request import urlopen

from search_retrieval.experiment.manifests import read_manifest, seal


ROOT = Path(__file__).resolve().parents[1]
URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
DIRECTORY = "scifact-release/data"
MANIFESTS = {"corpus": "manifests/corpus/scifact-release.json",
             "train": "manifests/queries/scifact-claims-train.json",
             "dev": "manifests/queries/scifact-claims-dev.json"}


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def fetch(data_dir: Path) -> Path:
    archive = data_dir / "scifact-release" / "data.tar.gz"
    archive.parent.mkdir(parents=True, exist_ok=True)
    if not archive.exists():
        with urlopen(URL, timeout=120) as response, open(archive.with_suffix(".partial"), "wb") as target:
            shutil.copyfileobj(response, target)
        archive.with_suffix(".partial").rename(archive)
    with tarfile.open(archive) as bundle:
        members = [m for m in bundle.getmembers() if m.isfile()]
        for member in members:
            if not member.name.startswith("data/") or ".." in Path(member.name).parts:
                raise ValueError(f"Unexpected archive member {member.name}")
        bundle.extractall(archive.parent, members=members, filter="data")
    return archive


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--download", action="store_true")
    args = parser.parse_args()
    archive = fetch(args.data_dir) if args.download else args.data_dir / "scifact-release" / "data.tar.gz"
    base = args.data_dir / DIRECTORY
    files = {name: base / name for name in ("corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl")}
    counts = {name: sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
              for name, path in files.items()}
    if counts != {"corpus.jsonl": 5183, "claims_train.jsonl": 809, "claims_dev.jsonl": 300}:
        raise ValueError(f"Unexpected SciFact counts: {counts}")
    corpus = {"name": "allenai/scifact", "format": "scifact-release", "source": URL,
              "license": "claims CC BY 4.0; abstracts ODC-By 1.0 (S2ORC)", "documents": 5183,
              "directory": DIRECTORY, "archive": "data.tar.gz", "archive_sha256": digest(archive),
              "corpus_file": "corpus.jsonl", "documents_sha256": digest(files["corpus.jsonl"])}
    queries = {
        "train": {"name": "scifact/claims-train", "split": "dev", "judgments": "human", "queries": 809,
                  "directory": DIRECTORY, "queries_file": "claims_train.jsonl", "qrels_file": "claims_train.jsonl",
                  "queries_sha256": digest(files["claims_train.jsonl"]),
                  "qrels_sha256": digest(files["claims_train.jsonl"]),
                  "note": "Prompt and parameter selection for the verifier."},
        "dev": {"name": "scifact/claims-dev", "split": "test", "judgments": "human", "queries": 300,
                "directory": DIRECTORY, "queries_file": "claims_dev.jsonl", "qrels_file": "claims_dev.jsonl",
                "queries_sha256": digest(files["claims_dev.jsonl"]), "qrels_sha256": digest(files["claims_dev.jsonl"]),
                "note": "Held out for the verifier (oracle setting). The same claims as BEIR SciFact test, "
                        "which selected the dense encoder: the open setting's retrieval is not held out."}}
    bodies = {"corpus": corpus, **queries}
    for key, relative in MANIFESTS.items():
        path = ROOT / relative
        if path.exists():
            existing, _ = read_manifest(ROOT, relative, "corpus" if key == "corpus" else "query-set")
            if existing != bodies[key]:
                raise ValueError(f"{relative} is pinned to other files: refusing to overwrite")
            continue
        path.write_text(json.dumps(seal("corpus" if key == "corpus" else "query-set", bodies[key]), indent=2) + "\n",
                        encoding="utf-8")
    print(json.dumps({"corpus": corpus["archive_sha256"], "counts": counts}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
