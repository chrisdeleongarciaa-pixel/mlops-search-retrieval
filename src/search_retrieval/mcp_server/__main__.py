"""Serve scisearch-mcp over Streamable HTTP.

    python -m search_retrieval.mcp_server --store DATA/stores/litsearch.sqlite --generation SHA \
        --retrieval-url http://127.0.0.1:8090 [--reranker-url http://127.0.0.1:8082 --reranker NAME] \
        [--host 127.0.0.1 --port 8765]

    # SciFact (no Vespa projection): exact dense search over the store, encoded once by TEI.
    python -m search_retrieval.mcp_server --store DATA/stores/scifact.sqlite --generation SHA \
        --local-dense --tei-url http://127.0.0.1:8081 --space manifests/space/embeddinggemma-300m-fp32.json

The MCP endpoint is http://HOST:PORT/mcp. Every tool is read-only.
"""

import argparse
import json
from pathlib import Path

from search_retrieval.agent.telemetry import configure
from search_retrieval.mcp_server.backends import HttpRetrieval, LocalDense, TeiReranker
from search_retrieval.mcp_server.server import Catalog, create_server
from search_retrieval.paperstore.store import PaperStore, representation


def encode_store(store: PaperStore, tei_url: str, space: dict, batch: int = 64):
    """Document vectors through TEI with the space's document template, in store order."""
    import numpy as np

    from search_retrieval.adapters.space_encoder import render
    from urllib.request import Request, urlopen

    ids = list(store.iter_ids())
    rows = []
    for start in range(0, len(ids), batch):
        texts = []
        for paper_id in ids[start:start + batch]:
            paper = store.paper(paper_id)
            texts.append(render(space["doc_template"], paper.title, paper.abstract))
        request = Request(tei_url.rstrip("/") + "/embed", json.dumps({"inputs": texts, "normalize": True,
                                                                        "truncate": True}).encode(),
                          {"Content-Type": "application/json"}, method="POST")
        with urlopen(request, timeout=120) as response:
            rows.extend(json.loads(response.read()))
    return ids, np.asarray(rows, dtype=np.float32)


def build_catalog(args) -> Catalog:
    store = PaperStore(args.store, expected_generation=args.generation)
    if args.local_dense:
        from search_retrieval.adapters.tei import TeiEncoder, TeiSpace
        from search_retrieval.experiment.manifests import parse_manifest

        space, _ = parse_manifest(Path(args.space).read_bytes(), "space")
        ids, vectors = encode_store(store, args.tei_url, space)
        backend = LocalDense(ids, vectors, TeiEncoder(args.tei_url, TeiSpace.from_body(space)),
                             label=f"{store.name}:{store.generation[:12]}:{Path(args.space).name}")
    else:
        backend = HttpRetrieval(args.retrieval_url)
    reranker = TeiReranker(args.reranker_url, args.reranker) if args.reranker_url else None
    return Catalog(store, backend, reranker)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--store", type=Path, required=True)
    parser.add_argument("--generation", required=True, help="expected store generation")
    parser.add_argument("--retrieval-url")
    parser.add_argument("--local-dense", action="store_true")
    parser.add_argument("--tei-url")
    parser.add_argument("--space")
    parser.add_argument("--reranker-url")
    parser.add_argument("--reranker", default="")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    if bool(args.retrieval_url) == args.local_dense:
        parser.error("Choose --retrieval-url or --local-dense")
    if args.local_dense and not (args.tei_url and args.space):
        parser.error("--local-dense needs --tei-url and --space")
    if args.reranker_url and not args.reranker:
        parser.error("--reranker-url needs --reranker NAME@REVISION")
    configure("scisearch-mcp")
    catalog = build_catalog(args)
    server = create_server(catalog)
    print(json.dumps({"mcp": f"http://{args.host}:{args.port}/mcp", "index_generation": catalog.backend.generation,
                      "store_generation": catalog.store.generation, "reranker": args.reranker or None}), flush=True)
    import uvicorn

    uvicorn.run(server.streamable_http_app(), host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
