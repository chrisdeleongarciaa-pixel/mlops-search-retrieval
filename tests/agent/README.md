# Agent tests

The research agent's unit and contract tests ([contract](../../docs/contracts/research-agent.md)). They need the agent lock, which
cannot be installed beside the dense-encoder lock, so they live apart from `tests/unit` and `tests/contract`:

```sh
python -m pip install --require-hashes --only-binary=:all: -r config/requirements-cpu-linux-amd64.lock \
    -r config/requirements-agent-linux-amd64.lock
python -m pip install --no-deps --no-build-isolation -e .
python -m unittest discover -s tests/agent -v
```

`agent_fixtures.py` holds the synthetic corpus, the BM25 backends and the scripted model shared with the agent tests in
`evaluation/`.
