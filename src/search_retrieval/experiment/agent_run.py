"""Configuration and identity of an agent run: the agent counterpart of `run_config.py`.

An agent run is one TOML file. Its RunKey is the sealed digest of every key that can change a
result: suite, system, setting, query set and subset, corpus, store, runtime, model and serving
manifests, index generation, reranker, injection classifier, the whole `[agent]` table, the
prompt digests and the code commit. `[run].id` and `[run].concurrency` are labels.

The frozen digest drops the query set and subset: a test report must agree with its frozen
development configuration on everything else (`provenance.authorize_split`).
"""

from dataclasses import dataclass
from pathlib import Path
import re
import tomllib

from search_retrieval.agent.graph import AgentConfig
from search_retrieval.agent.prompts import digests as prompt_digests
from search_retrieval.contracts.canonical import sealed_digest
from search_retrieval.experiment.manifests import ManifestError, read_manifest
from search_retrieval.experiment.run_config import PLACEHOLDER, RUN_ID, ConfigError


SUITES = {"litsearch-find": ("b0", "b1", "b2", "agent", "react"), "scifact-verify": ("agent",),
          "adversarial": ("agent",)}
SECTIONS = {
    "run": ({"id": str, "suite": str, "system": str, "code_commit": str, "query_set": str},
            {"subset": int, "setting": str, "concurrency": int, "guardrails": bool}),
    "data": ({"corpus": str, "store": str, "runtime": str}, {}),
    "model": ({"name": str, "revision": str, "serving": str}, {}),
    "retrieval": ({"index_generation": str}, {"reranker": str, "guard": str}),
    "agent": ({}, {name: object for name in AgentConfig.__dataclass_fields__}),
}
LABELS = ("id", "concurrency")


def _check(section: str, table: dict) -> None:
    required, optional = SECTIONS[section]
    unknown = set(table) - set(required) - set(optional)
    missing = set(required) - set(table)
    if unknown or missing:
        raise ConfigError(f"[{section}] unknown {sorted(unknown)}, missing {sorted(missing)}")
    for name, value in table.items():
        expected = {**required, **optional}[name]
        if expected is not object and type(value) is not expected:
            raise ConfigError(f"[{section}].{name} must be {expected.__name__}")


def _placeholders(value, path="$"):
    if isinstance(value, str) and PLACEHOLDER.search(value):
        raise ConfigError(f"Unfilled placeholder at {path}: {value}")
    if isinstance(value, dict):
        for key, item in value.items():
            _placeholders(item, f"{path}.{key}")
    if isinstance(value, list):
        for index, item in enumerate(value):
            _placeholders(item, f"{path}[{index}]")


def agent_config(table: dict) -> AgentConfig:
    values = dict(table)
    if "thinking" in values:
        values["thinking"] = tuple(values["thinking"])
    if "max_output_tokens" in values:
        values["max_output_tokens"] = {**AgentConfig().max_output_tokens, **values["max_output_tokens"]}
    try:
        return AgentConfig(**values)
    except (TypeError, ValueError) as error:
        raise ConfigError(f"[agent]: {error}") from error


@dataclass(frozen=True)
class AgentRun:
    path: str
    config: dict
    agent: AgentConfig
    query_set: dict
    query_set_digest: str
    corpus: dict
    store: dict
    runtime: dict
    serving: dict
    digests: dict
    run_key: str
    frozen_digest: str

    @property
    def split(self) -> str:
        return self.query_set["split"]

    @property
    def suite(self) -> str:
        return self.config["run"]["suite"]

    @property
    def system(self) -> str:
        return self.config["run"]["system"]

    @property
    def run(self):  # provenance.verify_provenance reads run.code_commit
        return self

    @property
    def code_commit(self) -> str:
        return self.config["run"]["code_commit"]


def load(root: Path, relative: str) -> AgentRun:
    path = Path(root) / relative
    try:
        config = tomllib.loads(path.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise ConfigError(f"Unreadable configuration {relative}: {error}") from error
    if set(config) != set(SECTIONS):
        raise ConfigError(f"Sections must be exactly {sorted(SECTIONS)}")
    for section, table in config.items():
        _check(section, table)
    _placeholders(config)
    run = config["run"]
    if not RUN_ID.fullmatch(run["id"]) or len(run["code_commit"]) != 40:
        raise ConfigError("Invalid run ID or code commit")
    if run["system"] not in SUITES.get(run["suite"], ()):
        raise ConfigError(f"System {run['system']!r} is not part of suite {run['suite']!r}")
    if (run.get("setting") or "") not in (("oracle", "open") if run["suite"] == "scifact-verify" else ("",)):
        raise ConfigError("scifact-verify needs setting = oracle or open; other suites take none")
    if run.get("subset", 0) < 0 or run.get("concurrency", 1) < 1:
        raise ConfigError("subset must be ≥ 0 and concurrency ≥ 1")
    if not re.fullmatch(r"[0-9a-f]{40}", config["model"]["revision"]):
        raise ConfigError("Model revision must be a full 40-hex commit ID")
    agent = agent_config(config["agent"])
    try:
        query_set, query_set_digest = read_manifest(root, run["query_set"], "query-set")
        corpus, corpus_digest = read_manifest(root, config["data"]["corpus"], "corpus")
        store, store_digest = read_manifest(root, config["data"]["store"], "store")
        runtime, runtime_digest = read_manifest(root, config["data"]["runtime"], "runtime")
        serving, serving_digest = read_manifest(root, config["model"]["serving"], "serving")
    except ManifestError as error:
        raise ConfigError(str(error)) from error
    if run.get("subset", 0) and query_set["split"] != "dev":
        raise ConfigError("Only development query sets are subsampled")
    digests = {"query_set": query_set_digest, "corpus": corpus_digest, "store": store_digest,
               "runtime": runtime_digest, "serving": serving_digest, "prompts": prompt_digests()}
    body = {"config": {section: ({k: v for k, v in table.items() if k not in LABELS} if section == "run" else table)
                       for section, table in config.items()},
            "agent": agent.body(), "digests": digests}
    run_key = sealed_digest("agent-run", body)
    frozen = {**body, "config": {**body["config"], "run": {k: v for k, v in body["config"]["run"].items()
                                                         if k not in ("query_set", "subset")}},
              "digests": {k: v for k, v in digests.items() if k != "query_set"}}
    return AgentRun(str(relative), config, agent, query_set, query_set_digest, corpus, store, runtime, serving,
                    digests, run_key, sealed_digest("agent-frozen", frozen))
