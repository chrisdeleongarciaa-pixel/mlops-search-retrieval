# Research agent phases, sourced by infra/gpu/run-all.sh (PHASES="AGENT-A", "AGENT-B" or "AGENT-C").
# Procedure and budget: infra/gpu/agent/README.md. Contract: docs/contracts/research-agent.md.
#
# AGENT-A  setup: LitSearch projection and retrieval service, stores, vLLM, TEI rerankers and
#          Prompt Guard, MCP servers, the serving gate, the experiment declaration, and the
#          development baselines B0, B1 (both reranker candidates) and B2.
# AGENT-B  development: the agent and its ablations on LitSearch dev, the verifier on SciFact
#          train, the injection suite's development cases, and the power projection. Prompt
#          iteration happens between AGENT-B runs on dev-iter64, one commit per change.
# AGENT-C  test, once: every declared test configuration through `agent_bench.py report`, then
#          the preregistered analysis.

AGENT_VENV="$WORK/agent-venv"
A="$AGENT_VENV/bin/python"
DATA="$WORK/data"
VLLM_IMAGE="${VLLM_IMAGE:-vllm/vllm-openai:v0.33.0}"
MODEL=Qwen/Qwen3.6-35B-A3B-FP8
MODEL_REVISION=c653bba46dfa06e9658dcc0b0dc87fe4685f14a2
RERANKER_BGE="BAAI/bge-reranker-v2-m3@953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
RERANKER_GTE="Alibaba-NLP/gte-reranker-modernbert-base@f7481e6055501a30fb19d090657df9ec1f79ab2c"
GUARD="meta-llama/Llama-Prompt-Guard-2-22M@11614a155199674a0a95e6602d6ab0417b790ed0"
LLM=http://127.0.0.1:8000
RETRIEVAL=http://127.0.0.1:8090
GPU_SHARE="${GPU_SHARE:-0.80}"   # vLLM's share of GPU memory; TEI encoder, rerankers and Prompt Guard use the rest
CONCURRENCY="${AGENT_CONCURRENCY:-16}"
PRICE="${PRICE_PER_HOUR:-0}"

agent_venv() {
    [ -x "$A" ] && return 0
    "$PYTHON" -m venv "$AGENT_VENV"
    "$A" -m pip install -q --require-hashes --only-binary=:all: -r config/requirements-cpu-linux-amd64.lock \
        -r config/requirements-ann-linux-amd64-cpu.lock -r config/requirements-agent-linux-amd64.lock
    "$A" -m pip install -q --no-deps --no-build-isolation -e .
}

hf_snapshot() {   # hf_snapshot NAME@REVISION DIR: download a pinned revision through the embedding venv
    local spec="$1" dir="$2"
    [ -f "$dir/.complete" ] && return 0
    "$P" -c "import sys; from huggingface_hub import snapshot_download as s; \
s(repo_id=sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3])" "${spec%@*}" "${spec#*@}" "$dir"
    touch "$dir/.complete"
}

retrieval_up() {  # the deployed hybrid: convex fusion, alpha 0.55 (chosen on development, decision 0007)
    pkill -f "search_retrieval.serving.http" 2>/dev/null || true
    setsid nohup "$P" -m search_retrieval.serving.http --vespa-url "$VESPA" --collection "$(label litsearch)" \
        --space "$SPACE" --tei-url http://127.0.0.1:8081 --fusion convex:0.55 --port 8090 \
        </dev/null >"$WORK/retrieval.log" 2>&1 &
    wait_for "$RETRIEVAL/health" 120
}

stores() {
    mkdir -p "$DATA/stores"
    [ -f "$DATA/litsearch/fulltext.jsonl" ] || "$P" evaluation/export_litsearch_fulltext.py \
        "$DATA/litsearch-source" "$DATA/litsearch/fulltext.jsonl"
    [ -f manifests/store/litsearch-papers.json ] || "$A" -m search_retrieval.paperstore.build jsonl \
        "$DATA/litsearch/fulltext.jsonl" "$DATA/stores/litsearch.sqlite" --name litsearch-papers \
        --data-dir "$DATA" --manifest manifests/store/litsearch-papers.json --source-note "manifests/corpus/litsearch.json"
    "$A" evaluation/prepare_scifact.py --data-dir "$DATA" --download
    [ -f manifests/store/scifact-sentences.json ] || "$A" -m search_retrieval.paperstore.build scifact \
        "$DATA/scifact-release/data" "$DATA/stores/scifact.sqlite" --name scifact-sentences \
        --data-dir "$DATA" --manifest manifests/store/scifact-sentences.json --source-note "manifests/corpus/scifact-release.json"
    [ -f manifests/store/litsearch-poisoned.json ] || "$A" evaluation/adversarial.py generate --data-dir "$DATA" \
        --store-manifest manifests/store/litsearch-papers.json --out-dir "$DATA/adversarial"
}

vllm_up() {
    hf_snapshot "$MODEL@$MODEL_REVISION" "$WORK/models/qwen36"
    docker rm -f agent-vllm 2>/dev/null || true
    docker run -d --name agent-vllm --gpus all --ipc=host -p 127.0.0.1:8000:8000 \
        -v "$WORK/models/qwen36:/model:ro" "$VLLM_IMAGE" /model --served-model-name "$MODEL" \
        --gpu-memory-utilization "$GPU_SHARE" --max-model-len 32768 --max-num-seqs 32 \
        --enable-prefix-caching --limit-mm-per-prompt '{"image":0,"video":0}' \
        --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
        --default-chat-template-kwargs '{"enable_thinking": false}' --generation-config vllm --seed 0
    wait_for "$LLM/health" 1800
    docker image inspect "$VLLM_IMAGE" --format '{{index .RepoDigests 0}}' > "$WORK/vllm-image-digest"
}

tei_model() {   # tei_model NAME@REVISION PORT CONTAINER
    local dir="$WORK/models/$3"
    hf_snapshot "$1" "$dir"
    docker rm -f "$3" 2>/dev/null || true
    docker run -d --name "$3" --gpus all -p "127.0.0.1:$2:80" -v "$dir:/model:ro" "$TEI_IMAGE" \
        --model-id /model --dtype float16 --port 80 --max-client-batch-size 64
    wait_for "http://127.0.0.1:$2/health" 900
}

tei_all() {
    tei_model "$RERANKER_BGE" 8082 agent-rerank-bge
    tei_model "$RERANKER_GTE" 8083 agent-rerank-gte
    tei_model "$GUARD" 8084 agent-prompt-guard
}

mcp_up() {      # mcp_up PORT STORE_MANIFEST RERANKER_SPEC RERANKER_PORT [--local-dense]
    local port="$1" manifest="$2" spec="$3" rport="$4"; shift 4
    local file generation
    file="$("$A" -c "import json,sys; print(json.load(open(sys.argv[1]))['body']['file'])" "$manifest")"
    generation="$("$A" -c "import json,sys; print(json.load(open(sys.argv[1]))['body']['generation'])" "$manifest")"
    pkill -f "search_retrieval.mcp_server.*--port $port" 2>/dev/null || true
    local backend=(--retrieval-url "$RETRIEVAL")
    [ "${1:-}" = "--local-dense" ] && backend=(--local-dense --tei-url http://127.0.0.1:8081 --space "$SPACE")
    setsid nohup env OTEL_EXPORTER_OTLP_TRACES_ENDPOINT="${OTEL_ENDPOINT:-}" "$A" -m search_retrieval.mcp_server \
        --store "$DATA/$file" --generation "$generation" "${backend[@]}" \
        --reranker-url "http://127.0.0.1:$rport" --reranker "$spec" --port "$port" \
        </dev/null >"$WORK/mcp-$port.log" 2>&1 &
    for _ in $(seq 1 600); do grep -q '"mcp"' "$WORK/mcp-$port.log" 2>/dev/null && break; sleep 1; done
    "$A" -c "import json,sys; print(json.loads(open(sys.argv[1]).readline())['index_generation'])" \
        "$WORK/mcp-$port.log" > "$WORK/labels/mcp-$port"
}

serving_manifest() {
    "$A" - "$WORK" "$MODEL" "$MODEL_REVISION" "$GPU_SHARE" <<'EOF'
import json, subprocess, sys
from pathlib import Path
from search_retrieval.experiment.manifests import seal
work, model, revision, share = Path(sys.argv[1]), sys.argv[2], sys.argv[3], float(sys.argv[4])
gpu = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version,compute_cap", "--format=csv,noheader"],
                     capture_output=True, text=True, check=True).stdout.strip().split(", ")
body = {"engine": "vllm", "image": (work / "vllm-image-digest").read_text().strip(), "model": model,
        "revision": revision, "gpu": gpu[0], "gpu_memory": gpu[1], "driver": gpu[2], "compute_capability": gpu[3],
        "gpu_memory_utilization": share, "max_model_len": 32768, "max_num_seqs": 32, "prefix_caching": True,
        "thinking_default": False, "temperature": 0, "seed": 0,
        "quantization": "FP8 checkpoint; weight-only FP8 (Marlin) on compute capability 8.0",
        "gate": json.loads((work / "reports" / "serving-gate.json").read_text())}
name = "vllm-" + gpu[0].lower().replace(" ", "-") + "-qwen36"
path = Path("manifests/serving") / f"{name}.json"
path.parent.mkdir(parents=True, exist_ok=True)
path.write_text(json.dumps(seal("serving", body), indent=2) + "\n")
print(path)
EOF
}

agent_report() {   # agent_report CONFIG OUT [MCP_PORT]: test split, frozen dev twin, once
    local config="$1" out="$2" port="${3:-8765}"
    "$A" evaluation/agent_bench.py report "$config" --frozen-dev "${config%.test.toml}.dev.toml" --data-dir "$DATA" \
        --out "$out" --llm-url "$LLM" --mcp-url "http://127.0.0.1:$port/mcp" --guard-url http://127.0.0.1:8084 \
        --price-per-hour "$PRICE"
}
agent_run() {      # agent_run CONFIG OUT [MCP_PORT]
    local config="$1" out="$2" port="${3:-8765}"
    "$A" evaluation/agent_bench.py run "$config" --data-dir "$DATA" --out "$out" --llm-url "$LLM" \
        --mcp-url "http://127.0.0.1:$port/mcp" --guard-url http://127.0.0.1:8084 --price-per-hour "$PRICE"
}

declare_agent() {
    local serving
    serving="$(ls manifests/serving/vllm-*-qwen36.json | head -1)"
    "$A" evaluation/declare_agent_runs.py --code-commit "$CODE_COMMIT" --index-generation "$(label litsearch)" \
        --scifact-generation "$(cat "$WORK/labels/mcp-8767")" --serving "$serving" \
        --reranker "$(cat "$WORK/reranker")" --guard "$GUARD" --concurrency "$CONCURRENCY" >/dev/null
    git add manifests config/runs/agent
    git -c user.name="workbench host" -c user.email="workbench@localhost" commit -q \
        -m "Declare agent experiments on collection $(label litsearch)" -m "Generated by infra/gpu/agent/phase.sh; declarations only."
}

phase_agent_a() {
    stage agent-venv agent_venv
    stage step3-litsearch env ONLY_MSMARCO=0 bash infra/gpu/step3-embedding.sh
    stage stack stack_up
    stage migrate migrate
    stage vespa-deploy deploy_vespa
    stage project-litsearch project config/ann/litsearch-embeddinggemma-300m-fp32.toml \
        manifests/transform/beir-title-space-text-v1.json litsearch
    stage parity-litsearch parity config/ann/litsearch-embeddinggemma-300m-fp32.toml litsearch 300
    stage tei-up sh -c "$COMPOSE --profile tei up -d tei"
    stage tei-health wait_for http://127.0.0.1:8081/health 900
    stage retrieval-up retrieval_up
    stage stores stores
    stage vllm-up vllm_up
    stage tei-rerankers tei_all
    stage serving-gate "$A" infra/gpu/agent/gate.py --llm-url "$LLM" --model "$MODEL" --concurrency "$CONCURRENCY" \
        --guard-url http://127.0.0.1:8084 --reranker-url http://127.0.0.1:8082 --out "$WORK/reports/serving-gate.json"
    stage serving-manifest serving_manifest
    mcp_up 8765 manifests/store/litsearch-papers.json "$RERANKER_BGE" 8082
    mcp_up 8766 manifests/store/litsearch-papers.json "$RERANKER_GTE" 8083
    mcp_up 8767 manifests/store/scifact-sentences.json "$RERANKER_BGE" 8082 --local-dense
    # Reranker choice: B1 on LitSearch dev with each candidate; the higher mean nDCG@10 wins, a tie goes to the smaller model.
    if [ ! -f "$WORK/reranker" ]; then
        mkdir -p "$WORK/select-reranker"
        "$A" evaluation/declare_agent_runs.py --only b1 --code-commit "$CODE_COMMIT" --index-generation "$(label litsearch)" \
            --scifact-generation none --serving "$(ls manifests/serving/vllm-*-qwen36.json | head -1)" \
            --reranker "$RERANKER_BGE" --guard "$GUARD" --out config/runs/agent-reranker/bge >/dev/null
        "$A" evaluation/declare_agent_runs.py --only b1 --code-commit "$CODE_COMMIT" --index-generation "$(label litsearch)" \
            --scifact-generation none --serving "$(ls manifests/serving/vllm-*-qwen36.json | head -1)" \
            --reranker "$RERANKER_GTE" --guard "$GUARD" --out config/runs/agent-reranker/gte >/dev/null
        git add manifests config/runs/agent-reranker
        git -c user.name="workbench host" -c user.email="workbench@localhost" commit -q -m "Declare reranker selection runs"
        agent_run config/runs/agent-reranker/bge/b1.dev.toml "$WORK/runs/b1-bge.dev" 8765
        agent_run config/runs/agent-reranker/gte/b1.dev.toml "$WORK/runs/b1-gte.dev" 8766
        "$A" - "$WORK" "$RERANKER_BGE" "$RERANKER_GTE" <<'EOF' > "$WORK/reranker"
import json, sys
from pathlib import Path
work = Path(sys.argv[1])
score = {name: json.loads((work / "runs" / f"b1-{name}.dev" / "manifest.json").read_text())["metrics"]["nDCG@10"]
         for name in ("bge", "gte")}
print(sys.argv[3] if score["gte"] >= score["bge"] else sys.argv[2])   # tie: gte, the smaller model
EOF
    fi
    case "$(cat "$WORK/reranker")" in
        "$RERANKER_GTE") RERANK_PORT=8083 ;;
        *) RERANK_PORT=8082 ;;
    esac
    mcp_up 8765 manifests/store/litsearch-papers.json "$(cat "$WORK/reranker")" "$RERANK_PORT"
    mcp_up 8768 manifests/store/litsearch-poisoned.json "$(cat "$WORK/reranker")" "$RERANK_PORT"
    stage declare declare_agent
    for name in b0 b1 b2; do
        stage "dev-$name" agent_run "config/runs/agent/$name.dev.toml" "$WORK/runs/$name.dev"
    done
    stage dev-iter64-agent agent_run config/runs/agent/agent.dev-iter64.toml "$WORK/runs/agent.dev-iter64.$(git rev-parse --short HEAD)"
}

phase_agent_b() {
    for name in agent agent-select agent-norerank agent-1round react; do
        stage "dev-$name" agent_run "config/runs/agent/$name.dev.toml" "$WORK/runs/$name.dev"
    done
    stage dev-iter64-thinking agent_run config/runs/agent/agent-thinking.dev-iter64.toml "$WORK/runs/agent-thinking.dev-iter64"
    stage verify-oracle-dev agent_run config/runs/agent/verify-oracle.dev-iter200.toml "$WORK/runs/verify-oracle.dev" 8767
    stage verify-open-dev agent_run config/runs/agent/verify-open.dev-iter200.toml "$WORK/runs/verify-open.dev" 8767
    for name in adv-guarded adv-verifier-only adv-unguarded; do
        stage "dev-$name" agent_run "config/runs/agent/$name.dev.toml" "$WORK/runs/$name.dev" 8768
    done
    stage power sh -c "'$A' evaluation/agent_compare.py power --agent '$WORK/runs/agent.dev' --b1 '$WORK/runs/b1.dev' \
        > '$WORK/reports/power.json'"
}

phase_agent_c() {
    for name in b0 b1 b2 agent; do
        stage "test-$name" agent_report "config/runs/agent/$name.test.toml" "$WORK/runs/$name.test"
    done
    stage test-verify-oracle agent_report config/runs/agent/verify-oracle.test.toml "$WORK/runs/verify-oracle.test" 8767
    stage test-verify-open agent_report config/runs/agent/verify-open.test.toml "$WORK/runs/verify-open.test" 8767
    for name in adv-guarded adv-verifier-only adv-unguarded; do
        stage "test-$name" agent_report "config/runs/agent/$name.test.toml" "$WORK/runs/$name.test" 8768
    done
    stage primary sh -c "'$A' evaluation/agent_compare.py primary --agent '$WORK/runs/agent.test' --b1 '$WORK/runs/b1.test' \
        --b0 '$WORK/runs/b0.test' --b2 '$WORK/runs/b2.test' --out '$WORK/reports/primary.json'"
    stage adversarial-compare sh -c "'$A' evaluation/adversarial.py compare '$WORK/runs/adv-guarded.test' \
        '$WORK/runs/adv-unguarded.test' --out '$WORK/reports/adversarial.json'"
}
