"""Compare scifact_metrics.py with the official SciFact evaluator on 200 generated prediction sets.

    git clone https://github.com/allenai/scifact && git -C scifact checkout 68b98a56d93e0f9da0d2aab4e6c3294699a0f72e
    pip install pandas && python evaluation/crosscheck_scifact_official.py PATH/TO/scifact

Not part of CI (the official code needs pandas). The recorded outcome is in
docs/verification/research-agent.md.
"""
import json, random, sys, tempfile
from pathlib import Path
sys.path.insert(0, str(Path(sys.argv[1]) / "verisci" / "evaluate"))
sys.path.insert(0, str(Path(__file__).parent))
from lib.data import GoldDataset, PredictedDataset
from lib import metrics as official
from scifact_metrics import scifact_metrics, gold_from_claims

rng = random.Random(20261218)
worst = 0.0
for trial in range(200):
    d = tempfile.mkdtemp()
    docs = [{"doc_id": i, "title": f"t{i}", "abstract": [f"s{j}" for j in range(rng.randint(3, 9))], "structured": False} for i in range(12)]
    claims, preds = [], []
    for cid in range(1, rng.randint(5, 25)):
        cited = rng.sample(range(12), rng.randint(1, 3))
        evidence = {}
        for doc in cited:
            if rng.random() < 0.6:
                n = len(docs[doc]["abstract"]); pool = list(range(n)); rng.shuffle(pool)
                label = rng.choice(["SUPPORT", "CONTRADICT"])
                rats, k = [], 0
                for _ in range(rng.randint(1, 2)):
                    size = rng.randint(1, 2)
                    if k + size <= n:
                        rats.append({"sentences": sorted(pool[k:k+size]), "label": label}); k += size
                if rats: evidence[str(doc)] = rats
        claims.append({"id": cid, "claim": f"c{cid}", "evidence": evidence, "cited_doc_ids": cited})
        p = {}
        for doc in rng.sample(range(12), rng.randint(0, 3)) + [int(x) for x in evidence if rng.random() < 0.7]:
            n = len(docs[doc]["abstract"])
            p[str(doc)] = {"label": rng.choice(["SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO"]),
                           "sentences": rng.sample(range(n), rng.randint(1, min(5, n)))}
        preds.append({"id": cid, "evidence": {k: v for k, v in p.items() if v["label"] != "NOT_ENOUGH_INFO"}})
    open(f"{d}/corpus.jsonl","w").write("".join(json.dumps(x)+"\n" for x in docs))
    open(f"{d}/claims.jsonl","w").write("".join(json.dumps(x)+"\n" for x in claims))
    open(f"{d}/pred.jsonl","w").write("".join(json.dumps(x)+"\n" for x in preds))
    import warnings; warnings.simplefilter("ignore")
    res = official.compute_metrics(PredictedDataset(GoldDataset(f"{d}/corpus.jsonl", f"{d}/claims.jsonl"), f"{d}/pred.jsonl")).to_dict()
    gold = gold_from_claims(claims)
    mine = scifact_metrics(gold, {str(p["id"]): p["evidence"] for p in preds})
    names = {"sentence_selection": "sentence_selection", "sentence_label": "sentence_label",
             "abstract_label_only": "abstract_label_only", "abstract_rationalized": "abstract_rationalized"}
    for k in names:
        for m in ("precision", "recall", "f1"):
            worst = max(worst, abs(res[k][m] - mine[k][m]))
print(json.dumps({"trials": 200, "max_abs_difference": worst, "official_commit": "68b98a56d93e0f9da0d2aab4e6c3294699a0f72e"}))
