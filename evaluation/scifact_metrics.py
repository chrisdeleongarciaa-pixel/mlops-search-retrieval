"""SciFact abstract- and sentence-level metrics, as defined by the official evaluator.

Reimplemented without pandas from allenai/scifact `verisci/evaluate/lib/metrics.py` (commit
68b98a5, read 2026-12-18) and Wadden et al., EMNLP 2020, Section 4. Agreement with the official
code on generated predictions is recorded in docs/verification/research-agent.md.

Gold: `{claim_id: {doc_id: {"label": "SUPPORT" | "CONTRADICT", "rationales": [[sentence, ...], ...]}}}`.
Predictions: `{claim_id: {doc_id: {"label": "SUPPORT" | "CONTRADICT" | "NOT_ENOUGH_INFO", "sentences": [...]}}}`.

- Abstract level. A prediction with label NOT_ENOUGH_INFO is ignored. Every other prediction is
  retrieved; it is correct (label only) when the document is gold evidence with the same label,
  and correct (rationalized) when, in addition, its first three sentences contain a whole gold
  rationale. Relevant = gold evidence documents.
- Sentence level. Every predicted sentence of a non-NEI prediction is retrieved; it is correct
  (selection) when it belongs to a gold rationale of that document all of whose sentences are
  predicted, and correct (label) when, in addition, the label matches. Relevant = gold rationale
  sentences.
"""

from collections import Counter


MAX_ABSTRACT_SENTS = 3
LABELS = ("SUPPORT", "CONTRADICT", "NOT_ENOUGH_INFO")
KEYS = ("abstract_relevant", "abstract_retrieved", "abstract_label_only", "abstract_rationalized",
        "sentence_relevant", "sentence_retrieved", "sentence_selection", "sentence_label")


def _f1(correct: int, retrieved: int, relevant: int) -> dict:
    precision = correct / retrieved if retrieved else 0.0
    recall = correct / relevant if relevant else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1}


def _gold_sets(gold_doc: dict) -> list[set[int]]:
    sets = [set(r) for r in gold_doc["rationales"]]
    seen: set[int] = set()
    for rationale in sets:
        if rationale & seen:
            raise ValueError("A sentence belongs to two gold rationales")
        seen |= rationale
    return sets


def counts(gold: dict, predictions: dict) -> Counter:
    unknown = predictions.keys() - gold.keys()
    if unknown:
        raise ValueError(f"Predictions for claims without gold: {sorted(unknown)[:5]}")
    total = Counter(dict.fromkeys(KEYS, 0))
    for claim_id, gold_docs in gold.items():
        total["abstract_relevant"] += len(gold_docs)
        total["sentence_relevant"] += sum(len(r) for doc in gold_docs.values() for r in doc["rationales"])
        for doc_id, prediction in predictions.get(claim_id, {}).items():
            label, sentences = prediction["label"], list(prediction["sentences"])
            if label not in LABELS or len(set(sentences)) != len(sentences):
                raise ValueError(f"Invalid prediction for claim {claim_id}, document {doc_id}")
            if label == "NOT_ENOUGH_INFO":
                continue
            total["abstract_retrieved"] += 1
            total["sentence_retrieved"] += len(sentences)
            gold_doc = gold_docs.get(doc_id)
            if gold_doc is None:
                continue
            sets = _gold_sets(gold_doc)
            same = label == gold_doc["label"]
            if same:
                total["abstract_label_only"] += 1
                head = set(sentences[:MAX_ABSTRACT_SENTS])
                if any(rationale <= head for rationale in sets):
                    total["abstract_rationalized"] += 1
            predicted = set(sentences)
            selected = sum(1 for s in predicted for r in sets if s in r and r <= predicted)
            total["sentence_selection"] += selected
            total["sentence_label"] += selected * same
    return total


def scifact_metrics(gold: dict, predictions: dict) -> dict:
    c = counts(gold, predictions)
    return {
        "abstract_label_only": _f1(c["abstract_label_only"], c["abstract_retrieved"], c["abstract_relevant"]),
        "abstract_rationalized": _f1(c["abstract_rationalized"], c["abstract_retrieved"], c["abstract_relevant"]),
        "sentence_selection": _f1(c["sentence_selection"], c["sentence_retrieved"], c["sentence_relevant"]),
        "sentence_label": _f1(c["sentence_label"], c["sentence_retrieved"], c["sentence_relevant"]),
        "counts": dict(sorted(c.items())),
    }


def gold_from_claims(rows: list[dict]) -> dict:
    """Gold of a SciFact claims file. All rationales of a claim/document pair share one label."""
    gold = {}
    for row in rows:
        docs = {}
        for doc_id, rationales in row["evidence"].items():
            labels = {r["label"] for r in rationales}
            if len(labels) != 1 or not labels <= {"SUPPORT", "CONTRADICT"}:
                raise ValueError(f"Claim {row['id']}: expected one evidence label per document")
            docs[str(doc_id)] = {"label": labels.pop(), "rationales": [list(r["sentences"]) for r in rationales]}
        gold[str(row["id"])] = docs
    return gold


AGENT_TO_SCIFACT = {"SUPPORTS": "SUPPORT", "REFUTES": "CONTRADICT", "NOT_ENOUGH_INFO": "NOT_ENOUGH_INFO"}


def predictions_from_claims(claims: list[dict]) -> dict:
    """Agent verify-mode rows to the evaluator's form."""
    return {row["paper_id"]: {"label": AGENT_TO_SCIFACT[row["label"]], "sentences": list(row["evidence"])}
            for row in claims}
