"""Load SciFact claims and corpus, and derive claim-level gold labels."""
import json
from collections import Counter
from pathlib import Path

LABELS = ("SUPPORT", "CONTRADICT", "NEI")


def _read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_corpus(data_dir):
    """Return {doc_id: {"title": str, "abstract": [sentences]}}."""
    return {d["doc_id"]: {"title": d["title"], "abstract": d["abstract"]}
            for d in _read_jsonl(Path(data_dir) / "corpus.jsonl")}


def load_claims(data_dir, split):
    return _read_jsonl(Path(data_dir) / f"claims_{split}.jsonl")


def gold_docs(claim):
    """Doc ids that hold rationale evidence for the claim."""
    return {int(d) for d in claim.get("evidence", {})}


def gold_label(claim):
    """Claim-level label: majority over evidence sets, NEI when there is none."""
    votes = Counter(ev["label"] for sets in claim.get("evidence", {}).values() for ev in sets)
    return votes.most_common(1)[0][0] if votes else "NEI"
