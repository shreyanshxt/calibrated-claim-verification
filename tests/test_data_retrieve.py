import json

from scifact_verify.data import gold_docs, gold_label, load_claims, load_corpus
from scifact_verify.retrieve import BM25Retriever


def _write(tmp_path):
    corpus = [
        {"doc_id": 1, "title": "Aspirin lowers stroke risk", "abstract": ["Aspirin reduced stroke in adults."]},
        {"doc_id": 2, "title": "Statins and cholesterol", "abstract": ["Statins lower LDL cholesterol."]},
        {"doc_id": 3, "title": "Sleep and memory", "abstract": ["Sleep improves memory consolidation."]},
    ]
    claims = [
        {"id": 1, "claim": "Aspirin reduces stroke.", "evidence": {"1": [{"sentences": [0], "label": "SUPPORT"}]}},
        {"id": 2, "claim": "Sleep harms memory.", "evidence": {"3": [{"sentences": [0], "label": "CONTRADICT"}]}},
        {"id": 3, "claim": "Coffee cures cancer.", "evidence": {}},
    ]
    (tmp_path / "corpus.jsonl").write_text("\n".join(json.dumps(d) for d in corpus))
    (tmp_path / "claims_dev.jsonl").write_text("\n".join(json.dumps(c) for c in claims))


def test_labels_and_gold_docs(tmp_path):
    _write(tmp_path)
    claims = load_claims(tmp_path, "dev")
    assert [gold_label(c) for c in claims] == ["SUPPORT", "CONTRADICT", "NEI"]
    assert gold_docs(claims[0]) == {1} and gold_docs(claims[2]) == set()


def test_bm25_finds_matching_abstract(tmp_path):
    _write(tmp_path)
    bm25 = BM25Retriever(load_corpus(tmp_path))
    assert bm25.search("statins cholesterol", k=1)[0][0] == 2
    assert bm25.search("aspirin stroke", k=1)[0][0] == 1
