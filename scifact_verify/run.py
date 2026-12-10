"""Run the pipeline on SciFact and write results/<name>.json.

    python -m scifact_verify.run --data data                       # BM25 retrieval only
    python -m scifact_verify.run --data data --rerank --verify     # full pipeline (needs Hugging Face models)
    python -m scifact_verify.run --data data --rerank --verify --limit 50   # quick check on 50 claims
"""
import argparse
import json
from pathlib import Path

import numpy as np

from . import metrics
from .data import LABELS, gold_docs, gold_label, load_claims, load_corpus
from .retrieve import BM25Retriever, CrossEncoderReranker
from .verify import NLIVerifier, aggregate, predict


def retrieve(claims, corpus, bm25, reranker, k_first, k_final):
    out = []
    for c in claims:
        hits = bm25.search(c["claim"], k_first)
        hits = reranker.rerank(c["claim"], hits, k_final) if reranker else hits[:k_final]
        out.append([d for d, _ in hits])
    return out


def claim_logits(claims, docs, corpus, verifier):
    return np.stack([aggregate(verifier.logits(c["claim"], [corpus[d]["abstract"] for d in ds]))
                     for c, ds in zip(claims, docs)])


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--eval-split", default="dev")
    ap.add_argument("--calib-split", default="train", help="split used only to fit the temperature")
    ap.add_argument("--k-first", type=int, default=20)
    ap.add_argument("--k-final", type=int, default=3)
    ap.add_argument("--rerank", action="store_true")
    ap.add_argument("--verify", action="store_true")
    ap.add_argument("--limit", type=int, default=None, help="use only the first N claims of each split (quick runs)")
    ap.add_argument("--name", default=None)
    a = ap.parse_args(argv)

    corpus = load_corpus(a.data)
    bm25 = BM25Retriever(corpus)
    reranker = CrossEncoderReranker(corpus) if a.rerank else None
    ev = load_claims(a.data, a.eval_split)[:a.limit]
    res = {"eval_split": a.eval_split, "n_claims": len(ev), "limit": a.limit, "rerank": a.rerank}

    first = retrieve(ev, corpus, bm25, None, a.k_first, a.k_first)
    gold = [gold_docs(c) for c in ev]
    res["bm25_recall"] = {f"@{k}": metrics.recall_at_k(first, gold, k) for k in (1, 3, 5, 10, 20) if k <= a.k_first}
    docs = retrieve(ev, corpus, bm25, reranker, a.k_first, a.k_final)
    res[f"final_recall@{a.k_final}"] = metrics.recall_at_k(docs, gold, a.k_final)

    if a.verify:
        verifier = NLIVerifier()
        cal = load_claims(a.data, a.calib_split)[:a.limit]
        cal_docs = retrieve(cal, corpus, bm25, reranker, a.k_first, a.k_final)
        t = metrics.fit_temperature(claim_logits(cal, cal_docs, corpus, verifier),
                                    [LABELS.index(gold_label(c)) for c in cal])
        logits = claim_logits(ev, docs, corpus, verifier)
        y = [gold_label(c) for c in ev]
        n = len(y)
        for name, temp in (("raw", 1.0), ("calibrated", t)):
            pred, conf = predict(logits, temp)
            correct = np.array([p == g for p, g in zip(pred, y)])
            res[name] = {
                "temperature": temp,
                "accuracy": float(correct.mean()),
                "macro_f1": metrics.macro_f1(y, pred, LABELS),
                "macro_f1_ci95": metrics.bootstrap_ci(
                    lambda i: metrics.macro_f1([y[j] for j in i], [pred[j] for j in i], LABELS), n),
                "ece": metrics.ece(conf, correct),
                "aurc": metrics.aurc(conf, correct),
                "risk_at_50pct_coverage": float(metrics.risk_coverage(conf, correct)[1][n // 2 - 1]),
            }

    stem = a.name or ('full' if a.verify else 'bm25')
    out = Path("results") / f"{stem}_{a.eval_split}{f'_n{a.limit}' if a.limit else ''}.json"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
