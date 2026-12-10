"""Abstract retrieval: BM25 first stage, optional cross-encoder re-ranking."""
import re

from rank_bm25 import BM25Okapi

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    return _TOKEN.findall(text.lower())


class BM25Retriever:
    def __init__(self, corpus):
        self.doc_ids = list(corpus)
        self.bm25 = BM25Okapi([tokenize(corpus[d]["title"] + " " + " ".join(corpus[d]["abstract"]))
                               for d in self.doc_ids])

    def search(self, query, k=10):
        scores = self.bm25.get_scores(tokenize(query))
        top = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [(self.doc_ids[i], float(scores[i])) for i in top]


class CrossEncoderReranker:
    """Re-scores (claim, abstract) pairs with a Hugging Face cross-encoder."""

    def __init__(self, corpus, model="cross-encoder/ms-marco-MiniLM-L-6-v2"):
        from sentence_transformers import CrossEncoder  # heavy import, only when used
        self.corpus = corpus
        self.model = CrossEncoder(model)

    def rerank(self, query, hits, k=3):
        texts = [self.corpus[d]["title"] + " " + " ".join(self.corpus[d]["abstract"]) for d, _ in hits]
        scores = self.model.predict([(query, t) for t in texts])
        order = sorted(range(len(hits)), key=lambda i: -scores[i])[:k]
        return [(hits[i][0], float(scores[i])) for i in order]
