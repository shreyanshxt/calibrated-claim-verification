"""Claim verification with an NLI model, aggregated over retrieved abstracts."""
import numpy as np

from .data import LABELS


class NLIVerifier:
    """Maps NLI entailment/contradiction/neutral to SUPPORT/CONTRADICT/NEI.

    Returns raw logits so calibration can be fitted separately on a held-out split.
    """

    def __init__(self, model="cross-encoder/nli-deberta-v3-base"):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(model)
        # this model's output order is contradiction, entailment, neutral
        self.order = [1, 0, 2]  # -> SUPPORT, CONTRADICT, NEI

    def logits(self, claim, abstracts):
        """One row of 3 logits per abstract."""
        raw = np.asarray(self.model.predict([(" ".join(a), claim) for a in abstracts]))
        return raw.reshape(len(abstracts), 3)[:, self.order]


def aggregate(doc_logits):
    """Claim-level logits: the abstract with the strongest non-NEI evidence decides.

    With no abstracts the claim is NEI with certainty.
    """
    if len(doc_logits) == 0:
        return np.array([-1e4, -1e4, 0.0])
    doc_logits = np.asarray(doc_logits)
    p = softmax(doc_logits)
    best = int(np.argmax(p[:, :2].max(axis=1)))
    return doc_logits[best]


def softmax(z, t=1.0):
    z = np.asarray(z, dtype=float) / t
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def predict(logits, t=1.0):
    p = softmax(logits, t)
    return [LABELS[i] for i in p.argmax(-1)], p.max(-1)
