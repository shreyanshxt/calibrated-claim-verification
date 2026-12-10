"""Retrieval, classification, calibration and selective-prediction metrics."""
import numpy as np

from .verify import softmax


def recall_at_k(retrieved, gold, k):
    """Fraction of claims whose gold docs are all in the top-k (claims without gold docs are skipped)."""
    hits = [gold_ids <= set(r[:k]) for r, gold_ids in zip(retrieved, gold) if gold_ids]
    return float(np.mean(hits)) if hits else float("nan")


def macro_f1(y_true, y_pred, labels):
    f1s = []
    for c in labels:
        tp = sum(t == c and p == c for t, p in zip(y_true, y_pred))
        fp = sum(t != c and p == c for t, p in zip(y_true, y_pred))
        fn = sum(t == c and p != c for t, p in zip(y_true, y_pred))
        f1s.append(2 * tp / (2 * tp + fp + fn) if tp else 0.0)
    return float(np.mean(f1s))


def ece(conf, correct, bins=10):
    """Expected calibration error with equal-width confidence bins."""
    conf, correct = np.asarray(conf, float), np.asarray(correct, float)
    edges = np.linspace(0, 1, bins + 1)
    total = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        m = (conf > lo) & (conf <= hi)
        if m.any():
            total += m.mean() * abs(conf[m].mean() - correct[m].mean())
    return float(total)


def fit_temperature(logits, y_idx, grid=np.linspace(0.25, 5, 96)):
    """Temperature that minimises NLL. Fit on a split you do not report on."""
    logits, y_idx = np.asarray(logits, float), np.asarray(y_idx)
    nll = [-np.log(softmax(logits, t)[np.arange(len(y_idx)), y_idx] + 1e-12).mean() for t in grid]
    return float(grid[int(np.argmin(nll))])


def risk_coverage(conf, correct):
    """Risk (error rate) of the most confident fraction of claims, at every coverage level."""
    order = np.argsort(-np.asarray(conf, float))
    err = 1 - np.asarray(correct, float)[order]
    n = np.arange(1, len(err) + 1)
    return n / len(err), np.cumsum(err) / n


def aurc(conf, correct):
    """Area under the risk-coverage curve (lower is better)."""
    _, risk = risk_coverage(conf, correct)
    return float(risk.mean())


def bootstrap_ci(values_fn, n_items, n_boot=1000, seed=0):
    """95% percentile CI of values_fn(idx) over claim-level bootstrap resamples."""
    rng = np.random.default_rng(seed)
    stats = [values_fn(rng.integers(0, n_items, n_items)) for _ in range(n_boot)]
    return float(np.percentile(stats, 2.5)), float(np.percentile(stats, 97.5))
