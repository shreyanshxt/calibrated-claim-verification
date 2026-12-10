import numpy as np

from scifact_verify import metrics
from scifact_verify.verify import aggregate, predict, softmax


def test_recall_at_k_skips_claims_without_evidence():
    retrieved = [[1, 2, 3], [4, 5, 6], [7, 8, 9]]
    gold = [{2}, {9}, set()]
    assert metrics.recall_at_k(retrieved, gold, 2) == 0.5


def test_macro_f1_perfect_and_wrong():
    labels = ("A", "B")
    assert metrics.macro_f1(["A", "B"], ["A", "B"], labels) == 1.0
    assert metrics.macro_f1(["A", "B"], ["B", "A"], labels) == 0.0


def test_ece_zero_when_confidence_matches_accuracy():
    conf = [0.75] * 4
    correct = [1, 1, 1, 0]
    assert abs(metrics.ece(conf, correct)) < 1e-9


def test_temperature_cools_overconfident_logits():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 3, 300)
    logits = rng.normal(size=(300, 3))
    logits[np.arange(300), y] += 1.0
    logits *= 8  # overconfident
    assert metrics.fit_temperature(logits, y) > 2


def test_risk_coverage_puts_confident_errors_first():
    cov, risk = metrics.risk_coverage([0.9, 0.8, 0.1], [0, 1, 1])
    assert risk[0] == 1.0 and abs(risk[-1] - 1 / 3) < 1e-9
    assert metrics.aurc([0.9, 0.1], [1, 0]) < metrics.aurc([0.9, 0.1], [0, 1])


def test_aggregate_picks_strongest_evidence_and_defaults_to_nei():
    logits = [[0.0, 0.0, 3.0], [4.0, 0.0, 0.0]]
    assert predict(aggregate(logits)[None])[0] == ["SUPPORT"]
    assert predict(aggregate([])[None])[0] == ["NEI"]
    assert np.allclose(softmax([[1.0, 1.0]]), 0.5)
