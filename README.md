# When Should a Claim Checker Abstain? Calibrated Evidence Retrieval for Biomedical Claim Verification

Automated fact-checking of scientific claims is only useful if it knows when it is wrong. This project builds a retrieve, re-rank and verify pipeline on **SciFact** ([Wadden et al., 2020](https://aclanthology.org/2020.emnlp-main.609/)) and studies a question that most leaderboards skip: **does the verifier's confidence tell us which verdicts to trust?**

## Research questions

1. **Retrieval:** how much evidence does a lexical first stage miss, and how much does a cross-encoder re-ranker recover?
2. **Calibration:** is a zero-shot NLI verifier's confidence calibrated on biomedical claims, and does temperature scaling fitted on a separate split fix it?
3. **Selective prediction:** if the system abstains on its least-confident claims, how fast does the error rate fall (risk-coverage)?

## Pipeline

```
claim ──► BM25 (top 20 abstracts) ──► cross-encoder re-rank (top 3) ──► NLI verifier per abstract
                                                                           │
                         SUPPORT / CONTRADICT / NEI + confidence  ◄── aggregate (strongest evidence wins)
                                                                           │
                                             temperature scaling (fit on train only) ──► abstain below threshold
```

| Stage | Default model |
| --- | --- |
| First-stage retrieval | BM25 over title + abstract ([`retrieve.py`](scifact_verify/retrieve.py)) |
| Re-ranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| Verification | `cross-encoder/nli-deberta-v3-base`, zero-shot ([`verify.py`](scifact_verify/verify.py)) |

## Evaluation protocol

- **Splits:** results are reported on the SciFact **dev** split (300 claims: 124 SUPPORT, 64 CONTRADICT, 112 NEI). The test split has no public labels.
- **No leakage:** the verifier is zero-shot. The calibration temperature is fitted on the **train** split only and never on the split it is reported on.
- **Metrics** ([`metrics.py`](scifact_verify/metrics.py)): recall@k for retrieval; accuracy and macro-F1 with 95% claim-level bootstrap CIs; expected calibration error (ECE); area under the risk-coverage curve (AURC); error rate at 50% coverage.
- **Labels:** claim-level label is the majority label over annotated evidence sets, NEI when none exists.

## Results

### Retrieval (BM25, SciFact dev, 188 claims with gold evidence)

| recall@1 | recall@3 | recall@5 | recall@10 | recall@20 |
| --- | --- | --- | --- | --- |
| 0.676 | 0.809 | 0.856 | 0.904 | 0.926 |

recall@k is the fraction of claims for which all gold abstracts are in the top k. Source: [`results/bm25_dev.json`](results/bm25_dev.json).

### Verification, calibration and abstention

Not yet run. These need the Hugging Face models above and a GPU. Reproduce them with the command below; the results file records raw and temperature-scaled numbers side by side.

## Reproduce

```bash
pip install -r requirements.txt
./scripts/download_data.sh                                 # SciFact release into ./data
python -m scifact_verify.run --data data                   # BM25 retrieval only (CPU, ~10 s)
python -m scifact_verify.run --data data --rerank --verify # full pipeline (GPU recommended)
python -m scifact_verify.run --data data --rerank --verify --limit 50  # quick run on 50 claims per split
python -m pytest -q                                        # unit tests, no downloads needed
```

## Limitations

- Claim-level labels collapse sentence-level rationales; this does not reproduce SciFact's official abstract-level and sentence-level metrics.
- The NLI verifier is not trained on biomedical text, so domain shift is part of what calibration has to absorb.
- 300 dev claims give wide confidence intervals; differences smaller than the CI should not be read as improvements.

## Repository history

This repository started as **DosOs**, a team hackathon project on narrative consistency. That work is kept in [`archive/hackathon_dosos`](archive/hackathon_dosos/).
