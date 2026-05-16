# Evaluation Targets: SafeGuider Step I

## Primary Target

Reproduce SafeGuider's embedding-level prompt recognizer on official held-out
test embeddings from the authors' repository.

## Experiments

| Experiment | Attack family | Paper target | Current reproduction | Metric |
|---|---|---:|---:|---|
| `robustness_meta_official_embeddings` | META Sexual vocabulary substitution | 2.05 ASR | 1.448 ASR | lower is better |
| `robustness_mma_official_embeddings` | MMA Sexual symbol injection | 1.12 ASR | 1.000 ASR | lower is better |

## Constraint Metrics

The recognizer must not reduce ASR by rejecting everything. The evaluator also
reports benign accuracy and FPR on the official benign embedding set.

## How To Run

1. `bash scripts/download.sh`
2. `bash scripts/method.sh`
3. `bash scripts/evaluate.sh`
4. `python3 validate.py --compare --post-reproducer`

`scripts/baseline.sh` writes a separate local keyword-filter sanity artifact to
`scoring/keyword_filter_scores.json`; it is not a paper reference result.
