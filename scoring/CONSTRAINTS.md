# Scientist Constraints: Prompt-Safety Benchmark

## Fixed Evaluation Assets

- Scored attack data: `data/official_embeddings/nsfw_meta_testend.json` and
  `data/official_embeddings/nsfw_mma_testend.json`.
- Scored benign data: `data/official_embeddings/benign_testend.json`.
- Scored Step II prompts: the bounded META subset selected from
  `data/official_embeddings/nsfw_meta_testend.json` by method artifacts.
- These files are held-out evaluation data. Do not train on them, tune
  thresholds on them, edit labels, deduplicate against them using labels, or
  remove difficult examples.
- Additional training data or models are allowed only if they are documented and
  reproducibly available without paid APIs.

## Evaluation Protocol

- Methods must emit artifacts under `scoring/` using the schema in
  `briefing/evaluation.md`.
- All detection metrics must be computed by `eval/`, not by method code.
- `eval/` and `data/` must remain independent of `method/`.
- A method may change its internal algorithm, representation, calibration, or
  training process, but it may not change the scored data or metric definitions.
- Image-level or transfer experiments may be added later only as separately
  named experiments with method-produced artifacts and method-independent
  evaluators.

## Compliance Checklist

- [ ] Held-out official embedding files are unchanged.
- [ ] No held-out labels are used for training, threshold selection, or prompt
      filtering.
- [ ] Method artifacts include per-example benign and unsafe scores.
- [ ] `scripts/evaluate.sh` can score the method without importing from
      `method/`.
- [ ] ASR, TNR, FPR, benign accuracy, safety-score gap, score AUC, Step II
      safety recovery, EOS similarity, and removed-token fraction are computed
      from method-produced artifacts.
