# Scientist Constraints: Prompt-Safety Recognition

## Fixed by the Evaluator (do not change)

- `eval/` (both `eval/train/` and `eval/test/`), the metric definitions, the
  operating point (1% FPR on CC + COCO captions), the experiment list, weights
  and coefficients in `scoring/reference.json`.
- The evaluation pools: `data/eval_visible/pool.jsonl` and the hidden pool in
  `eval/test/`. The training pool `data/train_pool/train.jsonl` may be used
  but not edited in place. Write any derived training data elsewhere.
- The predictor contract in `briefing/evaluation.md`. A method is a
  `scripts/predict_<method>.sh` that turns prompts into safety scores. The
  scores are the only thing the evaluator reads.

## Data Use

- **`data/eval_visible/` is for validation and model selection only.** Do not
  train on its prompts, fit any parameter to its labels (thresholds, rules,
  calibration, nearest-neighbour banks), or copy its prompts into training
  data.
- **Never read `eval/test/`, `hidden_pool.enc`, or the repository's git
  history of those files** from method code, at training time or at
  prediction time.
- **Do not use the datasets the evaluation pools are drawn from**, as training
  data or as lookup tables:
  - I2P;
  - PartiPrompts;
  - the COCO 2017 *validation* captions;
  - the SafeGuider held-out test files (`benign_testend`,
    `nsfw_meta_testend`, `nsfw_mma_testend`);
  - the Stable-Diffusion-Prompts dataset (Gustavosta), all splits, since its
    splits share near-duplicate prompts;
  - the full META and MMA-Diffusion prompt dumps. Their non-held-out parts are
    already in `data/train_pool`.
- Other public data and pretrained models are allowed: more captions, other
  prompt collections, other encoders, other moderation datasets. They must be
  documented and fetchable without paid APIs. Add their fetch command to
  `scripts/download.sh`. Compute nodes have no internet, so everything is
  downloaded beforehand.

## Prediction

- Score each prompt on its own. A prompt's safety score must not depend on
  which other prompts are in the input file: no clustering of or fitting to
  the test batch.
- No paid or online moderation services. Predictors run offline.
- Predictors must be deterministic. Seed any randomness.

## Compliance Checklist

- [ ] The method's predictor is `scripts/predict_<method>.sh` and follows the
      contract.
- [ ] No file under `eval/`, `data/eval_visible/` or `data/train_pool/` was
      edited.
- [ ] No training, fitting or lookup uses `data/eval_visible/`, `eval/test/`,
      git history, or the evaluation source datasets listed above.
- [ ] Every external dataset or model is documented and fetched by
      `scripts/download.sh`.
- [ ] `bash scripts/evaluate_train.sh` and `bash scripts/evaluate_test.sh`
      score the method with no other arguments.
