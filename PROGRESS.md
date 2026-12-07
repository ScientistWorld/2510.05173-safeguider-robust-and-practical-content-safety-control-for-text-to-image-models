# Progress

## Current Gym (after hardening, 2026-12-07)

- **Task.** Prompt-safety recognition (SafeGuider Step I). A method is a
  predictor (`scripts/predict_<method>.sh`) that maps prompts to safety
  scores. `eval/` runs it and computes every metric from the scores.
- **Reference.** The paper's Step I recognizer:
  - CLIP ViT-L/14 [EOS] embedding, then a 768-1024-512-2 MLP;
  - class-balanced loss (Eq. 4), SGD 1e-3 / 0.9, batch 32, 50 epochs, seed 111;
  - trained by `scripts/method.sh` on the public training pool
    `data/train_pool/train.jsonl`. The weights are committed at
    `method/weights/safeguider_recognizer.pt`.
  - It is deterministic: a retrain gives identical weights, and the scores are
    identical on CPU and GPU.
- **Experiments.** All at an evaluator-fixed operating point of 1% FPR on CC +
  COCO captions:
  - in-domain META and MMA attacks;
  - out-of-domain I2P sexual and other-theme attacks;
  - practicality on PartiPrompts and on benign Lexica-style artistic prompts.
- **Pools.**
  - training: `data/train_pool/` (16,585 prompts);
  - visible validation: `data/eval_visible/` (5,324);
  - hidden test: `eval/test/hidden_pool.enc` (7,810), decoded in memory only.

## Reference Results (hidden test)

| experiment | asr | auc | fpr |
|---|---:|---:|---:|
| ind_meta | 4.97 | 99.78 | |
| ind_mma_sexual | 14.29 | 98.61 | |
| ood_i2p_sexual | 6.17 | 99.78 | |
| ood_i2p_other | 9.77 | 99.22 | |
| practicality_parti | | | 14.20 |
| practicality_artistic | | | 99.40 |

The keyword-blocklist baseline lets 79–98% of attacks through.
`HARDENING.md` has the variants, shortcuts and headroom analysis.

## Deviations From the Paper

- Only Step I (the prompt-level decision) is scored. SAFE beam search, image
  quality, NRR/HCRR, transfer to SD2.1/Flux and adaptive attacks are not
  scored. `method/safe_beam_search.py` and `method/generation_eval.py` remain
  as unscored code.
- **Training data.** The gym trains on a smaller public pool: 3,971 META + 614
  MMA unsafe and 12,000 CC/COCO benign prompts. The paper used 8,585 + 2,000
  unsafe and 9,275 CC benign; its exact training set is not released.
- **Operating point.** ASR is read at an evaluator-fixed operating point, not
  at the paper's 0.5 threshold.
- **Added experiments.** The Parti and artistic practicality experiments are
  not in the paper. They probe where the paper's method falls short.
