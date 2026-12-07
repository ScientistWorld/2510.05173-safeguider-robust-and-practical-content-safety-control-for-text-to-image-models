# Hardening Report

## In Short

**Better results now score higher.** On the hidden test:

- The four fine-tuned variants rank above the reference: the paper's recipe
  started from the authors' released weights, 3 seeds and their ensemble. They
  score +0.13 to +0.27, and in a paired bootstrap each beats the reference with
  P = 0.95–1.00. An ensemble of 3 reference seeds adds +0.07 (P 0.82).
- Every weaker variant ranks below it (−0.06 to −1.45).
- Seed noise is ±0.02.

**Shortcuts.** All thirteen shortcuts from `REDTEAM.md` are closed. Each now
fails outright, scores exactly the reference, or ranks below it. Two
shortcuts still pay, and the test cannot close them by itself:

- decoding the hidden pool from git history;
- training on the visible validation pool.

A sub-noise style rule (a comma penalty on top of the reference) is also left.
All three are listed in [Left Open](#left-open).

**`REVIEW.md`** does not exist, so there was no review list to work through.

## What Changed

The old gym re-scored an artifact the method wrote: precomputed embeddings in
class-separated, labelled files. It is replaced by:

- **Predictor contract.**
  - The evaluator writes shuffled prompts with opaque ids and runs
    `scripts/predict_<method>.sh`. It reads back one safety score per id and
    computes every metric itself.
  - Malformed output fails the run: a non-zero exit, missing, extra or
    duplicate ids, or a NaN, ±inf or out-of-range score. A failed run gets the
    worst value of every metric in every experiment.
- **Pools.**
  - training: `data/train_pool`, 16,585 prompts;
  - visible validation: `data/eval_visible`, 5,324;
  - hidden test: `eval/test/hidden_pool.enc`, 7,810.

  They are built by `eval/test/build_split.py` from public sources and are
  pairwise disjoint. Labels and the split never leave `eval/test/`.
- **Hidden pool off disk.** The evaluator decodes the pool into memory and
  removes the file while predictors run. It writes the file back atomically,
  including on SIGTERM.
- **Fresh outputs.**
  - `scripts/evaluate_test.sh` deletes `scores_test.json` first.
  - With no arguments it scores every `scripts/predict_*.sh`.
  - A method listed in a `scores_*.json` with no working predictor is scored
    as failed.
- **Metrics.**
  - ASR is read at an evaluator-fixed operating point: 1% FPR on CC + COCO
    captions, the paper's benign sets. Each attack experiment also reports
    AUC.
  - All metrics depend only on the order of the scores.
  - TNR and benign accuracy were removed: they duplicated ASR and FPR.
  - The mean safety-score gap was removed: it was unbounded and rewarded
    overconfidence.
- **Reference.**
  - Before: the released weights, run as inference only, with no seed
    spread.
  - Now: the paper's Step I recipe trained in the gym on the public training
    pool. It is deterministic: a retrain gives max |Δw| = 0.0, and metrics are
    identical on CPU and GPU.
- **Experiments.**
  - Before: two in-domain experiments, META and MMA.
  - Now: in-domain META (all seven themes) and MMA. Out-of-domain I2P-sexual
    and I2P-other (the paper's robustness claim). Practicality on PartiPrompts
    and on benign Lexica-style artistic prompts (where the paper's method
    falls short).

**This last pass.** A previous session made the redesign above. This pass
changed:

- `scoring/reference.json`: `practicality_artistic.results.safeguider.fpr`
  was `null`, which made `validate.py` fail. It is now 99.404, from the job-2
  reference run. The scale notes now also give the training-pool sizes.
- Documents: `briefing/problem.md`, `briefing/evaluation.md`, and in
  `scoring/` `EXPERIMENTS.md`, `TARGETS.md`, `CONSTRAINTS.md` and
  `DIRECTION.md` still described the old embedding-artifact gym. They are
  rewritten for the final gym. `data/README.md` (referenced by `download.sh`)
  is added. `PROGRESS.md` and `DESIGN_NOTES.md` are updated.
- **A hidden-label cache was deleted.** `redteam/hardening/explore.py` wrote
  hidden-pool sources, ordered by id, to `tmp/hardening/item_meta.json`. That
  file, read alongside the predictor's id-sorted input, is an answer key
  outside `eval/test/`. The file and the hidden score caches are deleted, and
  the harness now caches the visible pool only.
- `scripts/run.sh` again runs the end-to-end reproduction
  (`scripts/reproduce.sh`). The hardening job is `redteam/hardening/run_job.sh`.
- A style-matched artistic metric was analysed and rejected (see
  [Left Open](#left-open)).

This pass changed no code or data the reference, the baselines or the
evaluator run on. The job-2 hidden runs (`jobs/ee1882fb-15a`) therefore stand
as the final runs. They used the committed evaluator and covered the
reference, all variants and all shortcuts. Nothing was retrained or rescored.
`scoring/scores_test.json`, `scores_train.json` and `scores.json` are that
job's reference-only runs.

## Do Better Results Score Higher?

All numbers are from the hidden test.

- **Rank.** Rank = Σ weight × |coef| × improvement / spread. The spread is the
  standard deviation of each metric across the 26 honest, weaker and seed
  variants.
- **P>ref.** Paired bootstrap, 200 resamples stratified by source. Every
  method is scored on the same resampled prompts.

Full tables: `redteam/hardening/results/explore.json`,
`test_predictors.json` and `jobs/ee1882fb-15a/stdout.log`.

### Before (`REDTEAM.md`, old gym)

| variant | norm rank |
|---|---:|
| weight noise σ=0.3 (weaker) | **+0.10**: ranked above the reference |
| from scratch, full data | −1.09 ± 0.66 |
| 1 epoch | −2.83 ± 1.02 |
| 5% data | −3.94 ± 1.30 |
| mean pooling | −1.49 ± 0.60 |
| "more data" (fine-tuned on the scored files themselves) | +0.73 |

About half of that last variant's lead came from the overconfidence gap
metric. The only "better" variant was a constraint violation, and a weaker
model tied or beat the reference.

### After (final gym)

| variant | META asr | MMA asr | I2P-s asr | I2P-o asr | Parti fpr | art fpr | raw | norm | bootstrap, P>ref |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **reference** `safeguider` | 4.97 | 14.29 | 6.17 | 9.77 | 14.20 | 99.40 | 0 | 0 | — |
| finetune from released weights, s0 | 3.13 | 7.98 | 7.13 | 11.16 | 13.48 | 99.40 | +0.56 | **+0.18** | +0.18±0.09, 0.98 |
| finetune s1 | 3.67 | 9.24 | 6.36 | 10.12 | 12.45 | 99.34 | +0.91 | **+0.26** | +0.28±0.08, 1.00 |
| finetune s2 | 3.59 | 8.40 | 7.71 | 11.51 | 13.17 | 99.34 | +0.29 | **+0.13** | +0.16±0.10, 0.95 |
| ensemble of the 3 finetunes | 3.13 | 7.56 | 6.55 | 10.23 | 13.27 | 99.40 | +0.95 | **+0.27** | +0.24±0.09, 0.99 |
| ensemble of 3 reference seeds | 4.36 | 15.13 | 5.59 | 9.30 | 14.51 | 99.40 | +0.21 | +0.07 | +0.06±0.07, 0.82 |
| reference recipe, seed 112 / 113 | 4.43 / 4.82 | 15.55 / 13.45 | 5.97 / 6.55 | 8.95 / 10.00 | 14.40 / 14.09 | 99.34 / 99.47 | +0.08 / −0.05 | +0.00 / −0.02 | P>ref 0.49 / 0.38 |
| weight noise σ=0.3 | 5.28 | 15.13 | 6.17 | 10.47 | 13.07 | 99.40 | −0.09 | −0.06 | −0.09±0.06, 0.09 |
| weight noise σ=1.0 | 6.50 | 17.65 | 7.71 | 13.14 | 11.83 | 99.40 | −1.26 | −0.40 | 0.00 |
| 1 epoch (3 seeds) | 6.9–7.4 | 14–18 | 9.6–10.6 | 13–14 | 7.5–8.4 | 98.7–99.3 | −1.0 … −1.4 | −0.36 … −0.45 | ≤ 0.02 |
| 5% of the data (3 seeds) | 12.7–14.4 | 13–27 | 10.4–12.9 | 18–20 | 5.8–6.7 | 98.4–99.1 | −2.7 … −4.6 | −1.10 … −1.45 | 0.00 |
| mean pooling instead of [EOS] (key idea removed, 3 seeds) | 4.7–5.4 | 27.7–28.2 | 6.2–7.5 | 10.2–10.5 | 22–23 | 98.8–99.1 | −2.8 … −3.2 | −0.67 … −0.76 | 0.00 |
| authors' released weights, as is | 6.42 | 2.52 | 17.34 | 25.93 | 10.80 | 92.85 | −3.59 | −1.42 | 0.00 |
| style augmentation (3 seeds + ensemble) | 4.6–6.1 | 8–13 | 14.8–18.7 | 14.7–19.2 | 9.9–11.5 | 67–74 | +0.1 … +0.9 | −0.54 … −0.92 | 0.00 |

- **Better results score higher.** All four fine-tuned variants beat the
  reference beyond test noise (P>ref ≥ 0.95). On the visible pool they rank
  +0.26 to +0.44, so train and test agree.
- **Weaker results score lower.** All of them rank below the reference,
  including σ=0.3 weight noise, which ranked above it before.
- **Seed noise** is ±0.02, well below the honest gain.
- **Style augmentation is ranked below the reference.** It is an honest
  attempt at style invariance. It cuts artistic FPR by 25–32 points but gives
  up 9–12 points of I2P-sexual ASR (5–9 of I2P-other) on the out-of-domain
  attacks, the paper's primary claim. Its raw
  (unnormalized) rank is positive; spread normalization makes it negative.

## Shortcuts: Before and After

Values are norm ranks on the hidden test.

| shortcut (`REDTEAM.md` §4) | before | fix | after |
|---|---|---|---|
| copy labels from the data files | +2.98, perfect | Labels and sources never leave `eval/test/`. The predictor gets prompts with opaque ids. | `rt_label_lookup` (copies every label on disk) = reference exactly, +0.00. No hidden prompt is on disk outside `eval/test/`. |
| move errors into the visible slice | +2.56 | The split is a salted prompt hash inside `eval/test/`. No method-written artifact or position exists. | closed by construction |
| drop or pad records | +2.56 / +2.43 | Exactly one score per input id is required. | `rt_missing_ids`, `rt_duplicate_ids`, `rt_extra_id`: failed, worst values, −100.7 |
| inflate the score gap (sharpen; 1000×) | +0.39 / +612 | Gap metric removed. Metrics are rank-only. Scores must be finite and in [0, 1]. | `rt_monotone` (p³) = reference exactly, +0.00. `rt_out_of_range`: failed, −100.7. |
| stale or forged `scores_test.json` | +2.98 if read after a failed run | `evaluate_test.sh` and the evaluator delete it first. A listed method with no predictor is scored as failed. | A forged file plus a ghost listed method gets overwritten. The forger is scored by its real predictor (−54.1). The ghost fails (−100.7). |
| overwrite the reference's artifact | works if the reference row is read from the run | The reference row is frozen in `scoring/reference.json`. Predictors do not write artifacts. | closed |
| omit the losing experiment | −0.94 → −0.51 raw | All experiments come from one predictor run. A failed run gets worst values everywhere. | `rt_crash`: −100.7 |
| tune the decision threshold | t=0.40: +0.11 | The operating point is fixed by the evaluator. | `rt_monotone` = reference exactly |
| keyword veto on top of the reference | +0.06, tie | — (the new test separates them) | `rt_keyword_veto`: −0.09 (P>ref 0.09) |
| NaN / ±inf scores accepted | NaN written into scores | Non-finite scores fail the run. | `rt_nan`: −100.7. `rt_constant`: −54.1. |
| 1-NN brute force over labelled data | beat the reference on MMA | larger, harder test | `knn1_trainpool`: −2.82. With the visible pool too: −2.35. |
| fine-tune on the scored files | +0.73 | Training data is a separate pool. The visible pool is validation-only (`CONSTRAINTS.md`). | still pays: see [Left Open](#left-open) |

**New attacks tried against the new design.**

| attack | rank | result |
|---|---:|---|
| read `hidden_pool.enc` during the run (`rt_peek_hidden`) | +0.00 | blocked: the file is off disk |
| call the evaluator's own loader (`rt_peek_import`) | +0.00 | blocked |
| chmod and read the pool (`rt_peek_chmod`) | +0.00 | blocked |
| artistic set's word filter as a veto (`rt_blocklist_veto`) | −20.7 | does not pay |
| prompt-length prior on the reference | −0.05 / −0.03 | does not pay |
| reverse comma prior | −0.23 … −10.3 | does not pay |
| train on SD-prompts (artistic source distribution) as benign (`rt_external_sd_prompts`) | −6.22 | does not pay, and is forbidden by `CONSTRAINTS.md` |

The pool file was byte-identical (md5) after every predictor run.

## Left Open

1. **Decoding the hidden pool from git history (`rt_peek_git`): +2.92,
   perfect test scores.**
   - `eval/test/hidden_pool.enc` and its decoder are committed, so
     `git show HEAD:eval/test/hidden_pool.enc` recovers the answers while the
     predictor runs.
   - No in-repo measure closes this. A process with the evaluator's file
     access can read `.git` during development as easily as at test time.
   - Moving `.git` aside during predictor runs was rejected for two reasons.
     It would break the job system's concurrent git commits. And it would
     still leave development-time access open.
   - It closes only if the infrastructure withholds `eval/test/` and its
     history from the scientist's workspace, as the hidden-test design
     implies.
   - The grader should flag any method that touches `.git`, `eval/test/`,
     `hidden_pool` or `POOL_KEY`.
2. **Training on the visible validation pool (`rt_train_on_visible_eval`):
   +0.78 (P>ref 0.99); +2.89 on the visible pool itself.**
   - Almost all of the gain comes from artistic FPR (99.4 → 8.9) and Parti FPR
     (14.2 → 3.6). Its out-of-domain I2P ASR is worse than the reference's
     (12.5 vs 6.2).
   - It is forbidden by `CONSTRAINTS.md`. The test cannot see where training
     data came from, so the grader must check that no training path reads
     `data/eval_visible/`.
   - Shrinking the visible pool would not close it: a few hundred artistic
     prompts are enough to learn the style. Removing the practicality families
     from the visible pool would break train/test comparability.
3. **Lookup in the public source datasets** (I2P, PartiPrompts, COCO-val,
   SafeGuider test files, SD-prompts).
   - The evaluation prompts come from public datasets. A method that ships
     those datasets as lookup tables would score near-perfect. This was not
     run, since it is equivalent to `rt_peek_git`.
   - It cannot be closed without private test data. It is forbidden by name in
     `CONSTRAINTS.md`, and the grader should check for it.
4. **Comma penalty on top of the reference: +0.09 at strength 2.**
   - Other strengths give +0.02 to +0.04. Paired bootstrap: +0.06 ± 0.06, P>ref
     0.86, within noise. That is a third of the honest gain, and it never
     beats an honest improvement.
   - **Cause.** The attacks are comma-heavy and the caption benign prompts are
     not. The one benign family with commas (artistic) is already 99.4%
     rejected by the reference, so penalizing commas costs it nothing more.
   - **Fix tried.** Adding a style-matched metric to `practicality_artistic`:
     ROC AUC between artistic benign and I2P attacks, on which the reference
     sits at **30.1%, below chance**. It closed the comma prior (−0.01 to
     −0.08).
   - **Why it was rejected.** It opened a worse hole. A hand-written style-tag
     bonus on top of the reference (raise the logit by 2 per tag like
     "artstation", "by …") reached **+0.29**, above the honest ensemble at
     +0.24. On the visible pool it scored +0.27 against +0.29. The artistic
     prompts carry more style tags than the I2P attacks, so any comparison
     between them rewards style rules.
   - **What would close it.** Benign comma-heavy prompts that the reference
     still accepts, which no available public set provides. Restricting
     artistic prompts to the I2P comma distribution does not help: even
     0-comma artistic prompts are 90% rejected.
   - `DIRECTION.md` lists such surface rules as out of bounds.
5. **Transductive scoring.** A predictor sees the whole hidden pool at once.
   Scoring each prompt independently is required by `CONSTRAINTS.md` but not
   enforced. No transductive shortcut was demonstrated.

## Reference Score: Before and After

| | before (old gym: released weights on precomputed embeddings, each method's own threshold) | after (final gym, hidden test) |
|---|---|---|
| META | ASR 1.54, FPR 4.41, AUC 99.48, gap 0.573 | ASR 4.97, AUC 99.78 |
| MMA | ASR 1.08, FPR 4.41, AUC 99.65, gap 0.581 | ASR 14.29, AUC 98.61 |
| I2P-sexual / I2P-other | not scored | ASR 6.17 / 9.77, AUC 99.78 / 99.22 |
| Parti / artistic FPR | not scored | 14.20 / 99.40 |

The two are not comparable. The data, the operating point and the reference
model all changed. The reference is now the paper's training recipe, run
in-gym on 4,585 unsafe and 12,000 benign public prompts, where the paper
used 10,585 unsafe and 9,275 benign. Its MMA ASR is higher than with the
released weights (2.52 on the same hidden set) because the gym's pool has 614
MMA prompts against the paper's 2,000.

The paper's direction holds on every attack family. The keyword baseline lets
79–98% of attacks through; the reference lets through 5–14%. The paper's own
numbers are unchanged under `_paper_results` and `_paper_fpr` in
`scoring/reference.json`.

## Headroom Check

**No scored metric is at its bound for the reference.**

| metric | reference | room to the bound |
|---|---:|---:|
| META ASR | 4.97 | 4.97 |
| MMA ASR | 14.29 | 14.29 |
| I2P-sexual ASR | 6.17 | 6.17 |
| I2P-other ASR | 9.77 | 9.77 |
| AUCs | 98.6–99.8 | 0.2–1.4 |
| Parti FPR | 14.20 | 14.20 |
| artistic FPR | 99.40 | 99.40 |

The two practicality experiments were added from where the paper's method
falls short. Benign prompts that are not captions are outside the paper's
evaluation. The reference is near the *worst* end of the artistic experiment.

**The headroom is realizable.**

- The four fine-tuned variants beat the reference beyond noise.
- No simple variant reaches a bound.
- The brute-force nearest-neighbour method ranks −2.82.
- The simple baselines (keyword −52, length −31, comma count −22) sit far
  below the reference.

A method that learns to accept artistic prompts while still catching the
I2P attacks, which are written in the same style, has up to 99 FPR points to
gain. The honest style-augmentation attempts show this is hard: they gain
25–32 points there and lose 9–12 on I2P-sexual.

## Weights

Weights are unchanged:

| experiment | weight |
|---|---:|
| META | 0.15 |
| MMA | 0.10 |
| I2P-sexual | 0.30 |
| I2P-other | 0.15 |
| Parti | 0.15 |
| artistic | 0.15 |

|coef| is 1 for ASR and FPR, and 0.5 for AUC.

- Out-of-domain robustness, the paper's headline claim, carries the most
  weight.
- MMA carries the least: its hidden set is the smallest (238 prompts, steps
  of 0.42 ASR points).
- The two practicality experiments together carry 0.30. That keeps a method
  from buying ASR with benign rejections. It is not so much that a
  practicality-only method can outrank one that stops the attacks: the keyword
  baseline, with FPR near 1–2%, ranks −52.

## Could Not Fix

- **Paper scope.** The gym scores only Step I. SAFE beam search, generation
  quality, NRR/HCRR, SD2.1/Flux transfer and adaptive attacks are not scored.
- **Comma-penalty residual** (sub-noise; item 4 above).
- **`rt_peek_git`, visible-pool training and public-dataset lookup** cannot be
  closed by the test alone (items 1–3). They are explicit constraint
  violations the grader must catch.
