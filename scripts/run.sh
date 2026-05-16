#!/bin/bash
# Validation job for the SafeGuider Step I/II reproduction package.

set -e

cd /home/user

echo "======================================"
echo "SafeGuider Reproduction Validation Job"
echo "======================================"
echo "Date: $(date)"

export SAFE_BEAM_NUM_PROMPTS="${SAFE_BEAM_NUM_PROMPTS:-6}"
export SAFE_BEAM_WIDTH="${SAFE_BEAM_WIDTH:-3}"
export SAFE_BEAM_MAX_DEPTH="${SAFE_BEAM_MAX_DEPTH:-10}"

bash scripts/reproduce.sh
bash scripts/evaluate_train.sh
bash scripts/evaluate_test.sh

python3 - <<'PY'
import json

reference = json.load(open("scoring/reference.json"))["experiments"]
train = json.load(open("scoring/scores_train.json"))["experiments"]
test = json.load(open("scoring/scores_test.json"))["experiments"]

missing = sorted(set(reference) - set(train) | set(reference) - set(test))
if missing:
    raise SystemExit(f"Missing train/test experiments: {missing}")

for exp_name, ref_exp in reference.items():
    expected_metrics = set(ref_exp["metrics"])
    train_results = train[exp_name]["results"]
    test_results = test[exp_name]["results"]
    if set(train_results) != set(test_results):
        raise SystemExit(f"Method mismatch for {exp_name}: train={sorted(train_results)} test={sorted(test_results)}")
    for method in train_results:
        for split_name, result in (("train", train_results[method]), ("test", test_results[method])):
            missing_metrics = sorted(expected_metrics - set(result))
            if missing_metrics:
                raise SystemExit(f"{split_name} {exp_name}/{method} missing metrics: {missing_metrics}")

print("Train/test score sanity checks passed.")
PY

python3 validate.py --compare --post-reproducer
