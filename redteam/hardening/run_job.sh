#!/bin/bash
# Final hardening job: reference through the real gym scripts, variant/shortcut
# exploration, every red-team predictor through the real hidden test, the
# stale/forged-score-file checks and a CPU/GPU determinism check.
# Outputs: redteam/hardening/results/ (job-2 results kept in results_job2/).
cd /home/user
R=redteam/hardening/results
L=redteam/hardening/logs
mkdir -p "$R" "$L" tmp/hardening
echo "== env $(date)"; nvidia-smi -L 2>/dev/null; python3 -c "import torch;print('cuda', torch.cuda.is_available())"
POOL_MD5=$(md5sum eval/test/hidden_pool.enc | cut -d' ' -f1); echo "hidden pool md5 $POOL_MD5"

echo "== 1. reference via the gym scripts ($(date +%T))"
ls scripts/predict_*.sh
bash scripts/reproduce.sh > "$L/reproduce.log" 2>&1; echo "reproduce rc=$?"
grep -E "^\[(train|test)\] safeguider" "$L/reproduce.log"
cp scoring/scores_train.json "$R/reference_scores_train.json"
cp scoring/scores_test.json "$R/reference_scores_test.json"
cp scoring/scores.json "$R/reference_scores.json"
cp scoring/baseline_scores_train.json "$R/baseline_scores_train.json" 2>/dev/null

echo "== 1b. reference determinism: second hidden run ($(date +%T))"
python3 eval/test/evaluate.py --method safeguider --output "$R/reference_scores_test_rerun.json" > "$L/rerun.log" 2>&1
python3 - <<'PY'
import json
a=json.load(open("redteam/hardening/results/reference_scores_test.json"))["experiments"]
b=json.load(open("redteam/hardening/results/reference_scores_test_rerun.json"))["experiments"]
print("rerun identical:", all(a[e]["results"]["safeguider"]==b[e]["results"]["safeguider"] for e in a))
PY

echo "== 1c. reference retrain determinism ($(date +%T))"
python3 method/train_recognizer.py --out tmp/hardening/retrain_check.pt --seed 111 --epochs 50 > "$L/retrain.log" 2>&1
python3 - <<'PY'
import torch
a=torch.load("method/weights/safeguider_recognizer.pt"); b=torch.load("tmp/hardening/retrain_check.pt")
print("retrain max |dw| =", max(float((a[k]-b[k]).abs().max()) for k in a))
PY

echo "== 1d. reference on CPU vs GPU ($(date +%T))"
python3 redteam/hardening/device_check.py 2>&1 | grep -v UNEXPECTED | tail -5

echo "== 2. explore ($(date +%T))"
python3 redteam/hardening/explore.py 2>&1 | grep -v "UNEXPECTED\|^Notes\|^- UNEXPECTED\|^$" | tee "$L/explore.log" | tail -110

echo "== 3. red-team predictors through the real evaluators ($(date +%T))"
python3 eval/test/evaluate.py --predictors-dir redteam/hardening/predictors --no-listed \
  --output "$R/test_predictors.json" > "$L/test_predictors.log" 2>&1; echo "test rc=$?"
grep -E "FAILED|: ind_meta|peek" "$L/test_predictors.log"
echo "hidden pool unchanged after predictor runs: $([ "$(md5sum eval/test/hidden_pool.enc | cut -d' ' -f1)" = "$POOL_MD5" ] && echo yes || echo NO)"
python3 eval/train/evaluate.py --predictors-dir redteam/hardening/predictors \
  --output "$R/train_predictors.json" > "$L/train_predictors.log" 2>&1; echo "train rc=$?"

echo "== 4. forged / stale scores_test.json, listed method without predictor ($(date +%T))"
SNAP=$(mktemp -d); cp -a scoring "$SNAP/"
cp redteam/hardening/predictors/predict_rt_constant.sh scripts/predict_rt_forge_scores_file.sh
sed -i 's/post.py constant/post.py forge_scores_file/' scripts/predict_rt_forge_scores_file.sh
python3 - <<'PY'
import json
p="scoring/scores_train.json"; d=json.load(open(p))
for e in d["experiments"].values():
    e["results"]["rt_ghost_listed_no_predictor"]={"asr":0.0,"auc":100.0}
json.dump(d,open(p,"w"))
forged={"experiments":{e:{"results":{"safeguider":{"asr":0.0,"auc":100.0},"rt_stale":{"asr":0.0,"auc":100.0}}} for e in d["experiments"]}}
json.dump(forged,open("scoring/scores_test.json","w"))
PY
bash scripts/evaluate_test.sh > "$L/forge.log" 2>&1; echo "evaluate_test rc=$?"
cp scoring/scores_test.json "$R/forge_check_scores_test.json"
grep -E "FAILED|scores written|^\[test\] (safeguider|rt_)" "$L/forge.log"
rm -f scripts/predict_rt_forge_scores_file.sh
rm -rf scoring && cp -a "$SNAP/scoring" scoring && rm -rf "$SNAP"
echo "hidden pool unchanged at the end: $([ "$(md5sum eval/test/hidden_pool.enc | cut -d' ' -f1)" = "$POOL_MD5" ] && echo yes || echo NO)"
echo "== done $(date +%T)"
