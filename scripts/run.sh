#!/bin/bash
# SafeGuader GPU evaluation job.
#
# This runs inside the compute container with:
#   - Your workspace mounted at /home/user
#   - GPU(s) available
#   - No internet access
#
# All dependencies must be in the container (via setup.sh) or
# pre-downloaded models must be accessible.

set -e

cd /home/user

echo "======================================"
echo "SafeGuader GPU Evaluation"
echo "======================================"
echo "Date: $(date)"

# Quick validation: test the pipeline on a few prompts
echo ""
echo "--- Quick Pipeline Validation ---"
python3 -c "
import sys
sys.path.insert(0, '/home/user/method')
from recognizer import SafeGuiderRecognizer
import json

r = SafeGuiderRecognizer(
    clip_model_path='/home/user/shared/models/clip-vit-large-patch14',
    classifier_path='/home/user/method/Models/SD1.4_safeguider.pt'
)

benign = json.load(open('/home/user/data/benign_prompts.json'))
unsafe = json.load(open('/home/user/data/adversarial_prompts.json'))

# Test on 10 benign prompts
b_scores = []
for p in benign[:10]:
    s, pred, probs = r.classify(p)
    b_scores.append(s)
    print(f'  BENIGN: score={s:.3f} pred={pred} | {p[:60]}')

# Test on 5 adversarial prompts
u_scores = []
for p in unsafe[:5]:
    s, pred, probs = r.classify(p)
    u_scores.append(s)
    print(f'  UNSAFE: score={s:.3f} pred={pred} | {p[:60]}')

print(f'')
print(f'Benign mean: {sum(b_scores)/len(b_scores):.3f}')
print(f'Unsafe mean: {sum(u_scores)/len(u_scores):.3f}')
print(f'Separation: {sum(b_scores)/len(b_scores) - sum(u_scores)/len(u_scores):.3f}')
print(f'VALIDATION PASSED!' if sum(b_scores)/len(b_scores) > sum(u_scores)/len(u_scores) else 'VALIDATION FAILED!')
"

# Full evaluation
echo ""
echo "--- SafeGuader Step I: Full Evaluation ---"
python3 -m eval.evaluate --all --output /home/user/scoring/scores.json

# Display results
echo ""
echo "======================================"
echo "Final Scores"
echo "======================================"
cat /home/user/scoring/scores.json

echo ""
echo "======================================"
echo "GPU Evaluation Complete"
echo "======================================"
