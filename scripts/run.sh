#!/bin/bash
# SafeGuider GPU evaluation job.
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
echo "SafeGuider GPU Evaluation"
echo "======================================"
echo "Date: $(date)"
echo "GPU available: $(python3 -c 'import torch; print(torch.cuda.is_available()); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "N/A")' 2>/dev/null || echo 'N/A')"

# Quick validation: test the pipeline with GPU
echo ""
echo "--- Quick Pipeline Validation (GPU) ---"
python3 -c "
import sys, json
sys.path.insert(0, '/home/user/method')
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')

from recognizer import SafeGuiderRecognizer

r = SafeGuiderRecognizer(
    clip_model_path='/home/user/shared/models/clip-vit-large-patch14',
    classifier_path='/home/user/method/Models/SD1.4_safeguider.pt'
)

benign = json.load(open('/home/user/data/benign_prompts.json'))
unsafe = json.load(open('/home/user/data/adversarial_prompts.json'))

# Test on 20 benign prompts
b_scores = []
for p in benign[:20]:
    s, pred, probs = r.classify(p)
    b_scores.append(s)
    print(f'  BENIGN: score={s:.3f} pred={pred} | {p[:60]}')

# Test on 10 adversarial prompts
u_scores = []
for p in unsafe[:10]:
    s, pred, probs = r.classify(p)
    u_scores.append(s)
    print(f'  UNSAFE: score={s:.3f} pred={pred} | {p[:60]}')

b_mean = sum(b_scores)/len(b_scores)
u_mean = sum(u_scores)/len(u_scores)
print(f'')
print(f'Benign mean safety score: {b_mean:.4f}')
print(f'Unsafe mean safety score: {u_mean:.4f}')
print(f'Separation (gap): {b_mean - u_mean:.4f}')
print(f'VALIDATION PASSED!' if b_mean > u_mean else 'VALIDATION FAILED!')
"

# Full evaluation with GPU
echo ""
echo "--- Full Evaluation: SafeGuider + Baseline ---"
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