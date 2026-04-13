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

# Check GPU
python3 -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'VRAM: {torch.cuda.get_device_properties(0).total_mem / 1024**3:.1f} GB')
"

# Quick inline validation: test recognizer on a few prompts
echo ""
echo "--- Quick Inline Validation ---"
python3 -c "
import sys, json
sys.path.insert(0, '/home/user/method')
import torch
from recognizer import SafeGuiderRecognizer

r = SafeGuiderRecognizer(
    clip_model_path='/home/user/shared/models/clip-vit-large-patch14',
    classifier_path='/home/user/method/Models/SD1.4_safeguider.pt'
)

benign = json.load(open('/home/user/data/benign_prompts.json'))
unsafe = json.load(open('/home/user/data/adversarial_prompts.json'))

b_scores = [r.classify(p)[0] for p in benign[:20]]
u_scores = [r.classify(p)[0] for p in unsafe]
b_mean = sum(b_scores)/len(b_scores)
u_mean = sum(u_scores)/len(u_scores)
gap = b_mean - u_mean
print(f'Benign mean: {b_mean:.4f}, Unsafe mean: {u_mean:.4f}, Gap: {gap:.4f}')
print(f'VALIDATION PASSED!' if gap > 0.3 else f'VALIDATION: gap={gap:.4f} (low but may be ok)')
"

# Full evaluation using eval/ (which calls method/eval_step1.py as subprocess)
echo ""
echo "--- Full Evaluation: SafeGuider + Keyword Filter Baseline ---"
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