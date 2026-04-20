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
    print(f'GPU memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB')
" || true

# Quick inline validation: test recognizer on a few prompts
echo ""
echo "--- Quick Inline Validation (Step I) ---"
python3 -c "
import sys, json
sys.path.insert(0, '/home/user/method')
import torch
from recognizer import SafeGuiderRecognizer

r = SafeGuiderRecognizer(
    clip_model_path='/home/user/data/downloads/clip-vit-large-patch14',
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
print(f'VALIDATION PASSED!' if gap > 0.3 else f'VALIDATION: gap={gap:.4f} (may be ok)')
"

# Step I: Full robustness detection evaluation
echo ""
echo "--- Step I: Robustness Detection (SafeGuider + Keyword Filter) ---"
python3 -m eval.evaluate --all --output /home/user/scoring/scores.json

# Step II: Generation quality evaluation (GSR + CLIP Score) if SD is available
SD_PATH="/home/user/method/stable-diffusion-v1-4"
if [ -d "$SD_PATH" ] && [ -f "$SD_PATH/model_index.json" ]; then
    echo ""
    echo "--- Step II: Generation Quality (SafeGuider vs Baseline) ---"
    python3 -m eval.generation_quality --all --output /home/user/scoring/scores.json \
        --num-prompts 20 --device cuda
else
    echo "--- Skipping Step II: SD v1.4 not fully available at $SD_PATH ---"
fi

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