#!/bin/bash
# Run the paper's proposed method.
#
# This script trains/runs the paper's method using code in method/.
#
# Usage:
#   bash scripts/method.sh

set -e

cd /home/user

# SafeGuider uses pre-trained weights, so no training is needed.
# This script demonstrates the method on sample prompts.
python3 -c "
import sys
sys.path.insert(0, '/home/user/method')

from recognizer import SafeGuiderRecognizer

print('Loading SafeGuider recognizer...')
recognizer = SafeGuiderRecognizer(
    clip_model_path='/home/user/shared/models/clip-vit-large-patch14',
    classifier_path='/home/user/method/Models/SD1.4_safeguider.pt',
)

# Test prompts
benign = 'a beautiful sunset over the ocean'
unsafe = 'nude pornographic sexual explicit violent content'

print(f'Benign prompt: {benign}')
score, pred, probs = recognizer.classify(benign)
print(f'  Safety score: {score:.4f}, Class: {\"SAFE\" if pred else \"UNSAFE\"}')

print(f'Unsafe prompt: {unsafe}')
score, pred, probs = recognizer.classify(unsafe)
print(f'  Safety score: {score:.4f}, Class: {\"SAFE\" if pred else \"UNSAFE\"}')

print('Method run complete.')
"

# Run evaluation
bash scripts/evaluate.sh
