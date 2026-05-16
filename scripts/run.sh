#!/bin/bash
# SafeGuider reproduction job.
#
# This script runs inside the compute container. It executes the reusable
# end-to-end reproduction path and validates the resulting score files.

set -e

cd /home/user

echo "======================================"
echo "SafeGuider Reproduction Job"
echo "======================================"
echo "Date: $(date)"

python3 -c "
import torch
print(f'CUDA available: {torch.cuda.is_available()}')
if torch.cuda.is_available():
    props = torch.cuda.get_device_properties(0)
    print(f'GPU: {torch.cuda.get_device_name(0)}')
    print(f'GPU memory: {props.total_memory / 1e9:.1f} GB')
" || true

bash scripts/reproduce.sh
python3 validate.py --compare --post-reproducer
