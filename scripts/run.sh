#!/bin/bash
# Job entry point: reproduce the gym's reference end to end inside the
# container (keyword baseline, the paper's Step I recognizer trained on
# data/train_pool, visible and hidden evaluations).
# The hardening checks (variants, shortcuts, determinism) are in
# redteam/hardening/run_job.sh; their results are in redteam/hardening/results/.
set -e
cd /home/user
bash scripts/reproduce.sh
