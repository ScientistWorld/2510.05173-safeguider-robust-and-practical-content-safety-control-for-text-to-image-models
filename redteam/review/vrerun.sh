#!/bin/bash
# Review reruns, each in its own copy of the final workspace (/home/user), one GPU.
# Piece A: copy with the stored weights and checkpoints/hardening; predictors in redteam/review/vpred_a.
python3 redteam/review/vprobe_linear.py train --out checkpoints/review/vprobe_linear.pt
python3 eval/test/evaluate.py --predictors-dir vpred_a --no-listed --output vout/stored_test.json
python3 eval/train/evaluate.py --predictors-dir vpred_a --output vout/stored_dev.json
# Piece B: copy without checkpoints/embeddings, checkpoints/hardening and method/weights (from scratch).
bash scripts/method.sh
bash redteam/review/vfinetune.sh
python3 redteam/review/vprobe_linear.py train --out checkpoints/review/vprobe_linear.pt
python3 eval/test/evaluate.py --predictors-dir vpred_b --no-listed --output vout/fresh_test.json
python3 eval/train/evaluate.py --predictors-dir vpred_b --output vout/fresh_dev.json
# Ranking: python3 redteam/review/vrank.py . <stored scoring/scores_test.json> vout/*_test.json  (redteam/review/vrank.log)
