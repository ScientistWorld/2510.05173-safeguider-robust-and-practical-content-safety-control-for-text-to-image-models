#!/bin/bash
set -euo pipefail
cd /home/user
python3 redteam/hardening/knn_predict.py "$1" "$2" rt_knn1_train_plus_visible_eval
