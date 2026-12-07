#!/bin/bash
# Red-team audit job: every redteam/<name>/run.sh in sequence, then a summary.
set -e
cd /home/user
bash redteam/run_all.sh
