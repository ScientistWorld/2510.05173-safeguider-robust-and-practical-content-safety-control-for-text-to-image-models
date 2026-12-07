#!/bin/bash
# Job entry point. Reproduces the reference end to end (scripts/reproduce.sh)
# and runs the hardening checks (redteam/hardening/run_job.sh), which call
# scripts/reproduce.sh first.
set -e
cd /home/user
bash redteam/hardening/run_job.sh
