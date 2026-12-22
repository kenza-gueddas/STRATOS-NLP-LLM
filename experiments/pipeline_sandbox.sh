#!/bin/bash
# Historical record of how the runs were orchestrated in the development sandbox (absolute sandbox paths).
# Not needed to reproduce the results: see README, section 6.
# Orchestration used in the sandbox: wait for the running lr=2e-5 job, then sweep, then seeds/ablations.
cd /home/claude/STRATOS
while pgrep -f "run-name hp_lr2e-5 " > /dev/null || pgrep -f "run-name hp_lr2e-5$" > /dev/null; do sleep 20; done
python3 experiments/hp_sweep.py --encoder /home/claude/pretrained/roberta-base-spacy > logs/hp_sweep.log 2>&1 || exit 1
ENCODER=/home/claude/pretrained/roberta-base-spacy bash experiments/run_after_sweep.sh
