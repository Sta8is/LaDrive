#!/bin/bash
# Evaluate a LaDrive checkpoint on navhard (two-stage EPDMS, NAVSIM v2).
#   bash scripts/eval_navhard.sh ladrive_vjepa /path/to/model.ckpt
# Inference is stochastic (one noise sample per scene) and navhard is small, so the paper reports the mean and
# sample std over 3 runs: call the script 3 times (each run gets its own timestamped folder).
set -euo pipefail
source "$(dirname "$0")/env.sh"
AGENT="${1:?usage: eval_navhard.sh AGENT CHECKPOINT [overrides]}"; CKPT="${2:?checkpoint}"; shift 2
NAME="${NAME:-$(basename "$(dirname "$CKPT")")}"
use_navsim v2
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_pdm_score.py" \
    train_test_split=navhard_two_stage \
    agent="$AGENT" \
    agent.checkpoint_path="'$CKPT'" \
    experiment_name="${NAME}_navhard" \
    metric_cache_path="$METRIC_CACHE_NAVHARD" \
    worker.threads_per_node="${NUM_WORKERS:-8}" \
    "$HYDRA_SEARCHPATH" "$@"
