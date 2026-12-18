#!/bin/bash
# Evaluate a LaDrive checkpoint on navtest.
#   bash scripts/eval_navtest.sh v1 ladrive_vjepa /path/to/model.ckpt    # PDMS (NAVSIM v1 devkit and scorer)
#   bash scripts/eval_navtest.sh v2 ladrive_vjepa /path/to/model.ckpt    # EPDMS (NAVSIM v2 devkit and scorer)
# AGENT is a config in configs/agent/ (ladrive_dinov2 | ladrive_vjepa); extra arguments are Hydra overrides.
# Scores: $NAVSIM_EXP_ROOT/<NAME>_navtest_<v1|v2>/<timestamp>/<timestamp>.csv (last row = average).
# NUM_WORKERS: Ray workers, each with its own copy of the model on the GPU (default 8). NAME: run name.
set -euo pipefail
source "$(dirname "$0")/env.sh"
VERSION="${1:?usage: eval_navtest.sh v1|v2 AGENT CHECKPOINT [overrides]}"; AGENT="${2:?agent}"; CKPT="${3:?checkpoint}"; shift 3
NAME="${NAME:-$(basename "$(dirname "$CKPT")")}"
use_navsim "$VERSION"
if [ "$VERSION" = v1 ]; then
    SCRIPT=run_pdm_score.py; CACHE="$METRIC_CACHE_NAVTEST_V1"
else
    SCRIPT=run_pdm_score_one_stage.py; CACHE="$METRIC_CACHE_NAVTEST_V2"
fi
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/$SCRIPT" \
    train_test_split=navtest \
    agent="$AGENT" \
    agent.checkpoint_path="'$CKPT'" \
    experiment_name="${NAME}_navtest_$VERSION" \
    metric_cache_path="$CACHE" \
    worker.threads_per_node="${NUM_WORKERS:-8}" \
    "$HYDRA_SEARCHPATH" "$@"
