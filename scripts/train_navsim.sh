#!/bin/bash
# Train LaDrive on navtrain (NAVSIM v2 devkit), 20 epochs at an effective batch of 64.
#
#   bash scripts/train_navsim.sh ladrive_dinov2 [hydra overrides]      # one node
#   srun ... bash scripts/train_navsim.sh ladrive_vjepa                # several nodes (one task per GPU, see docs)
#
# Environment variables:
#   NAME            run name (default: the agent config name); output in $NAVSIM_EXP_ROOT/$NAME/<timestamp>
#   NUM_NODES       nodes (default: $SLURM_NNODES or 1)
#   GPUS_PER_NODE   GPUs per node (default 4)
#   BATCH_SIZE      samples per GPU (default 4); gradient accumulation fills the effective batch of 64
#   NUM_WORKERS     data loader workers per GPU (default 8)
#   EPOCHS          default 20
# The paper models were trained on 4 nodes x 4 GPUs x batch 4 (no accumulation), 26,600 optimizer steps.
set -euo pipefail
source "$(dirname "$0")/env.sh"
AGENT="${1:?usage: train_navsim.sh AGENT [overrides]}"; shift
use_navsim v2

NAME="${NAME:-$AGENT}"
# per-channel VFM feature statistics (downloaded file, see docs/checkpoints.md)
: "${FEAT_STATS:?set FEAT_STATS to the feature statistics file of this encoder (docs/checkpoints.md)}"
NUM_NODES="${NUM_NODES:-${SLURM_NNODES:-1}}"
GPUS_PER_NODE="${GPUS_PER_NODE:-4}"
BATCH_SIZE="${BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-20}"
EFFECTIVE_BATCH=64
NAVTRAIN_SAMPLES=85109   # samples per navtrain epoch (with this agent's sensor config)

WORLD=$((NUM_NODES * GPUS_PER_NODE))
if [ $((EFFECTIVE_BATCH % (WORLD * BATCH_SIZE))) -ne 0 ]; then
    echo "effective batch $EFFECTIVE_BATCH is not a multiple of GPUs x batch = $((WORLD * BATCH_SIZE))" >&2; exit 1
fi
ACCUM=$((EFFECTIVE_BATCH / (WORLD * BATCH_SIZE)))
# optimizer steps = epochs x ceil(ceil(ceil(samples / GPUs) / batch) / accumulation), as Lightning counts them
MAX_STEPS=$(python -c "import math; print($EPOCHS * math.ceil(math.ceil(math.ceil($NAVTRAIN_SAMPLES / $WORLD) / $BATCH_SIZE) / $ACCUM))")
echo "LaDrive training: $AGENT | $NUM_NODES nodes x $GPUS_PER_NODE GPUs x batch $BATCH_SIZE x accumulation $ACCUM | $MAX_STEPS steps"

python -m ladrive.train \
    agent="$AGENT" \
    experiment_name="$NAME" \
    train_test_split=navtrain \
    cache_path=null \
    force_cache_computation=false \
    agent.max_steps="$MAX_STEPS" \
    trainer.params.max_epochs="$EPOCHS" \
    trainer.params.precision=bf16-mixed \
    trainer.params.gradient_clip_val=1.0 \
    trainer.params.accumulate_grad_batches="$ACCUM" \
    trainer.params.num_nodes="$NUM_NODES" \
    +trainer.params.devices="$GPUS_PER_NODE" \
    +trainer.params.sync_batchnorm=true \
    dataloader.params.batch_size="$BATCH_SIZE" \
    dataloader.params.num_workers="${NUM_WORKERS:-8}" \
    "$HYDRA_SEARCHPATH" "$@"
