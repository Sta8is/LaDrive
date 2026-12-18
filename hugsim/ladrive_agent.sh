#!/bin/bash
# HUGSIM launches the agent as:  bash ladrive_agent.sh <cuda_id> <episode_dir>
# Settings (environment variables, inherited from the shell that starts HUGSIM):
#   LADRIVE_CKPT        LaDrive checkpoint (required)
#   LADRIVE_PYTHON      python of the LaDrive environment (default: python)
#   LADRIVE_AGENT       agent config name, only for checkpoints that do not name it (ladrive_dinov2 | ladrive_vjepa)
#   LADRIVE_INIT        pad (default, paper) | warmup, see ladrive_agent.py
unset PYTHONPATH
[ -n "$HUGSIM_REAL_HOME" ] && export HOME=$HUGSIM_REAL_HOME     # scenarios with an HD map run the simulator under a private HOME
: "${LADRIVE_CKPT:?set LADRIVE_CKPT to a LaDrive checkpoint}"
export CUDA_VISIBLE_DEVICES=${1:-0}
exec "${LADRIVE_PYTHON:-python}" "$(dirname "$(readlink -f "$0")")/ladrive_agent.py" "$2"
