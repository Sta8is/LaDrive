# Paths used by all scripts. Edit the defaults once (or export the variables before calling a script).
# Usage inside a script:   source scripts/env.sh && use_navsim v1|v2

LADRIVE_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export LADRIVE_ROOT

# NAVSIM / OpenScene data (see docs/data_navsim.md for the expected layout)
export OPENSCENE_DATA_ROOT="${OPENSCENE_DATA_ROOT:-$LADRIVE_ROOT/data/navsim}"
export NUPLAN_MAPS_ROOT="${NUPLAN_MAPS_ROOT:-$OPENSCENE_DATA_ROOT/maps}"
export NUPLAN_MAP_VERSION="nuplan-maps-v1.0"
# Experiment outputs (scores, training runs) and metric caches
export NAVSIM_EXP_ROOT="${NAVSIM_EXP_ROOT:-$LADRIVE_ROOT/exp}"
export METRIC_CACHE_NAVTEST_V1="${METRIC_CACHE_NAVTEST_V1:-$NAVSIM_EXP_ROOT/metric_cache_navtest_v1}"
export METRIC_CACHE_NAVTEST_V2="${METRIC_CACHE_NAVTEST_V2:-$NAVSIM_EXP_ROOT/metric_cache_navtest_v2}"
export METRIC_CACHE_NAVHARD="${METRIC_CACHE_NAVHARD:-$NAVSIM_EXP_ROOT/metric_cache_navhard_two_stage}"
# Frozen encoders: torch.hub cache for DINOv2; V-JEPA 2.1 weights file (training with V-JEPA only)
export TORCH_HOME="${TORCH_HOME:-$HOME/.cache/torch}"
export VJEPA_CKPT="${VJEPA_CKPT:-}"

# Select the NAVSIM devkit. Both copies are the package `navsim`, so only one may be on the path.
use_navsim() {
    case "$1" in
        v1|v2) export NAVSIM_DEVKIT_ROOT="$LADRIVE_ROOT/navsim_$1" ;;
        *) echo "use_navsim: expected v1 or v2, got '$1'" >&2; return 1 ;;
    esac
    export PYTHONPATH="$NAVSIM_DEVKIT_ROOT:$LADRIVE_ROOT"
}

# Hydra override that makes configs/agent/*.yaml visible to the NAVSIM scripts
HYDRA_SEARCHPATH="hydra.searchpath=[pkg://navsim.planning.script.config.common,file://$LADRIVE_ROOT/configs]"
