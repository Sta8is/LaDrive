#!/bin/bash
# Build a metric cache (needed once per devkit and split before evaluation).
#   bash scripts/cache_metrics.sh v1 navtest              -> $METRIC_CACHE_NAVTEST_V1
#   bash scripts/cache_metrics.sh v2 navtest              -> $METRIC_CACHE_NAVTEST_V2
#   bash scripts/cache_metrics.sh v2 navhard_two_stage    -> $METRIC_CACHE_NAVHARD
# The v1 and v2 caches are not interchangeable. NUM_WORKERS sets the Ray worker threads (default 32).
set -euo pipefail
source "$(dirname "$0")/env.sh"
VERSION="${1:?usage: cache_metrics.sh v1|v2 navtest|navhard_two_stage}"; SPLIT="${2:?split}"
use_navsim "$VERSION"
case "$VERSION/$SPLIT" in
    v1/navtest) CACHE="$METRIC_CACHE_NAVTEST_V1" ;;
    v2/navtest) CACHE="$METRIC_CACHE_NAVTEST_V2" ;;
    v2/navhard_two_stage) CACHE="$METRIC_CACHE_NAVHARD" ;;
    *) echo "unsupported: $VERSION $SPLIT" >&2; exit 1 ;;
esac
python "$NAVSIM_DEVKIT_ROOT/navsim/planning/script/run_metric_caching.py" \
    train_test_split="$SPLIT" metric_cache_path="$CACHE" worker.threads_per_node="${NUM_WORKERS:-32}"
