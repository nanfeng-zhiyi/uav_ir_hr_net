#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

export CACHE_FILE="${CACHE_FILE:-/gz-data/uav_ir_hrnet/data/dataset_cache/dataset_cache_frames_ws300_stride150_frames200_vv1.1.npz}"
export METHOD="${METHOD:-all}"
export FPS="${FPS:-30}"
export HR_MIN="${HR_MIN:-42}"
export HR_MAX="${HR_MAX:-180}"
export SUBJECTS="${SUBJECTS:-}"
export SESSIONS="${SESSIONS:-}"
export OUTPUT_DIR="${OUTPUT_DIR:-results/unsupervised}"

cd "$PROJECT_ROOT"

mkdir -p "$OUTPUT_DIR"

python baselines/run_unsupervised.py \
    --cache "$CACHE_FILE" \
    --method "$METHOD" \
    --fps "$FPS" \
    --hr-min "$HR_MIN" \
    --hr-max "$HR_MAX" \
    --output "$OUTPUT_DIR/results.json" \
    ${SUBJECTS:+--subjects $SUBJECTS} \
    ${SESSIONS:+--sessions $SESSIONS}
