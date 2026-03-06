#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"

export CACHE_FILE="${CACHE_FILE:-/gz-data/uav_ir_hrnet/data/dataset_cache/dataset_cache_frames_ws300_stride150_frames200_vv1.1.npz}"
export MODE="${MODE:-train_test}"
export FRAMES="${FRAMES:-300}"
export IN_CHANNELS="${IN_CHANNELS:-1}"
export BATCH_SIZE="${BATCH_SIZE:-8}"
export EPOCHS="${EPOCHS:-50}"
export LR="${LR:-0.001}"
export VAL_SPLIT="${VAL_SPLIT:-0.2}"
export PATIENCE="${PATIENCE:-10}"
export CKPT_DIR="${CKPT_DIR:-checkpoints/ibvpnet}"
export SUBJECTS="${SUBJECTS:-}"
export SESSIONS="${SESSIONS:-}"
export OUTPUT_RESULTS="${OUTPUT_RESULTS:-results/supervised/test_results.json}"
export TEST_CKPT="${TEST_CKPT:-}"

cd "$PROJECT_ROOT"

mkdir -p "$CKPT_DIR"
mkdir -p "$(dirname "$OUTPUT_RESULTS")"

if [[ "$MODE" == "train" ]] || [[ "$MODE" == "train_test" ]]; then
    python baselines/run_supervised.py train \
        --cache "$CACHE_FILE" \
        --frames "$FRAMES" \
        --in-channels "$IN_CHANNELS" \
        --batch-size "$BATCH_SIZE" \
        --epochs "$EPOCHS" \
        --lr "$LR" \
        --val-split "$VAL_SPLIT" \
        --patience "$PATIENCE" \
        --ckpt-dir "$CKPT_DIR" \
        ${SUBJECTS:+--subjects $SUBJECTS} \
        ${SESSIONS:+--sessions $SESSIONS} \
        ${MODE:+--test-after-train}
fi

if [[ "$MODE" == "test" ]] || [[ "$MODE" == "train_test" ]]; then
    TEST_CKPT="${TEST_CKPT:-$CKPT_DIR/best.pt}"
    python baselines/run_supervised.py test \
        --cache "$CACHE_FILE" \
        --frames "$FRAMES" \
        --in-channels "$IN_CHANNELS" \
        --batch-size "$BATCH_SIZE" \
        --ckpt "$TEST_CKPT" \
        --output "$OUTPUT_RESULTS" \
        ${SUBJECTS:+--subjects $SUBJECTS} \
        ${SESSIONS:+--sessions $SESSIONS}
fi
