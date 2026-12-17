#!/usr/bin/env bash

set -e

mkdir -p outputs/logs data/divya_features

run_task() {
    task="$1"
    month="$2"

    echo "Starting $task for $month at $(date)"

    python -u scripts/data/05_extract_features.py \
        --task "$task" \
        --month "$month" \
        > "outputs/logs/${task}_${month}.log" 2>&1

    echo "Completed $task for $month at $(date)"
}

run_task q10 2024-03
run_task q9 2024-03
run_task q15 2024-03

run_task q10 2023-11
run_task q10 2024-07

run_task q9 2023-06
run_task q9 2024-07

echo "Feature extraction completed."
