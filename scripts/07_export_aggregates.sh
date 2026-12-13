#!/usr/bin/env bash

set -e

mkdir -p data/aggregates

aws s3 sync \
    s3://g41923931-datsbd-s2026/reddit/eda_cache/divya_final/ \
    data/aggregates/ \
    --exclude "*" \
    --include "*.parquet" \
    --include "_SUCCESS" \
    --only-show-errors

echo "Aggregates downloaded."
du -sh data/aggregates
