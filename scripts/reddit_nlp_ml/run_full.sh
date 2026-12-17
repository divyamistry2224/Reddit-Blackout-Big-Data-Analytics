#!/bin/bash
# Full run of the NLP/ML notebook. Safe to re-run: every expensive step is cached per month and skipped if done.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p outputs/{logs,executed-notebooks}
export REDDIT_LOCAL_OUT="$PWD/outputs"
.venv/bin/papermill notebooks/combined/reddit_nlp_ml.ipynb outputs/executed-notebooks/reddit_nlp_ml_executed.ipynb --log-output --request-save-on-cell-execute -k python3 > outputs/logs/run_full.log 2>&1
echo "RUN_EXIT=$?" >> outputs/logs/run_full.log
