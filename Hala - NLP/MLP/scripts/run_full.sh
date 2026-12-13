#!/bin/bash
# Full run of the NLP/ML notebook. Safe to re-run: every expensive step is cached per month and skipped if done.
cd ~/reddit-nlp-ml
export REDDIT_LOCAL_OUT=$HOME/reddit-nlp-ml/results_nlp_ml
.venv/bin/papermill reddit_nlp_ml.ipynb reddit_nlp_ml_executed.ipynb --log-output --request-save-on-cell-execute -k python3 > run_full.log 2>&1
echo "RUN_EXIT=$?" >> run_full.log
