#!/bin/bash
# Full run of the NLP/ML notebook on the Spark cluster (start it with ./cluster.sh up). Resumes from the caches.
cd "$(dirname "$0")/../.." || exit 1
mkdir -p outputs/{logs,executed-notebooks}
IP=$(hostname -I | awk '{print $1}')
export REDDIT_LOCAL_OUT="$PWD/outputs"
export SPARK_MASTER=spark://$IP:7077 SHUFFLE_PARTITIONS=64 DRIVER_MEMORY=4g EXECUTOR_MEMORY=4g EXECUTOR_CORES=2
export PYSPARK_PYTHON="$PWD/.venv/bin/python"
.venv/bin/papermill notebooks/combined/reddit_nlp_ml.ipynb outputs/executed-notebooks/reddit_nlp_ml_executed.ipynb --log-output --request-save-on-cell-execute -k python3 > outputs/logs/run_full.log 2>&1
echo "RUN_EXIT=$?" >> outputs/logs/run_full.log
