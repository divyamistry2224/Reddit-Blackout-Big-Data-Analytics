#!/bin/bash
# Full run of the NLP/ML notebook on the Spark cluster (start it with ./cluster.sh up). Resumes from the caches.
cd ~/reddit-nlp-ml
IP=$(hostname -I | awk '{print $1}')
export REDDIT_LOCAL_OUT=$HOME/reddit-nlp-ml/results_nlp_ml
export SPARK_MASTER=spark://$IP:7077 SHUFFLE_PARTITIONS=64 DRIVER_MEMORY=4g EXECUTOR_MEMORY=4g EXECUTOR_CORES=2
export PYSPARK_PYTHON=$HOME/reddit-nlp-ml/.venv/bin/python
.venv/bin/papermill reddit_nlp_ml.ipynb reddit_nlp_ml_executed.ipynb --log-output --request-save-on-cell-execute -k python3 > run_full.log 2>&1
echo "RUN_EXIT=$?" >> run_full.log
