# Reddit Activity Analysis - Group 8

## Research Questions

- Q3: Comment concentration among the top 1% of authors.
- Q4: Simultaneous activity spikes across communities.
- Q9: AI-related discussions and sentiment.
- Q10: Linguistic features and post engagement.
- Q15: User behavioral clustering.
- Q16: Subreddit health forecasting.

## Computational Environment

Large-scale data processing was performed on AWS EC2
using PySpark and requester-pays Amazon S3.

Aggregated datasets were transferred locally for NLP,
machine learning, statistical analysis and visualization.

## Dependencies

Python, PySpark, Pandas, NumPy, PyArrow, scikit-learn,
VADER Sentiment, Matplotlib, nbformat and nbclient.

## Analysis Scripts

| Script | Purpose |
|---|---|
| 01_aggregate_reddit.py | Monthly and daily aggregation |
| 02_q3_concentration.py | Comment concentration |
| 03_q4_spikes.py | Activity spike detection |
| 04_q4_nlp.py | Event verification using post titles |
| 05_extract_features.py | NLP and ML feature extraction |
| 06_q16_health.py | Community health forecasting |
| 07_export_aggregates.sh | Export cached aggregates |
| 08_q9_ai_sentiment.py | AI discussion and sentiment |
| 09_q10_title_features.py | Title feature analysis |
| 10_q15_user_clustering.py | Behavioral clustering |
| 12_q3_community_size.py | Concentration by community size |

## Notebooks

- notebooks/eda/eda-divya.ipynb
- notebooks/nlp/nlp-q9-ai-sentiment.ipynb
- notebooks/nlp/nlp-q10-title-engagement.ipynb
- notebooks/ml/ml-q15-user-clustering.ipynb
- notebooks/ml/ml-q16-subreddit-health.ipynb

## Outputs

Analytical tables are stored in outputs/tables/.
Visualizations are stored in figures/.

Raw Reddit records, credentials and private keys
are excluded from the repository.

## Limitations

Analyses use available completed monthly aggregates
and selected deterministic samples. Collection delays,
blackout-related disruptions and sampled NLP coverage are considered when interpreting results.

## Results and Data Coverage

| Question | Results |
|---|---|
| Q3 | 14 months; 17,630 matched communities |
| Q4 | 14 months; 22 candidate dates; six dates analyzed with NLP |
| Q9 | June 2023, March 2024 and July 2024 |
| Q10 | 79,966 sampled submissions |
| Q15 | 87,155 authors; six clusters |
| Q16 | 213,492 training and 34,866 testing observations |

Random Forest macro F1: 0.4383.
Majority-class baseline macro F1: 0.1972.

All five notebooks were executed successfully.
The HTML report was rendered using Quarto.

## Reproducibility

Install dependencies from requirements-divya.txt.

AWS extraction requires PySpark, AWS credentials
and requester-pays S3 access.

Cached datasets are required to recompute results.

Q3 and Q4 cover all 14 months from June 2023 through July 2024.
Q16 uses comment activity as a health proxy
and does not include reply depth.

## Running the Analysis

Execute commands from the repository root.

### Local Environment

    python -m pip install -r requirements-divya.txt

### AWS Aggregation

    python scripts/data/01_aggregate_reddit.py --task both

Example monthly aggregation:

    python scripts/data/01_aggregate_reddit.py --task q3 --month 2024-02

### AWS Feature Extraction

    python scripts/data/05_extract_features.py --task q9 --month 2023-06
    python scripts/data/05_extract_features.py --task q9 --month 2024-03
    python scripts/data/05_extract_features.py --task q9 --month 2024-07
    python scripts/data/05_extract_features.py --task q10 --month 2023-11
    python scripts/data/05_extract_features.py --task q10 --month 2024-03
    python scripts/data/05_extract_features.py --task q10 --month 2024-07
    python scripts/data/05_extract_features.py --task q15 --month 2024-03

Transfer the completed cached datasets before running
the corresponding local analysis.

### Local Analysis

    python scripts/analysis/02_q3_concentration.py
    python scripts/analysis/12_q3_community_size.py
    python scripts/analysis/03_q4_spikes.py
    python scripts/analysis/08_q9_ai_sentiment.py
    python scripts/analysis/09_q10_title_features.py
    python scripts/analysis/10_q15_user_clustering.py
    python scripts/analysis/06_q16_health.py

After running Q4 spike detection locally, transfer
q4_candidate_dates.csv and q4_individual_spikes.csv
to outputs/tables/ on EC2.

Run the following command on AWS:

    python scripts/analysis/04_q4_nlp.py

Download the generated NLP outputs before reviewing
the representative titles and labeling shared events.

The notebooks contain optional executable script calls.
Cloud and local recomputation are disabled by default.

### Report Rendering

    python scripts/analysis/22_integrate_report.py
    quarto render final-report-draft.qmd --to html




## Complete Data Reproduction Workflow

### AWS Environment

The cloud environment used Python 3.12, PySpark 4.3.0,
Hadoop 3.5.0, Java and the AWS CLI.

The source dataset is stored in requester-pays S3:

    s3://adg-reddit-data/parquet/

AWS credentials and appropriate bucket permissions
are required. Credentials are not included in this repository.

### Cached Aggregates

After running monthly aggregation on EC2:

    bash scripts/data/07_export_aggregates.sh

This downloads completed Parquet partitions and
_SUCCESS markers into data/aggregates/.

### Feature Extraction

Run on EC2:

    bash scripts/data/11_run_extraction.sh

Q10 extraction also generates subreddit-level NSFW
statistics for November 2023, March 2024 and July 2024.

Q3 pools these statistics and excludes communities
where at least 50% of observed submissions are NSFW.

### Transfer to Local Machine

From the local repository root, configure the SSH
hostname and remote project directory:

    REMOTE="your-ec2-ssh-alias"
    PROJECT="/path/to/remote/project"

    mkdir -p data

    scp -r "$REMOTE:$PROJECT/data/aggregates" data/
    scp -r "$REMOTE:$PROJECT/data/divya_features" data/

These intermediate datasets are excluded from Git.

### Final Q4 Event Analysis

After running local spike detection:

    scp outputs/tables/q04/q4_candidate_dates.csv "$REMOTE:$PROJECT/outputs/tables/q04/"
    scp outputs/tables/q04/q4_individual_spikes.csv "$REMOTE:$PROJECT/outputs/tables/q04/"

Run on EC2:

    python scripts/analysis/04_q4_nlp.py

Download the three NLP results to the local
outputs/tables/q04/ directory:

    for file in q4_nlp_keywords.csv q4_nlp_example_titles.csv q4_nlp_title_counts.csv; do
        scp "$REMOTE:$PROJECT/outputs/tables/q04/$file" outputs/tables/q04/
    done

Then generate the selected event evidence:

    python scripts/analysis/24_q4_event_evidence.py

The event labels are manually defined from keyword
and title inspection. Raw sampled titles remain local.

### Final Q15 Cluster Labels

After generating the cluster profiles:

    python scripts/analysis/25_q15_cluster_labels.py

Cluster labels describe the fitted March 2024 model
and should be reviewed if the model is retrained.

### Q16 Evaluation

The forecasting script automatically exports its
evaluation metrics, feature importance and predictions.

### Notebook Execution

Install the local dependencies and register the kernel:

    python -m pip install -r requirements-divya.txt

    python -m ipykernel install --user --name divya-project --display-name "Python (Divya Project)"

All five notebooks can display the committed analytical
tables and figures without AWS access.

Full analytical recomputation requires the intermediate
datasets described above.
