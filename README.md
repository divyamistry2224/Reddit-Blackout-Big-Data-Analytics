# What Really Changed on Reddit After the Blackout, and What Only Looks Like It Changed?

**DATS 6450 Project · Group 8** - Chinaza Belolisa, Hala Abualtayeb, Divya Mistry

## Combined team report

Run commands from the repository root. Notebooks locate the root automatically. See [figures](figures/) and [tables](outputs/tables/) by question, [summary](outputs/summary/), [model experiments](outputs/model_experiments/), [executed notebook](outputs/executed-notebooks/) and [logs](outputs/logs/). Older results with matching filenames are retained under `early/` or `report/`.

For cluster deployment, place the checkout at `~/reddit-nlp-ml` on the Ubuntu driver and run the launchers with Bash.

[Download the combined report (HTML)](https://github.com/divyamistry2224/Reddit-Blackout-Big-Data-Analytics/raw/refs/heads/main/final-report-draft.html) · [View the Quarto source](final-report-draft.qmd)

Open the downloaded file in a browser to explore the team’s exploratory analysis, natural language processing, and machine learning results. This version is a draft.

## The Story

In June 2023, about a third of Reddit's active communities went dark to protest changes to Reddit's API pricing. Most came back within days, and by late summer they looked just like the communities that had stayed open.

The same moment also changed the data. The archive we use changed when it collected items: June 2023 items were captured about 72 days after posting, and from August 2023 on, almost immediately. As a result, measured deletion rates, scores and comment counts shifted for reasons that have nothing to do with how people behaved.

**Telling real changes in behaviour apart from changes in measurement is the heart of this project.** For each finding, we ask whether it reflects something users did or only how and when the archive recorded it.

## Data

| | |
|---|---|
| Source | Complete archive of public Reddit comments and submissions |
| Period | June 2023 – July 2024 (14 months, with only 11 days before the June 12 blackout) |
| Comments | 3,680 Parquet files, 369.6 GiB |
| Submissions | 575 Parquet files, 76.3 GiB |
| Processing | Apache Spark on AWS EC2, including a Spark standalone cluster for the heaviest jobs |

## Research Questions

**Exploratory Data Analysis**

1. How do engagement patterns (posts per hour, comments per post, time-to-first-comment) vary by time of day, day of week, and subreddit category (news, hobbies, gaming, support, memes)?
2. What is the relationship between a submission's score and its number of comments, and which subreddits have high comment-to-upvote ratios that suggest debate rather than agreement?
3. How concentrated is participation? What share of comments come from the top 1% of authors in each subreddit, and how does that concentration change month to month across the 14-month window?
4. Can we detect world events (elections, wars, product launches, sports finals) purely from spikes in cross-subreddit activity?
5. How did daily activity in subreddits that went dark in June 2023 recover over the following months, and how long did each community take to reach a stable level?
6. How have rates of `[removed]` and `[deleted]` content changed over time, and do spikes in removals line up with drops in community activity?

**Natural Language Processing**

7. What topics dominated discussion of Reddit itself, and how did sentiment toward the platform evolve month by month?
8. How does the tone of comments (toxicity, politeness, sarcasm) differ across subreddits, and does it correlate with score or controversiality?
9. How did discussion of AI tools such as ChatGPT spread from technology subreddits into everyday communities (teaching, writing, art, careers), and did the sentiment change along the way?
10. What linguistic features of titles (questions, numbers, emotional words, length) are associated with high-engagement posts?
11. How do the same news events get framed differently across ideologically distinct subreddits?
12. How often did users mention alternative platforms (Lemmy, Kbin, Discord, Bluesky) over time, and did subreddits with more migration talk see larger activity declines in the months that followed?

**Machine Learning and Statistical Modeling**

13. Can we predict whether a submission will go viral (top 5% score in its subreddit) using only its title, posting time, and the first hour of activity?
14. Can we predict which comments will be controversial or heavily downvoted before votes accumulate?
15. Can we cluster users into behavioral archetypes (lurker-commenters, power posters, cross-community bridgers, one-time visitors, likely bots) based on activity patterns?
16. Can we forecast subreddit health, predicting which communities will grow, plateau, or decline over the next quarter from early signals such as distinct-commenter counts and reply depth?
17. Can we detect bot or coordinated accounts from posting cadence, text similarity, and timing patterns?
18. Can we predict whether a commenter will comment again in the same subreddit within 30 days based on the replies and votes their comment received?

## How We Separate Real Change from Measurement Change

We keep a month-by-month record of what the data can actually measure: the collection delay, the deletion rate and whether scores look settled (at least 1% of posts reaching a score of 100). Scores for August–October 2023 were captured at posting time and never had a chance to accumulate, so any question about votes uses only the valid months, mainly November 2023 onward. The frozen months then serve as a placebo test. A relationship involving votes that appears in valid months and disappears in frozen ones depends on votes that were really measured, while one that appears in both is suspect.

For the blackout itself, subreddits that went dark are always compared with similar-sized subreddits that stayed open, so any platform-wide change in collection affects both groups equally. Some users also replaced their old comments with protest text, and these overwrites survive in the June data only because it was collected late, so we detect and exclude them. Finally, every analysis applies the same cleaning rules, dropping bots, moderator posts, `[deleted]` authors and removed or deleted text, so results can be compared across questions.

## Core Findings: The Blackout and Its Aftermath

**The recovery was real and fast.** On June 12, 2023, 3,028 of 9,339 active subreddits (32%) went dark, most of them for about three days. By August–September 2023 they were back at the same level as the subreddits that had stayed open (0.98 vs. 1.01 of their baseline).

**But how long a community stayed dark mattered.** Through July 2024, subreddits that were dark for more than 14 days ran a median of 13% below similar-sized open subreddits, while those that kept to the planned 48 hours ran about 7% above them. Each doubling of the days dark meant roughly 16.5% less activity (p < 0.001). Because comment counts do not depend on when votes were collected, this is a real change in behaviour.

**The drop in deletions is mostly a measurement artifact.** The deleted-comment rate fell from about 3.3% in June to 0.6% by August 2023, in exactly the months when the collection delay disappeared. Users had less time to delete content before it was archived, not less reason to. Weeks with removal spikes showed only small, short-lived dips in activity.

**Participation became slightly more concentrated, slowly.** Across 17,630 communities tracked in all 14 months, the median share of comments written by the top 1% of authors rose from 14.1% in June 2023 to 14.9% in July 2024, and 57% of communities became more concentrated. Large communities are more concentrated than small ones (19.0% for those with 10,000+ authors against 12.9% for those with 100–999). The shift looks real but gradual, and because June is not a clean pre-blackout baseline, it cannot be attributed to the blackout.

**Reddit talked about itself, and then moved on.** Discussion of Reddit peaked in June 2023 at 1.6 times its 2024 level, a real spike in attention. Mentions of alternative platforms such as Lemmy and Kbin spiked at the same time and faded within weeks, and subreddits with more migration talk did not end up any less active (Spearman ≈ 0). The protest overwrites, by contrast, made up 0.2% of June's platform talk and vanished from November 2023 on, which marks them as an artifact of late collection.

**Tone is linked to votes only where votes were measured.** Toxicity has a small relationship with score in months whose scores are valid, and that relationship disappears in the frozen months, which is what we would expect if the link is real.

## Supporting Analyses

These analyses support the main story or give context. 

**What drives engagement.** Subreddit category matters more than posting time. Between 20% of support posts and 63% of news posts get no reply, and bots must be filtered out, or AutoModerator makes first replies look almost instant. Score and comment count are moderately correlated (Spearman ρ = 0.44) in valid months and close to zero in frozen ones. Titles phrased as questions are more likely to reach high engagement in their subreddit (11.5% against 7.3%), emotional words help a little and title length barely matters. Viral posts can be predicted before votes come in, mostly from first-hour activity (average precision 0.30 against a 0.06 base rate), although the labels are only usable in months whose scores are valid. Controversial comments are much harder to predict at posting time, with an average precision of 0.054 against a 0.024 base rate.

**Events and conversations.** Once the blackout is kept out of the baselines, 22 dates show unusually many communities spiking at once. Post titles tie the top dates to topical events rather than major world news, such as the Starfield release on August 31, 2023 and Pokémon GO Fest on July 14, 2024, which each lifted 18 communities. Spikes on the same day are usually unrelated, a reminder that coinciding in time is not enough to explain a change in activity. When the same news event is discussed across left-leaning, right-leaning and general-news subreddits, sentiment differs far more between events than between sides, with groups at most 5.3 points apart within any one event. AI tools were discussed mostly in technology communities, where the rate fell 32% between June 2023 and July 2024, and there was no steady spread into everyday communities such as art, writing and careers.

**Users and communities.** Clustering 87,155 authors from March 2024 produced six behavioural types, dominated by occasional commenters (39%) and occasional submitters (21%), alongside a small group of cross-community power contributors (9%) who post a median of 69 comments across 17 communities a month. Accounts with bot-like names behave much like everyone else (ROC AUC 0.66), and identical text posted by many accounts points mainly to spam campaigns rather than coordinated posting. For newcomers, a reply matters more than upvotes. 41% comment again in the same subreddit within 30 days, rising from 35% with no reply to 56% after a single reply. Looking ahead, a random forest predicts whether a community will grow, stay stable or decline over the next three months better than a baseline (macro F1 0.44 against 0.20), with recent comment growth as the strongest signal.

## Methods

All processing runs in PySpark on AWS EC2, with partition pruning by month and per-month Parquet caches so that long jobs can resume where they stopped. The text analysis uses VADER and RoBERTa for sentiment, transformer classifiers for toxicity, politeness and sarcasm, NMF topic models and dictionary themes, weighted log-odds to find the words that set groups apart, and TF-IDF keywords. The models include logistic regression, gradient-boosted trees, random forests, K-means clustering and fixed-effects regression, built with Spark ML and scikit-learn, along with RoBERTa text embeddings for comments.

## Reproducibility

**Environment.** The analysis needs Java 17 or later, Python 3.11 and an AWS account. The large-scale processing ran in PySpark on AWS EC2, and the smaller aggregated tables were analysed locally. To set up the core environment:

```bash
uv venv -p 3.11 .venv
source .venv/bin/activate
uv pip install "pyspark==4.0.1" pandas numpy pyarrow matplotlib scipy scikit-learn vaderSentiment s3fs ipykernel nbconvert
```

**Data access.** The raw data is read directly from `s3://adg-reddit-data/parquet/` in `us-east-1`. The bucket is requester-pays, so reads are billed to your AWS account and you need credentials that the default AWS provider chain can find. `notebooks/setup/data-download.ipynb` shows how to copy the dataset into your own bucket instead.

**Running the analysis.** Everything runs from the repository root.

- The EDA notebooks (`notebooks/eda/eda-hala.ipynb`, `notebooks/eda/eda-divya.ipynb`, `notebooks/eda/eda-chinaza.ipynb`) and the NLP and modeling notebooks (`notebooks/nlp/nlp-q11-framing.ipynb`, `notebooks/nlp/nlp-q12-migration.ipynb`, `notebooks/ml/ml-q17-bots.ipynb`, `notebooks/ml/ml-q18-newcomer-return.ipynb`) run top to bottom in Jupyter.
- The extended concentration and spike analyses run as numbered scripts in `scripts/data/` and `scripts/analysis/`, starting with `python scripts/data/01_aggregate_reddit.py`, which builds the monthly aggregates on EC2.
- The blackout, tone, virality and controversy analyses live in `notebooks/combined/reddit_nlp_ml.ipynb`. They run on a single machine with `bash scripts/reddit_nlp_ml/run_full.sh` or on a Spark standalone cluster with `bash scripts/reddit_nlp_ml/cluster.sh up` followed by `bash scripts/reddit_nlp_ml/run_cluster.sh`.
- The report is rendered with `quarto render eda-report.qmd`.
