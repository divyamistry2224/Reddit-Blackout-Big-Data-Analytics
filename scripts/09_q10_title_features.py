from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from scipy.stats import spearmanr
from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = Path("data/divya_features")
OUT = Path("outputs/final-divya")
FIG = Path("figures/final-divya")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

files = sorted(DATA.glob("q10_titles_*.parquet"))

if not files:
    raise RuntimeError("Q10 data has not been downloaded yet.")

posts = pd.concat(
    [pd.read_parquet(f) for f in files],
    ignore_index=True
)

posts["date"] = pd.to_datetime(posts["date"])

posts = posts[
    posts["date"] >= "2023-11-01"
].copy()

posts = posts.dropna(
    subset=["title", "num_comments"]
)

posts["month"] = posts["date"].dt.strftime("%Y-%m")

# Extract title features.
posts["word_count"] = posts["title"].str.split().str.len()
posts["has_question"] = posts["title"].str.contains(
    "?", regex=False
)
posts["has_number"] = posts["title"].str.contains(
    r"\d", regex=True
)
posts["has_exclamation"] = posts["title"].str.contains(
    "!", regex=False
)

analyzer = SentimentIntensityAnalyzer()

posts["sentiment"] = posts["title"].apply(
    lambda title: analyzer.polarity_scores(title)["compound"]
)

posts["emotional_title"] = posts["sentiment"].abs() >= 0.5

# Compare posts within the same subreddit and month.
groups = posts.groupby(["subreddit", "month"])

posts["group_size"] = groups["title"].transform("size")

posts = posts[posts["group_size"] >= 30].copy()

if posts.empty:
    raise RuntimeError("Not enough posts per subreddit-month.")

posts["engagement_rank"] = posts.groupby(
    ["subreddit", "month"]
)["num_comments"].rank(pct=True)

posts["high_engagement"] = posts["engagement_rank"] >= 0.90

features = [
    "has_question",
    "has_number",
    "has_exclamation",
    "emotional_title"
]

results = []

for feature in features:
    for value in [False, True]:
        subset = posts[posts[feature] == value]

        results.append({
            "feature": feature,
            "present": value,
            "posts": len(subset),
            "median_comments": subset["num_comments"].median(),
            "high_engagement_pct":
                100 * subset["high_engagement"].mean()
        })

summary = pd.DataFrame(results)

summary.to_csv(
    OUT / "q10_title_feature_summary.csv",
    index=False
)

comparison = summary.pivot(
    index="feature",
    columns="present",
    values="high_engagement_pct"
)

comparison.columns = ["Absent", "Present"]

comparison["difference_pp"] = (
    comparison["Present"] - comparison["Absent"]
)

comparison.to_csv(
    OUT / "q10_feature_comparison.csv"
)

# Title length and engagement.
rho, pvalue = spearmanr(
    posts["word_count"],
    posts["engagement_rank"]
)

print("Posts analyzed:", len(posts))
print("Communities:", posts["subreddit"].nunique())
print("Months:", sorted(posts["month"].unique()))

print("\nTitle feature comparison:")
print(comparison.round(3).to_string())

print("\nTitle length correlation:", round(rho, 4))
print("P-value:", pvalue)

pd.DataFrame([{
    "spearman_rho": rho,
    "p_value": pvalue,
    "n_posts": len(posts)
}]).to_csv(
    OUT / "q10_length_correlation.csv",
    index=False
)

fig, ax = plt.subplots(figsize=(9, 5))

comparison[["Absent", "Present"]].plot.barh(ax=ax)

ax.set_xlabel("High-engagement posts (%)")
ax.set_title("Title features and post engagement")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "q10_title_features.png",
    dpi=180
)

plt.close(fig)

posts["length_group"] = pd.cut(
    posts["word_count"],
    bins=[0, 5, 10, 20, 40, np.inf],
    labels=["1-5", "6-10", "11-20", "21-40", "41+"]
)

length_summary = posts.groupby(
    "length_group",
    observed=True
)["high_engagement"].mean() * 100

length_summary.to_csv(
    OUT / "q10_title_length.csv"
)

fig, ax = plt.subplots(figsize=(8, 5))

length_summary.plot.bar(ax=ax)

ax.set_xlabel("Words in title")
ax.set_ylabel("High-engagement posts (%)")
ax.set_title("Title length and engagement")

plt.xticks(rotation=0)

fig.tight_layout()

fig.savefig(
    FIG / "q10_title_length.png",
    dpi=180
)

plt.close(fig)

print("\nQ10 results saved.")
