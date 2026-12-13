from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer

DATA = Path("data/divya_features")
OUT = Path("outputs/final-divya")
FIG = Path("figures/final-divya")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

categories = {
    "chatgpt": "Technology",
    "openai": "Technology",
    "artificial": "Technology",
    "machinelearning": "Technology",
    "technology": "Technology",
    "programming": "Technology",
    "teachers": "Education",
    "professors": "Education",
    "education": "Education",
    "writing": "Writing",
    "writers": "Writing",
    "art": "Art",
    "artistlounge": "Art",
    "careerguidance": "Careers",
    "jobs": "Careers",
    "cscareerquestions": "Careers"
}

count_files = sorted(DATA.glob("q9_counts_*.csv"))
text_files = sorted(DATA.glob("q9_text_*.parquet"))

if not count_files or not text_files:
    raise RuntimeError("Q9 data has not been downloaded yet.")

frames = []

for path in count_files:
    frame = pd.read_csv(path)
    frame["month"] = path.stem.replace("q9_counts_", "")
    frames.append(frame)

counts = pd.concat(frames, ignore_index=True)
counts["category"] = counts["subreddit"].map(categories)

monthly = (
    counts.groupby(["month", "category"])
    .agg(
        total_comments=("total_comments", "sum"),
        ai_mentions=("ai_mentions", "sum")
    )
    .reset_index()
)

monthly["mentions_per_1000"] = (
    1000 * monthly["ai_mentions"]
    / monthly["total_comments"]
)

monthly.to_csv(
    OUT / "q9_monthly_mentions.csv",
    index=False
)

# Sentiment of comments mentioning AI tools.
text = pd.concat(
    [pd.read_parquet(f) for f in text_files],
    ignore_index=True
)

text["date"] = pd.to_datetime(text["date"])
text["month"] = text["date"].dt.strftime("%Y-%m")
text["category"] = text["subreddit"].map(categories)

analyzer = SentimentIntensityAnalyzer()

text["sentiment"] = text["body"].apply(
    lambda s: analyzer.polarity_scores(str(s))["compound"]
)

text["tone"] = "Neutral"

text.loc[text["sentiment"] >= 0.05, "tone"] = "Positive"
text.loc[text["sentiment"] <= -0.05, "tone"] = "Negative"

summary = (
    text.groupby(["month", "category"])
    .agg(
        sampled_comments=("sentiment", "size"),
        mean_sentiment=("sentiment", "mean"),
        median_sentiment=("sentiment", "median")
    )
    .reset_index()
)

summary.to_csv(
    OUT / "q9_sentiment_summary.csv",
    index=False
)

tone = pd.crosstab(
    [text["month"], text["category"]],
    text["tone"],
    normalize="index"
) * 100

tone.to_csv(OUT / "q9_sentiment_distribution.csv")

# Mention rates across categories.
fig, ax = plt.subplots(figsize=(11, 5))

for category, group in monthly.groupby("category"):
    ax.plot(
        group["month"],
        group["mentions_per_1000"],
        marker="o",
        label=category
    )

ax.set_title("AI discussion across Reddit communities")
ax.set_ylabel("AI-related comments per 1,000 comments")
ax.set_xlabel("Observed month")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "q9_ai_mentions.png",
    dpi=180
)
plt.close(fig)

# Sentiment comparison.
fig, ax = plt.subplots(figsize=(11, 5))

for category, group in summary.groupby("category"):
    ax.plot(
        group["month"],
        group["mean_sentiment"],
        marker="o",
        label=category
    )

ax.axhline(0, color="black", linestyle="--")
ax.set_title("Sentiment of comments mentioning AI tools")
ax.set_ylabel("Mean VADER compound score")
ax.set_xlabel("Observed month")
ax.legend()
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "q9_ai_sentiment.png",
    dpi=180
)
plt.close(fig)

print("\nAI mention rates:")
print(monthly.round(3).to_string(index=False))

print("\nSentiment summary:")
print(summary.round(3).to_string(index=False))

print("\nQ9 results saved.")
