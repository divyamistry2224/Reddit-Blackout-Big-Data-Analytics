from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

OUT = Path("outputs/final-divya")
FIG = Path("figures/final-divya")

df = pd.read_csv(
    OUT / "q3_monthly_concentration.csv"
)

n_months = df["month"].nunique()

coverage = df.groupby("subreddit")["month"].nunique()

df = df[
    df["subreddit"].isin(
        coverage[coverage == n_months].index
    )
].copy()

sizes = df.groupby("subreddit")["active_authors"].median()

df["median_authors"] = df["subreddit"].map(sizes)

df["community_size"] = pd.cut(
    df["median_authors"],
    bins=[99, 999, 9999, float("inf")],
    labels=["100-999", "1,000-9,999", "10,000+"]
)

summary = df.groupby(
    "community_size",
    observed=True
).agg(
    communities=("subreddit", "nunique"),
    observations=("subreddit", "size"),
    median_concentration=("top_1pct_share", "median"),
    mean_concentration=("top_1pct_share", "mean")
)

print("\nQ3 concentration by community size:")
print(summary.round(3).to_string())

summary.to_csv(
    OUT / "q3_community_size.csv"
)

fig, ax = plt.subplots(figsize=(9, 5))

summary["median_concentration"].plot.bar(ax=ax)

ax.set_xlabel("Median monthly active authors")
ax.set_ylabel("Median top 1% comment share (%)")
ax.set_title("Participation concentration by community size")

plt.xticks(rotation=0)
fig.tight_layout()

fig.savefig(
    FIG / "q3_community_size.png",
    dpi=180
)

plt.close(fig)

print("\nCommunity size analysis saved.")
