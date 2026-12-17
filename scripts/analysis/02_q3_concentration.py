from pathlib import Path
import runpy

import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from local_loader import load_completed

RESULT_DIR = Path("outputs/tables/q03")
FIG_DIR = Path("figures/q03")

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

q3, completed_months = load_completed("q3_monthly")

q3 = q3[q3["active_authors"] >= 100].copy()

q3["month"] = pd.to_datetime(q3["month"])

q3 = q3[
    ~q3["subreddit"].str.startswith("u_")
].copy()

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "data"))
from nsfw_filter import get_nsfw_communities

excluded = get_nsfw_communities()

before = q3["subreddit"].nunique()

q3 = q3[
    ~q3["subreddit"].isin(excluded)
].copy()

after = q3["subreddit"].nunique()

print("NSFW communities excluded:", before - after)

assert not q3.duplicated(["subreddit", "month"]).any()
assert q3["top_1pct_share"].between(0, 100).all()

q3.to_csv(
    RESULT_DIR / "q3_monthly_concentration.csv",
    index=False
)

# Keep communities that appear in every month.
coverage = q3.groupby("subreddit")["month"].nunique()
matched_names = coverage[coverage == len(completed_months)].index

matched = q3[
    q3["subreddit"].isin(matched_names)
].copy()

assert not matched.empty

summary = (
    matched.groupby("month")
    .agg(
        subreddits=("subreddit", "nunique"),
        median_share_pct=("top_1pct_share", "median"),
        mean_share_pct=("top_1pct_share", "mean"),
        p25_share_pct=(
            "top_1pct_share", lambda s: s.quantile(0.25)
        ),
        p75_share_pct=(
            "top_1pct_share", lambda s: s.quantile(0.75)
        ),
    )
)

summary.to_csv(
    RESULT_DIR / "q3_monthly_summary.csv"
)

shares = matched.pivot(
    index="subreddit",
    columns="month",
    values="top_1pct_share"
)

comparison = pd.DataFrame({
    "june_2023": shares[pd.Timestamp("2023-06-01")],
    "july_2024": shares[pd.Timestamp(completed_months[-1] + "-01")]
})

comparison["change_pp"] = (
    comparison["july_2024"]
    - comparison["june_2023"]
)

comparison.to_csv(
    RESULT_DIR / "q3_monthly_comparison.csv"
)

# Monthly concentration trend.
fig, ax = plt.subplots(figsize=(12, 5))

ax.plot(
    summary.index,
    summary["median_share_pct"],
    marker="o",
    label="Median"
)

ax.fill_between(
    summary.index,
    summary["p25_share_pct"],
    summary["p75_share_pct"],
    alpha=0.2,
    label="Interquartile range"
)

ax.set_title("Monthly concentration of Reddit comments")
ax.set_ylabel("Comments from top 1% of authors (%)")
ax.set_xlabel("Month")
ax.grid(alpha=0.2)
ax.legend()

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    FIG_DIR / "q3_monthly_trend.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

# Change in concentration across communities.
fig, ax = plt.subplots(figsize=(10, 5))

ax.hist(
    comparison["change_pp"],
    bins=40,
    edgecolor="white"
)

ax.axvline(0, color="black", linestyle="--")
ax.set_title("Change in participation concentration")
ax.set_xlabel("July 2024 minus June 2023 (percentage points)")
ax.set_ylabel("Number of subreddits")

fig.tight_layout()

fig.savefig(
    FIG_DIR / "q3_concentration_change.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("\nMonthly concentration:")
print(summary.round(2).to_string())

print("\nMatched communities:", len(matched_names))
print("Eligible subreddit-month observations:", len(q3))
print("Matched subreddit-month observations:", len(matched))
print(
    "Median concentration change:",
    round(comparison["change_pp"].median(), 2),
    "percentage points"
)
print(
    "Communities with increased concentration:",
    round(100 * (comparison["change_pp"] > 0).mean(), 2),
    "%"
)

print("Q3 results saved.")
