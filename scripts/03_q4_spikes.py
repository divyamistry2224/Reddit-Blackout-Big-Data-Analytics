from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from local_loader import load_completed

RESULT_DIR = Path("outputs/final-divya")
FIG_DIR = Path("figures/final-divya")

RESULT_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

daily, completed_months = load_completed("q4_daily")

daily = daily[
    ~daily["subreddit"].str.startswith("u_")
].copy()

selected = (
    daily.groupby("subreddit", as_index=False)["activity"]
    .sum()
    .sort_values(
        ["activity", "subreddit"],
        ascending=[False, True]
    )
    .head(500)["subreddit"]
)

daily = daily[
    daily["subreddit"].isin(selected)
].copy()

daily["date"] = pd.to_datetime(daily["date"])

assert not daily.duplicated(
    ["subreddit", "date"]
).any()

assert (
    daily["activity"]
    == daily["comments"] + daily["submissions"]
).all()

calendar = pd.date_range(
    "2023-06-01",
    pd.Period(completed_months[-1], freq="M").end_time.normalize(),
    freq="D"
)

communities = sorted(daily["subreddit"].unique())

complete_index = pd.MultiIndex.from_product(
    [communities, calendar],
    names=["subreddit", "date"]
)

panel = (
    daily
    .set_index(["subreddit", "date"])
    .reindex(complete_index, fill_value=0)
    .reset_index()
    .sort_values(["subreddit", "date"])
)

# Use the previous 28 days as the baseline.
grouped = panel.groupby("subreddit")["activity"]

panel["baseline_mean"] = grouped.transform(
    lambda s: s.shift(1).rolling(28, min_periods=28).mean()
)

panel["baseline_std"] = grouped.transform(
    lambda s: s.shift(1).rolling(28, min_periods=28).std()
)

panel["activity_ratio"] = (
    panel["activity"]
    / panel["baseline_mean"].replace(0, np.nan)
)

panel["z_score"] = (
    (panel["activity"] - panel["baseline_mean"])
    / panel["baseline_std"].replace(0, np.nan)
)

panel["eligible_baseline"] = (
    (panel["date"] >= pd.Timestamp("2023-08-01"))
    &
    (panel["baseline_mean"] >= 20)
    & (panel["baseline_std"] > 0)
)

panel["is_spike"] = (
    panel["eligible_baseline"]
    & (panel["activity"] >= 100)
    & (panel["activity_ratio"] >= 2)
    & (panel["z_score"] > 3)
)

spikes = panel.loc[panel["is_spike"]].copy()

cross_daily = (
    panel.groupby("date")
    .agg(
        total_activity=("activity", "sum"),
        eligible_communities=("eligible_baseline", "sum"),
        spiking_communities=("is_spike", "sum")
    )
)

cross_daily["spiking_share_pct"] = (
    100 * cross_daily["spiking_communities"]
    / cross_daily["eligible_communities"].replace(0, np.nan)
)

detectable = cross_daily[
    cross_daily["eligible_communities"] > 0
].copy()

# Focus on dates with unusually widespread spikes.
threshold = detectable["spiking_communities"].quantile(0.95)

candidates = (
    detectable[
        (detectable["spiking_communities"] >= threshold)
        & (detectable["spiking_communities"] >= 3)
    ]
    .sort_values(
        ["spiking_communities", "spiking_share_pct"],
        ascending=False
    )
)

panel.to_csv(
    RESULT_DIR / "q4_daily_selected_communities.csv",
    index=False
)

spikes.to_csv(
    RESULT_DIR / "q4_individual_spikes.csv",
    index=False
)

cross_daily.to_csv(
    RESULT_DIR / "q4_cross_subreddit_spikes.csv"
)

candidates.to_csv(
    RESULT_DIR / "q4_candidate_dates.csv"
)

# Daily activity and simultaneous spikes.
fig, axes = plt.subplots(
    2, 1, figsize=(13, 8), sharex=True
)

axes[0].plot(
    cross_daily.index,
    cross_daily["total_activity"] / 1e6
)

axes[0].set_ylabel("Activity (millions)")
axes[0].set_title("Daily activity across selected communities")
axes[0].grid(alpha=0.2)

axes[1].plot(
    detectable.index,
    detectable["spiking_communities"]
)

axes[1].axhline(
    threshold,
    color="red",
    linestyle="--",
    label="95th percentile"
)

axes[1].set_ylabel("Spiking communities")
axes[1].set_xlabel("Date")
axes[1].set_title("Simultaneous community activity spikes")
axes[1].legend()
axes[1].grid(alpha=0.2)

fig.autofmt_xdate()
fig.tight_layout()

fig.savefig(
    FIG_DIR / "q4_cross_subreddit_spikes.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

# Dates selected for further investigation.
top = candidates.head(10).sort_values(
    "spiking_communities"
)

fig, ax = plt.subplots(figsize=(10, 5))

ax.barh(
    top.index.strftime("%Y-%m-%d"),
    top["spiking_communities"]
)

ax.set_xlabel("Number of spiking communities")
ax.set_title("Dates with the most simultaneous spikes")
ax.grid(axis="x", alpha=0.2)

fig.tight_layout()

fig.savefig(
    FIG_DIR / "q4_top_spike_dates.png",
    dpi=180,
    bbox_inches="tight"
)

plt.close(fig)

print("\nCommunities:", len(communities))
print("Days:", len(calendar))
print("Community-day observations:", len(panel))
print("Individual spikes:", len(spikes))
print("Detectable days:", len(detectable))
print("95th percentile threshold:", threshold)
print("Candidate dates:", len(candidates))

print("\nTop 10 candidate dates:")
print(candidates.head(10).round(2).to_string())

print("\nQ4 results saved.")
