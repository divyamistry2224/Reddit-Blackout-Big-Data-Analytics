from pathlib import Path
import pandas as pd

out = Path("outputs/final-divya")

monthly = pd.read_csv(out / "q3_monthly_summary.csv")
sizes = pd.read_csv(out / "q3_community_size.csv")

lines = [
    "# Q3. Concentration of Commenting Among the Top 1% of Authors",
    "",
    "Authors are ranked by monthly comment count within each "
    "subreddit. Concentration is measured as the share of "
    "comments contributed by the top 1% of authors, rounded up.",
    "",
    "Communities must have at least 100 eligible authors in "
    "every analyzed month. User-profile communities and "
    "identified predominantly NSFW communities are excluded.",
    "",
    f"The current analysis covers {len(monthly)} months.",
    "",
    "| Month | Communities | Median share | Mean share |",
    "|---|---:|---:|---:|"
]

for _, r in monthly.iterrows():
    lines.append(
        f"| {str(r['month'])[:7]} | "
        f"{int(r['subreddits']):,} | "
        f"{r['median_share_pct']:.2f}% | "
        f"{r['mean_share_pct']:.2f}% |"
    )

lines.extend([
    "",
    "![Monthly concentration](figures/final-divya/q3_monthly_trend.png)",
    "",
    "## Concentration by community size",
    "",
    "| Community size | Communities | Median concentration |",
    "|---|---:|---:|"
])

for _, r in sizes.iterrows():
    lines.append(
        f"| {r['community_size']} | "
        f"{int(r['communities']):,} | "
        f"{r['median_concentration']:.2f}% |"
    )

lines.extend([
    "",
    "![Concentration by community size](figures/final-divya/q3_community_size.png)",
    "",
    "The results show how participation is concentrated "
    "among a small proportion of active contributors.",
    "",
    "June collection delays and blackout-related disruptions "
    "limit causal interpretations of temporal changes. "
    "NSFW classification is based on available submission "
    "statistics rather than complete historical labels."
])

Path("submission/q3-report.qmd").write_text(
    "\n".join(lines) + "\n"
)

print("Q3 report section created.")
