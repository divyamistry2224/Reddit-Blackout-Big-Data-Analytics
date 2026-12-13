from pathlib import Path
import pandas as pd

OUT = Path("outputs/final-divya")

profiles = pd.read_csv(
    OUT / "q15_cluster_profiles.csv"
)

labels = {
    0: "Regular commenters",
    1: "Occasional commenters",
    2: "Cross-community power contributors",
    3: "Submission-focused contributors",
    4: "Occasional submitters",
    5: "Mixed casual contributors"
}

assert set(profiles["cluster"]) == set(labels), \
    "Unexpected cluster structure; review labels."

profiles["archetype"] = profiles["cluster"].map(labels)

profiles.to_csv(
    OUT / "q15_labeled_clusters.csv",
    index=False
)

print(profiles[
    ["cluster", "archetype", "user_months", "share_pct"]
].to_string(index=False))

print("Labeled cluster profiles saved.")
