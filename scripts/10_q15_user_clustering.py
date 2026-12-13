from pathlib import Path

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.decomposition import PCA

DATA = Path("data/divya_features")
OUT = Path("outputs/final-divya")
FIG = Path("figures/final-divya")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

files = sorted(DATA.glob("q15_users_*.parquet"))

if not files:
    raise RuntimeError("Q15 user data is not available yet.")

frames = []

for path in files:
    frame = pd.read_parquet(path)
    frame["month"] = path.stem.replace("q15_users_", "")
    frames.append(frame)

users = pd.concat(frames, ignore_index=True)

users["total_activity"] = (
    users["comments"] + users["submissions"]
)

users = users[
    users["total_activity"] > 0
].copy()

users["submission_share"] = (
    users["submissions"] / users["total_activity"]
)

users["activity_per_day"] = (
    users["total_activity"]
    / users["active_days"].clip(lower=1)
)

# Log transformation reduces the effect of extreme activity.
features = [
    "comments",
    "submissions",
    "active_days",
    "distinct_communities",
    "submission_share",
    "activity_per_day"
]

X = users[features].copy()

for col in features:
    if col != "submission_share":
        X[col] = np.log1p(X[col])

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Compare different cluster counts.
scores = []

for k in range(3, 7):
    model = KMeans(
        n_clusters=k,
        random_state=42,
        n_init=10
    )

    labels = model.fit_predict(X_scaled)

    score = silhouette_score(
        X_scaled,
        labels,
        sample_size=min(5000, len(users)),
        random_state=42
    )

    scores.append({
        "k": k,
        "silhouette": score,
        "inertia": model.inertia_
    })

evaluation = pd.DataFrame(scores)

evaluation.to_csv(
    OUT / "q15_cluster_evaluation.csv",
    index=False
)

best_k = int(
    evaluation.loc[
        evaluation["silhouette"].idxmax(), "k"
    ]
)

model = KMeans(
    n_clusters=best_k,
    random_state=42,
    n_init=10
)

users["cluster"] = model.fit_predict(X_scaled)

# Summarize clusters using the original feature values.
profiles = users.groupby("cluster")[features].median()

profiles["user_months"] = (
    users.groupby("cluster").size()
)

profiles["share_pct"] = (
    100 * profiles["user_months"] / len(users)
)

profiles.to_csv(
    OUT / "q15_cluster_profiles.csv"
)

print("Unique authors:", users["author_id"].nunique())
print("User-month observations:", len(users))
print("Months:", sorted(users["month"].unique()))

print("\nCluster evaluation:")
print(evaluation.round(4).to_string(index=False))

print("\nSelected clusters:", best_k)

print("\nCluster profiles:")
print(profiles.round(2).to_string())

# Visualize the silhouette scores.
fig, ax = plt.subplots(figsize=(8, 5))

ax.plot(
    evaluation["k"],
    evaluation["silhouette"],
    marker="o"
)

ax.set_xlabel("Number of clusters")
ax.set_ylabel("Silhouette score")
ax.set_title("Choosing the number of user clusters")
ax.set_xticks(evaluation["k"])
ax.grid(alpha=0.2)

fig.tight_layout()
fig.savefig(
    FIG / "q15_cluster_selection.png",
    dpi=180
)

plt.close(fig)

# Two-dimensional PCA visualization.
pca = PCA(n_components=2)
components = pca.fit_transform(X_scaled)

plot_data = pd.DataFrame({
    "PC1": components[:, 0],
    "PC2": components[:, 1],
    "cluster": users["cluster"].to_numpy()
})

plot_data = plot_data.sample(
    n=min(10000, len(plot_data)),
    random_state=42
)

fig, ax = plt.subplots(figsize=(9, 6))

for cluster, group in plot_data.groupby("cluster"):
    ax.scatter(
        group["PC1"],
        group["PC2"],
        s=8,
        alpha=0.35,
        label=f"Cluster {cluster}"
    )

ax.set_xlabel("Principal component 1")
ax.set_ylabel("Principal component 2")
ax.set_title("Reddit user activity clusters")
ax.legend()

fig.tight_layout()

fig.savefig(
    FIG / "q15_user_clusters.png",
    dpi=180
)

plt.close(fig)

fig, ax = plt.subplots(figsize=(8, 5))

profiles["share_pct"].plot.bar(ax=ax)

ax.set_xlabel("Cluster")
ax.set_ylabel("User-month observations (%)")
ax.set_title("Distribution of behavioral clusters")

plt.xticks(rotation=0)

fig.tight_layout()

fig.savefig(
    FIG / "q15_cluster_distribution.png",
    dpi=180
)

plt.close(fig)

print("\nQ15 results saved.")
