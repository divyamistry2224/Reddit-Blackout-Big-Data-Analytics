from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.ensemble import RandomForestClassifier
from sklearn.dummy import DummyClassifier
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    balanced_accuracy_score,
    f1_score
)

DATA = Path("data/divya_features")
OUT = Path("outputs/final-divya")
FIG = Path("figures/final-divya")

OUT.mkdir(parents=True, exist_ok=True)
FIG.mkdir(parents=True, exist_ok=True)

from local_loader import load_completed

df, completed_months = load_completed("q3_monthly")

print("Available months:", completed_months)

df["month"] = pd.to_datetime(df["month"])

df = df[
    ~df["subreddit"].str.startswith("u_")
].copy()

# Retain communities eligible in at least one month.
# Keep their other monthly records for historical
# features and future activity labels.

eligible_names = df.loc[
    df["active_authors"] >= 100,
    "subreddit"
].unique()

df = df[
    df["subreddit"].isin(eligible_names)
].copy()

print("Candidate communities:", len(eligible_names))

df = df.sort_values(["subreddit", "month"])

# Keep only consecutive monthly observations.
months = pd.date_range(
    df["month"].min(),
    df["month"].max(),
    freq="MS"
)

panel = df.set_index(["subreddit", "month"])

assert not panel.index.duplicated().any()

panel = panel.reindex(
    pd.MultiIndex.from_product(
        [df["subreddit"].unique(), months],
        names=["subreddit", "month"]
    )
).reset_index()

g = panel.groupby("subreddit")

panel["previous_comments"] = g["total_comments"].shift(1)
panel["previous_authors"] = g["active_authors"].shift(1)

panel["comment_growth"] = (
    panel["total_comments"]
    / panel["previous_comments"].replace(0, np.nan)
    - 1
)

panel["author_growth"] = (
    panel["active_authors"]
    / panel["previous_authors"].replace(0, np.nan)
    - 1
)

panel["comments_per_author"] = (
    panel["total_comments"]
    / panel["active_authors"].replace(0, np.nan)
)

# Activity during the following three months.
future = pd.concat(
    [g["total_comments"].shift(-i) for i in [1, 2, 3]],
    axis=1
)

panel["future_comments"] = future.mean(
    axis=1, skipna=False
)

panel["future_growth"] = (
    panel["future_comments"]
    / panel["total_comments"].replace(0, np.nan)
    - 1
)

features = [
    "total_comments",
    "active_authors",
    "top_1pct_share",
    "comment_growth",
    "author_growth",
    "comments_per_author"
]

model_data = panel[
    panel["active_authors"] >= 100
].copy()

model_data = model_data.replace(
    [np.inf, -np.inf], np.nan
)

model_data = model_data.dropna(
    subset=features + ["future_growth"]
)

model_data["health"] = np.select(
    [
        model_data["future_growth"] > 0.10,
        model_data["future_growth"] < -0.10
    ],
    ["Growing", "Declining"],
    default="Stable"
)

# Use an out-of-time test set.
dates = sorted(model_data["month"].unique())

if len(dates) < 5:
    raise RuntimeError(
        "More consecutive months are needed for temporal validation."
    )

cutoff = pd.Timestamp(dates[-1])

train = model_data[
    model_data["month"] + pd.DateOffset(months=3)
    <= cutoff
]

test = model_data[
    model_data["month"] >= cutoff
]

assert not train.empty
assert not test.empty

X_train = train[features]
X_test = test[features]

y_train = train["health"]
y_test = test["health"]

model = RandomForestClassifier(
    n_estimators=150,
    max_depth=10,
    min_samples_leaf=20,
    class_weight="balanced",
    random_state=42,
    n_jobs=2
)

model.fit(X_train, y_train)
pred = model.predict(X_test)

baseline = DummyClassifier(strategy="most_frequent")
baseline.fit(X_train, y_train)

baseline_pred = baseline.predict(X_test)

print("Training observations:", len(train))
print("Testing observations:", len(test))
print("Test month:", cutoff)

print("\nBaseline macro F1:",
      f1_score(y_test, baseline_pred, average="macro"))

print("Random forest macro F1:",
      f1_score(y_test, pred, average="macro"))

print("Balanced accuracy:",
      balanced_accuracy_score(y_test, pred))

print("\nClassification report:")
print(classification_report(y_test, pred, zero_division=0))

labels = ["Declining", "Stable", "Growing"]

cm = confusion_matrix(y_test, pred, labels=labels)

fig, ax = plt.subplots(figsize=(7, 6))

ConfusionMatrixDisplay(
    cm, display_labels=labels
).plot(ax=ax, cmap="Blues")

ax.set_title("Subreddit health prediction")
fig.tight_layout()

fig.savefig(
    FIG / "q16_confusion_matrix.png",
    dpi=180
)

plt.close(fig)

importance = pd.Series(
    model.feature_importances_,
    index=features
).sort_values()

fig, ax = plt.subplots(figsize=(9, 5))

importance.plot.barh(ax=ax)

ax.set_xlabel("Feature importance")
ax.set_title("Predictors of future community activity")

fig.tight_layout()
fig.savefig(
    FIG / "q16_feature_importance.png",
    dpi=180
)

plt.close(fig)

importance.to_csv(OUT / "q16_feature_importance.csv")

results = test[["subreddit", "month", "health"]].copy()
results["prediction"] = pred

results.to_csv(
    OUT / "q16_predictions.csv",
    index=False
)


metrics = pd.DataFrame([
    ("months", len(completed_months)),
    ("candidate_communities", len(eligible_names)),
    ("training_observations", len(train)),
    ("testing_observations", len(test)),
    ("test_month", pd.Timestamp(cutoff).strftime("%Y-%m")),
    ("baseline_macro_f1",
     f1_score(y_test, baseline_pred, average="macro")),
    ("random_forest_macro_f1",
     f1_score(y_test, pred, average="macro")),
    ("balanced_accuracy",
     balanced_accuracy_score(y_test, pred))
], columns=["metric", "value"])

metrics.to_csv(
    OUT / "q16_model_metrics.csv",
    index=False
)

print("Q16 results saved.")
