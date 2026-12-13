"""Q13 / Q14 model comparison and learning curves on the cached modelling tables.
"""
import json, re, sys, time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, SGDClassifier
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import GroupKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
WHICH = sys.argv[3] if len(sys.argv) > 3 else "all"
OUT.mkdir(parents=True, exist_ok=True)
TZ = "America/New_York"
EARLY = ["2023-06", "2023-07"]
TRAIN = ["2023-11", "2023-12", "2024-01", "2024-02", "2024-03", "2024-04"]
TEST = ["2024-05", "2024-06", "2024-07"]
RNG = np.random.default_rng(0)
T0 = time.time()


def log(*a):
    print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)


# Metrics
def evaluate(y, s):
    y, s = np.asarray(y), np.asarray(s)
    order = np.argsort(-s)
    out = {"n": len(y), "positives": int(y.sum()), "base_rate": y.mean(),
           "AP": average_precision_score(y, s), "ROC_AUC": roc_auc_score(y, s)}
    for top in (0.01, 0.05):
        k = max(1, int(top * len(y)))
        out[f"P@{int(top * 100)}%"] = y[order[:k]].mean()
        out[f"recall@{int(top * 100)}%"] = y[order[:k]].sum() / max(y.sum(), 1)
    out["AP_lift"] = out["AP"] / out["base_rate"]
    return out


def ap_ci(y, s, reps=300):
    """Bootstrap 95% CI of AP over test rows."""
    y, s = np.asarray(y), np.asarray(s)
    n, vals = len(y), []
    for _ in range(reps):
        i = RNG.integers(0, n, n)
        if y[i].sum():
            vals.append(average_precision_score(y[i], s[i]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


def ap_diff_ci(y, s1, s2, reps=300):
    """Paired bootstrap CI of AP(s2) - AP(s1): is a model change a real gain?"""
    y, s1, s2 = map(np.asarray, (y, s1, s2))
    n, vals = len(y), []
    for _ in range(reps):
        i = RNG.integers(0, n, n)
        if y[i].sum():
            vals.append(average_precision_score(y[i], s2[i]) - average_precision_score(y[i], s1[i]))
    return np.percentile(vals, [2.5, 97.5]).tolist()


# Models
def text_model():
    return make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), min_df=5, max_features=200_000, sublinear_tf=True, strip_accents="unicode"),
        SGDClassifier(loss="log_loss", alpha=2e-6, max_iter=60, tol=1e-4, random_state=0))


def hgb(**kw):
    p = dict(max_iter=400, learning_rate=0.08, max_leaf_nodes=63, l2_regularization=1.0,
             early_stopping=True, validation_fraction=0.1, random_state=0)
    p.update(kw)
    return HistGradientBoostingClassifier(**p)


def logit():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000, C=1.0))


ALT_MODELS = {
    "HGB (notebook)": lambda: hgb(),
    "HGB, slower + more trees": lambda: hgb(learning_rate=0.03, max_iter=1500, max_leaf_nodes=31, min_samples_leaf=50),
    "HGB, small + regularised": lambda: hgb(learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=100,
                                            l2_regularization=5.0),
    "HGB, class-balanced": lambda: hgb(class_weight="balanced"),
    "logistic regression": logit,
}


def add_text_score(tr, te, label, text_col, name):
    """Out-of-fold TF-IDF score for train (folds = months), full-fit score for test."""
    groups = tr.month.values
    oof = cross_val_predict(text_model(), tr[text_col].fillna(""), tr[label].values, groups=groups,
                            cv=GroupKFold(n_splits=min(5, len(set(groups)))), method="decision_function")
    tm = text_model().fit(tr[text_col].fillna(""), tr[label].values)
    tr, te = tr.copy(), te.copy()
    tr[name], te[name] = oof, tm.decision_function(te[text_col].fillna(""))
    return tr, te


def fit_score(make, tr, te, feats, label):
    m = make()
    if isinstance(m, HistGradientBoostingClassifier):
        m.fit(tr[feats], tr[label])
        return m.predict_proba(te[feats])[:, 1]
    med = tr[feats].median(numeric_only=True)
    m.fit(tr[feats].fillna(med), tr[label])
    return m.predict_proba(te[feats].fillna(med))[:, 1]


# Features
def lexical(text, prefix):
    t = text.fillna("")
    words = t.str.split()
    return pd.DataFrame({
        f"{prefix}_chars": t.str.len(),
        f"{prefix}_words": words.str.len(),
        f"{prefix}_question": t.str.contains(r"\?").astype(int),
        f"{prefix}_exclaim": t.str.count("!"),
        f"{prefix}_digits": t.str.contains(r"\d").astype(int),
        f"{prefix}_caps_share": words.apply(lambda w: np.mean([x.isupper() and len(x) > 1 for x in w]) if w else 0.0),
        f"{prefix}_you": t.str.count(r"(?i)\byou(r|'re)?\b"),
        f"{prefix}_first_person": t.str.count(r"(?i)\b(i|my|me|i'm)\b"),
        f"{prefix}_bracket_tag": t.str.contains(r"^\s*[\[\(]").astype(int),
    }, index=text.index)


def build_q13():
    Q = pd.read_parquet(DATA / "q13_table.parquet")
    for c in ["c1h_n", "c10m_n", "c1h_authors", "c1h_toplevel", "c1h_op_replies"]:
        Q[c] = Q[c].fillna(0)
    Q["no_comment_1h"] = Q.first_comment_min.isna().astype(int)
    Q["first_comment_min"] = Q.first_comment_min.fillna(61)
    local = pd.to_datetime(Q.created, unit="s", utc=True).dt.tz_convert(TZ)
    Q["hour"], Q["dow"] = local.dt.hour, local.dt.dayofweek
    Q["weekend"] = (Q.dow >= 5).astype(int)
    Q["is_self"] = Q.is_self.fillna(False).astype(int)
    Q["log_sub_size"] = np.log1p(Q.n_sub_month)
    Q = pd.concat([Q, lexical(Q.title, "title")], axis=1)
    tr_med = Q[Q.month.isin(TRAIN)].groupby("subreddit")[["c1h_n", "c1h_authors"]].median()
    for c in ["c1h_n", "c1h_authors"]:
        Q[c + "_rel"] = Q[c] / (Q.subreddit.map(tr_med[c]).fillna(Q[c].median()) + 1)
    Q["c1h_velocity"] = Q.c10m_n / (Q.c1h_n + 1)
    Q["viral"] = Q.viral.astype(int)
    time_f = ["hour", "dow", "weekend", "log_sub_size", "is_self"]
    title_f = [c for c in Q.columns if c.startswith("title_") and c != "title_score"]
    first_f = ["c1h_n", "c10m_n", "c1h_authors", "c1h_toplevel", "c1h_op_replies", "first_comment_min", "no_comment_1h",
               "c1h_n_rel", "c1h_authors_rel", "c1h_velocity"]
    return Q, {"full": ["title_score"] + title_f + time_f + first_f,
               "at posting (title + time)": ["title_score"] + title_f + time_f}


def build_q14():
    Q = pd.read_parquet(DATA / "q14_table.parquet")
    A = pd.read_parquet(DATA / "q14_author_month.parquet").sort_values(["author", "month"])
    g = A.groupby("author")
    for c in ["n", "n_valid", "n_contro", "n_neg"]:
        A["prior_" + c] = g[c].cumsum() - A[c]
    A["prior_contro_rate"] = A.prior_n_contro / A.prior_n_valid.replace(0, np.nan)
    A["prior_neg_rate"] = A.prior_n_neg / A.prior_n_valid.replace(0, np.nan)
    A["prior_log_n"] = np.log1p(A.prior_n)
    Q = Q.merge(A[["author", "month", "prior_log_n", "prior_contro_rate", "prior_neg_rate"]], on=["author", "month"], how="left")
    edit_re = re.compile(r"(?is)(^|\n|\s)(edit|eta|update)\s*\d*\s*:.*$")
    Q["has_url"], Q["has_quote"] = Q.has_url.astype(int), Q.has_quote.astype(int)
    Q["text"] = (Q.body.str.replace(edit_re, "", regex=True)
                 .str.replace(r"\[([^\]]*)\]\([^)]*\)", r"\1", regex=True)
                 .str.replace(r"https?://\S+|www\.\S+", " ", regex=True)
                 .str.replace("&gt;", ">").str.replace("&amp;", "&").str.replace(r"\s+", " ", regex=True).str.strip())
    Q["controversial"] = (Q.controversiality == 1).astype(int)
    Q["downvoted"] = (Q.score <= -5).astype(int)
    Q["either"] = Q[["controversial", "downvoted"]].max(axis=1)
    Q["is_reply"] = (~Q.is_top_level.fillna(True).astype(bool)).astype(int)
    Q["is_op"] = (Q.author == Q.post_author).astype(int)
    Q["log_secs_since_post"] = np.log1p((Q.created - Q.post_created).clip(lower=0))
    local = pd.to_datetime(Q.created, unit="s", utc=True).dt.tz_convert(TZ)
    Q["hour"], Q["dow"] = local.dt.hour, local.dt.dayofweek
    Q = pd.concat([Q, lexical(Q.text, "txt")], axis=1)
    prof = r"(?i)\b(fuck\w*|shit\w*|idiot\w*|stupid|moron\w*|dumb\w*|retard\w*|bitch\w*|ass(hole)?s?|clown\w*|pathetic)\b"
    Q["txt_profanity"] = Q.text.str.count(prof)
    Q["txt_negation"] = Q.text.str.count(r"(?i)\b(not|no|never|wrong|actually|but)\b")
    return Q


def sub_rates(Q, train_months):
    m = Q.month.isin(train_months)
    for lab in ["controversial", "downvoted"]:
        Q[f"sub_rate_{lab}"] = Q.subreddit.map(Q[m].groupby("subreddit")[lab].mean()).fillna(Q.loc[m, lab].mean())
    return Q


def q14_feats(Q, lab):
    txt = [c for c in Q.columns if c.startswith("txt_")] + ["has_url", "has_quote"]
    ctx = ["is_reply", "is_op", "log_secs_since_post", "hour", "dow"]
    auth = ["prior_log_n", "prior_contro_rate", "prior_neg_rate"]
    rate = f"sub_rate_{'downvoted' if lab == 'downvoted' else 'controversial'}"
    return ["text_score"] + txt + ctx + auth + [rate]


# Experiments
def run_q13():
    Q, sets = build_q13()
    log(f"Q13: {len(Q):,} posts; train {Q.month.isin(TRAIN).sum():,}, test {Q.month.isin(TEST).sum():,}")
    tr, te = Q[Q.month.isin(TRAIN)].reset_index(drop=True), Q[Q.month.isin(TEST)].reset_index(drop=True)
    tr, te = add_text_score(tr, te, "viral", "title", "title_score")
    log("title score done")
    res, scores = [], {}
    for set_name, feats in sets.items():
        for mname, make in ALT_MODELS.items():
            s = fit_score(make, tr, te, feats, "viral")
            scores[(set_name, mname)] = s
            res.append({"features": set_name, "model": mname, **evaluate(te.viral, s), "AP_CI": ap_ci(te.viral, s)})
            log("Q13", set_name, "|", mname, f"AP {res[-1]['AP']:.4f}")
    base = scores[("full", "HGB (notebook)")]
    for r in res:
        if r["features"] == "full" and r["model"] != "HGB (notebook)":
            r["AP_gain_vs_notebook_CI"] = ap_diff_ci(te.viral, base, scores[("full", r["model"])])
    # Learning curve
    curve = []
    for frac in [0.1, 0.25, 0.5, 1.0]:
        sub = tr.sample(frac=frac, random_state=1) if frac < 1 else tr
        s = fit_score(ALT_MODELS["HGB (notebook)"], sub, te, sets["full"], "viral")
        curve.append({"train_frac": frac, "n_train": len(sub), **evaluate(te.viral, s)})
        log("Q13 curve", frac, f"AP {curve[-1]['AP']:.4f}")
    return {"models": res, "learning_curve": curve}


def run_q14():
    Q = build_q14()
    log(f"Q14: {len(Q):,} comments; by month:", Q.groupby("month").size().to_dict())
    out = {"models": [], "learning_curve": [], "more_months": []}
    for lab in ["controversial", "downvoted", "either"]:
        for train_set_name, train_months in [("Nov 2023–Apr 2024 (notebook)", TRAIN),
                                             ("+ Jun–Jul 2023", EARLY + TRAIN)]:
            Qx = sub_rates(Q.copy(), train_months)
            tr = Qx[Qx.month.isin(train_months)].reset_index(drop=True)
            te = Qx[Qx.month.isin(TEST)].reset_index(drop=True)
            tr, te = add_text_score(tr, te, lab, "text", "text_score")
            feats = q14_feats(Qx, lab)
            models = ALT_MODELS if train_set_name.endswith("(notebook)") else {"HGB (notebook)": ALT_MODELS["HGB (notebook)"],
                                                                               "HGB, small + regularised": ALT_MODELS["HGB, small + regularised"]}
            scores = {}
            for mname, make in models.items():
                s = fit_score(make, tr, te, feats, lab)
                scores[mname] = s
                row = {"label": lab, "train_months": train_set_name, "n_train": len(tr), "model": mname,
                       **evaluate(te[lab], s), "AP_CI": ap_ci(te[lab], s)}
                (out["models"] if train_set_name.endswith("(notebook)") else out["more_months"]).append(row)
                log("Q14", lab, train_set_name, "|", mname, f"AP {row['AP']:.4f}")
            scores["text only (TF-IDF)"] = te.text_score.values
            if train_set_name.endswith("(notebook)"):
                out["models"].append({"label": lab, "train_months": train_set_name, "n_train": len(tr),
                                      "model": "text only (TF-IDF)", **evaluate(te[lab], te.text_score.values)})
                for r in out["models"]:
                    if r["label"] == lab and r["model"] in scores and r["model"] != "HGB (notebook)":
                        r["AP_gain_vs_notebook_CI"] = ap_diff_ci(te[lab], scores["HGB (notebook)"], scores[r["model"]])
                # Learning curve
                for frac in [0.25, 0.5, 0.75, 1.0]:
                    sub = tr.sample(frac=frac, random_state=1) if frac < 1 else tr
                    aps = []
                    for seed in range(3 if frac < 1 else 1):
                        sub = tr.sample(frac=frac, random_state=seed) if frac < 1 else tr
                        s = fit_score(ALT_MODELS["HGB, small + regularised"], sub, te, feats, lab)
                        aps.append(average_precision_score(te[lab], s))
                    out["learning_curve"].append({"label": lab, "train_frac": frac, "n_train": len(sub),
                                                  "positives_train": int(sub[lab].sum()), "AP": float(np.mean(aps)),
                                                  "base_rate": te[lab].mean()})
                    log("Q14 curve", lab, frac, f"AP {np.mean(aps):.4f}")
            else:
                base_s = scores["HGB (notebook)"]
                for r in out["more_months"]:
                    if r["label"] == lab:
                        r["AP_vs_notebook_months_note"] = "compare with the same model in 'models'"
    return out


results = {}
if WHICH in ("q14", "all"):
    results["q14"] = run_q14()
    json.dump(results, open(OUT / "results.json", "w"), indent=1, default=float)
if WHICH in ("q13", "all"):
    results["q13"] = run_q13()
    json.dump(results, open(OUT / "results.json", "w"), indent=1, default=float)
log("done")
