"""Interactive Plotly versions of the NLP/ML figures, plus word maps and the BERT (RoBERTa) comparison.

Each figure is written as Plotly JSON to figures/nlp-ml/plotly/, which eda-report.qmd loads, and all of them are
also written to one preview page (preview.html).

Usage, from the repository root:
    python "Hala - NLP/MLP/scripts/plotly_figures.py" --tables <dir with q13_table / q14_table / q14_author_month parquet>
The --tables folder is optional: without it, the Q13 importance, Q14 word map and BERT figures are skipped.
"""
import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots

ap = argparse.ArgumentParser()
ap.add_argument("--results", default="Hala - NLP/MLP/results")
ap.add_argument("--experiments", default="Hala - NLP/MLP/results/model_experiments")
ap.add_argument("--tables", default=None)
ap.add_argument("--out", default="figures/nlp-ml/plotly")
args = ap.parse_args()
R, EXP, OUT = Path(args.results), Path(args.experiments), Path(args.out)
OUT.mkdir(parents=True, exist_ok=True)
RESULTS = json.load(open(R / "results.json"))

# Style
SERIES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
NEUTRAL, TEXT, TEXT2, GRID, SHADE = "#8a8a8a", "#191919", "#666666", "#e6e6e6", "#f0f0f0"
COHORT_COLORS = {"open": SERIES[0], "dark": SERIES[1], "other": NEUTRAL}
COHORT_LABELS = {"open": "Stayed Open", "dark": "Went Dark", "other": "Smaller Communities"}
BUCKETS = ["≤2 days (planned)", "3–7 days", "8–14 days", ">14 days"]
BUCKET_LABELS = {"≤2 days (planned)": "Dark ≤2 Days (Planned)", "3–7 days": "Dark 3–7 Days",
                 "8–14 days": "Dark 8–14 Days", ">14 days": "Dark >14 Days"}
BUCKET_COLORS = dict(zip(BUCKETS, ["#fdae6b", "#f47230", "#d94801", "#8c2d04"]))
TARGET_SUBS = {
    "News": ["news", "worldnews", "politics", "europe", "technology", "nottheonion"],
    "Hobbies": ["diy", "cooking", "books", "travel", "golf", "motorcycles"],
    "Gaming": ["gaming", "pcmasterrace", "leagueoflegends", "baldursgate3", "eldenring", "minecraft"],
    "Support": ["relationship_advice", "advice", "personalfinance", "relationships", "dating_advice", "stopdrinking"],
    "Memes": ["memes", "funnymemes", "meirl", "shitposting", "peterexplainsthejoke", "196"],
}
SUB_CATEGORY = {s: c for c, subs in TARGET_SUBS.items() for s in subs}
CATEGORY_COLORS = dict(zip(TARGET_SUBS, SERIES))
MONTHS = pd.period_range("2023-06", "2024-07", freq="M").strftime("%Y-%m").tolist()
X = list(range(len(MONTHS)))
MONTH_TICKS = [pd.Period(m, "M").strftime("%b<br>%Y") for m in MONTHS]

LEDGER = pd.read_parquet(R / "cache" / "ledger.parquet")
LEDGER["score_valid"] = LEDGER["s_score_ge100_pct"] >= 1.0
SCORE_VALID = LEDGER.loc[LEDGER.score_valid, "month"].tolist()
FROZEN = [i for i, m in enumerate(MONTHS) if m not in SCORE_VALID]

pio.templates["report"] = go.layout.Template(layout=dict(
    font=dict(family="Inter, Helvetica, Arial, sans-serif", size=12, color=TEXT2),
    title=dict(font=dict(size=16, color=TEXT), x=0.01, xanchor="left"),
    plot_bgcolor="white", paper_bgcolor="white",
    xaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#bdbdbd", ticks="outside", tickcolor="#bdbdbd"),
    yaxis=dict(showgrid=True, gridcolor=GRID, zeroline=False, linecolor="#bdbdbd"),
    legend=dict(bgcolor="rgba(255,255,255,0.8)", font=dict(size=11)),
    hoverlabel=dict(font_size=12), colorway=SERIES, margin=dict(l=60, r=30, t=80, b=50)))
pio.templates.default = "report"
FIGS = {}


def title_case(s):
    """Title Case. Short joining words stay lower-case; r/…, units (pp, k) and words with inner capitals are left alone;
    each part of a hyphenated or slashed word is capitalised (Similar-Sized, Comments/Day)."""
    small = {"a", "an", "and", "as", "at", "by", "for", "in", "of", "on", "or", "the", "to", "vs", "via", "per"}
    keep = {"pp", "k"}

    def cap(part):
        lead = len(part) - len(part.lstrip("(['\""))
        core = part[lead:]
        if (not core or core.startswith("r/") or not core[0].isalpha() or any(c.isupper() for c in core[1:])
                or core.rstrip(")%,;:'\"") in keep):
            return part
        return part[:lead] + core[0].upper() + core[1:]

    words = s.split(" ")
    out = []
    for i, w in enumerate(words):
        core = w.lstrip("(['\"").rstrip(")],;:'\"")
        if i > 0 and core.lower() in small and not words[i - 1].endswith(":"):
            out.append(w)
        elif w.startswith("r/"):
            out.append(w)
        else:
            out.append("/".join("-".join(cap(h) for h in seg.split("-")) for seg in w.split("/")))
    return " ".join(out)


def month_axis(fig, row=None, col=None, every=2):
    fig.update_xaxes(tickmode="array", tickvals=X[::every], ticktext=MONTH_TICKS[::every], range=[-0.5, len(X) - 0.5],
                     row=row, col=col)


def shade(fig, idx, row=None, col=None):
    """Grey bands behind the months whose scores were frozen at posting."""
    for i in idx:
        fig.add_vrect(x0=i - 0.5, x1=i + 0.5, fillcolor=SHADE, line_width=0, layer="below", row=row, col=col)


def shade_text(fig, idx, text, xref, yref):
    fig.add_annotation(x=(idx[0] + idx[-1]) / 2, y=0.03, xref=xref, yref=yref, text=text, showarrow=False,
                       font=dict(size=10, color=TEXT2), yanchor="bottom")


def blackout(fig, row=None, col=None, xref="x", yref="y domain"):
    fig.add_vline(x=0, line=dict(color=TEXT2, width=1, dash="dot"), row=row, col=col)
    fig.add_annotation(x=0, y=1, xref=xref, yref=yref, text="Blackout<br>(June 12)", showarrow=False, xanchor="left",
                       yanchor="top", xshift=4, font=dict(size=10, color=TEXT2), align="left")


def ci_band(fig, x, lo, hi, color, row=None, col=None, name=None):
    rgb = tuple(int(color[i:i + 2], 16) for i in (1, 3, 5))
    fig.add_trace(go.Scatter(x=list(x) + list(x)[::-1], y=list(hi) + list(lo)[::-1], fill="toself",
                             fillcolor=f"rgba({rgb[0]},{rgb[1]},{rgb[2]},0.15)", line=dict(width=0), hoverinfo="skip",
                             showlegend=False, name=name), row=row, col=col)


def line(fig, y, name, color, row=None, col=None, fmt=".3f", showlegend=True, dash=None, width=2.5):
    fig.add_trace(go.Scatter(x=X, y=list(y), name=name, mode="lines+markers", line=dict(color=color, width=width, dash=dash),
                             marker=dict(size=6), customdata=MONTHS, legendgroup=name, showlegend=showlegend,
                             hovertemplate=f"%{{customdata}}<br>{name}: %{{y:{fmt}}}<extra></extra>"), row=row, col=col)


def finish(name, fig, title, height):
    fig.update_layout(title=dict(text=f"<b>{title_case(title)}</b>"), height=height)
    for a in fig.layout.annotations:   # subplot titles from make_subplots
        if a.text and a.text.startswith("§"):
            a.text = f"<b>{title_case(a.text[1:])}</b>"
            a.font = dict(size=13, color=TEXT)
    FIGS[name] = fig
    fig.write_json(OUT / f"{name}.json")
    print("wrote", name)


def subplots(rows, cols, titles, **kw):
    return make_subplots(rows=rows, cols=cols, subplot_titles=["§" + t for t in titles], **kw)


# 01 Measurement ledger
panels = [("c_delay_med_days", "Median collection delay (days)", ".1f"),
          ("c_deleted_pct", "Comments [deleted] (%)", ".2f"),
          ("c_controversial_pct", "Comments flagged controversial (%)", ".2f"),
          ("s_score_ge100_pct", "Posts with score ≥ 100 (%)", ".2f")]
fig = subplots(1, 4, [p[1] for p in panels], horizontal_spacing=0.06)
for j, (col, t, fmt) in enumerate(panels, start=1):
    shade(fig, FROZEN, row=1, col=j)
    line(fig, LEDGER.set_index("month")[col].reindex(MONTHS), title_case(t), SERIES[0], 1, j, fmt, showlegend=False)
    month_axis(fig, 1, j, every=3)
    fig.update_yaxes(rangemode="tozero", row=1, col=j)
shade_text(fig, FROZEN, "Scores Frozen<br>at Posting", "x4", "y4 domain")
finish("01_measurement_ledger", fig, "What the archive measured changed during the study period, before anything about behaviour", 380)

# 05 Q5 blackout length and recovery
import statsmodels.formula.api as smf  # noqa: E402

COHORTS = pd.read_parquet(R / "cache" / "cohorts.parquet")
FI = pd.read_parquet(R / "cache" / "file_index.parquet")


def select_time_windows(idx, every=10):
    idx = idx.copy()
    sub = idx[idx.table == "submissions"].sort_values(["month", "t_min"])
    picked = pd.concat([g.iloc[every // 2::every] for _, g in sub.groupby("month")])
    windows = np.array(sorted(zip(picked.t_min, picked.t_max + 3600)))
    paths = set(picked.path)
    idx["selected"] = [p in paths if t == "submissions" else bool(((windows[:, 0] <= hi) & (windows[:, 1] >= lo)).any())
                       for t, p, lo, hi in zip(idx.table, idx.path, idx.t_min, idx.t_max)]
    return idx


FI = select_time_windows(FI)
COV = FI.assign(sel=FI.n_rows * FI.selected).groupby(["table", "month"])[["n_rows", "sel"]].sum()
comment_share = (COV.sel / COV.n_rows).loc["comments"]

REF = "C(dark_bucket, Treatment('open'))"
grid = pd.MultiIndex.from_product([COHORTS.subreddit, MONTHS], names=["subreddit", "month"])
P = pd.read_parquet(R / "cache" / "q5_activity.parquet").set_index(["subreddit", "month"]).reindex(grid, fill_value=0).reset_index()
P["rate"] = P.n_nonbot / (P.month.map(comment_share) * P.month.map(lambda m: pd.Period(m, "M").days_in_month))
SUBS = COHORTS[["subreddit", "baseline_nonbot", "went_dark", "dark_bucket"]].rename(columns={"baseline_nonbot": "baseline"}) \
    .merge(pd.read_parquet(R / "cache" / "q5_nsfw.parquet"), on="subreddit", how="left")
SUBS = SUBS[SUBS.baseline >= 10].reset_index(drop=True)
SUBS["nsfw"] = (SUBS.s_nsfw / SUBS.s_all).fillna(0) > 0.5
SUBS["size_decile"] = pd.qcut(np.log(SUBS.baseline), 10, labels=False)
P = P.merge(SUBS[["subreddit", "baseline", "dark_bucket", "size_decile", "nsfw"]], on="subreddit")
P["y"] = np.log((P.rate + 1) / P.baseline)
ev = []
for m in MONTHS:
    fit = smf.ols(f"y ~ {REF} + C(size_decile) + nsfw", P[P.month == m]).fit(cov_type="HC3")
    ci = fit.conf_int()
    for b in BUCKETS:
        t = f"{REF}[T.{b}]"
        ev.append({"month": m, "group": b, "coef": fit.params[t], "lo": ci.loc[t, 0], "hi": ci.loc[t, 1]})
EV = pd.DataFrame(ev)
raw = P.assign(ratio=P.rate / P.baseline).groupby(["dark_bucket", "month"]).ratio.median().unstack().reindex(columns=MONTHS)

fig = subplots(1, 2, ["Median comments/day relative to June 1–11 baseline",
                      "Gap vs similar-sized open subreddits (%, 95% CI)"], horizontal_spacing=0.08)
for c in (1, 2):
    shade(fig, [0, 1], row=1, col=c)
line(fig, raw.loc["open"], COHORT_LABELS["open"], COHORT_COLORS["open"], 1, 1, ".2f")
for b in BUCKETS:
    line(fig, raw.loc[b], BUCKET_LABELS[b], BUCKET_COLORS[b], 1, 1, ".2f")
fig.add_hline(y=1, line=dict(color=TEXT2, width=1, dash="dash"), row=1, col=1)
fig.add_hline(y=0, line=dict(color=COHORT_COLORS["open"], width=1.5), row=1, col=2)
for b in BUCKETS:
    d = EV[EV.group == b].set_index("month").reindex(MONTHS)
    ci_band(fig, X, 100 * np.expm1(d.lo), 100 * np.expm1(d.hi), BUCKET_COLORS[b], 1, 2)
    line(fig, 100 * np.expm1(d.coef), BUCKET_LABELS[b], BUCKET_COLORS[b], 1, 2, "+.1f", showlegend=False)
for c, (xr, yr) in enumerate([("x", "y domain"), ("x2", "y2 domain")], start=1):
    month_axis(fig, 1, c)
    blackout(fig, 1, c, xr, yr)
fig.add_annotation(x=0.5, y=0.03, xref="x", yref="y domain", text="Collected ~72 / ~12<br>Days Late", showarrow=False,
                   font=dict(size=10, color=TEXT2), yanchor="bottom")
fig.add_annotation(x=13, y=0, xref="x2", yref="y2", text="Similar-Sized Open Subreddits", showarrow=False,
                   xanchor="right", yanchor="bottom", font=dict(size=10, color=TEXT2))
fig.update_yaxes(rangemode="tozero", row=1, col=1)
fig.update_yaxes(ticksuffix="%", row=1, col=2)
fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
finish("05_blackout_length_recovery", fig, "Blackout length and activity through July 2024", 470)

# Q7 Shared tables
THEMES = {
    "API & third-party apps": r"\b(api|third[- ]party|3rd[- ]party|apollo|reddit is fun|rif|sync for reddit|boost for reddit|relay|narwhal|pushshift)\b",
    "Blackout & protest": r"\b(blackout|go(ing|ne)? dark|went dark|protest\w*|private|restricted|modcoord|john oliver)\b",
    "Moderators & admins": r"\b(mods?|moderators?|moderation|admins?|banned|ban|power ?mods?)\b",
    "Leadership (spez)": r"\b(spez|huffman|ceo|leadership)\b",
    "IPO & stock": r"\b(ipo|rddt|stocks?|shares?|valuation|investors?|wall ?street|public company)\b",
    "AI & data licensing": r"\b(ai|llm|chatgpt|openai|training data|google deal|licens\w+|scrap(e|ing|ed))\b",
    "Ads, app & UX": r"\b(ads?|advert\w*|official app|new reddit|old reddit|redesign|ui|premium|gold|awards?|algorithm|feed)\b",
    "Alternatives & leaving": r"\b(lemmy|kbin|fediverse|tildes|squabbles|bluesky|discord|leaving reddit|quit(ting)? reddit|deleting my account)\b",
    "Bots, spam & reposts": r"\b(bots?|spam\w*|karma farm\w*|reposts?|astroturf\w*)\b",
}
cohort_map = COHORTS.set_index("subreddit")["cohort"]
MMON = pd.read_parquet(R / "cache" / "q7_meta_monthly.parquet")
VOL = pd.read_parquet(R / "cache" / "volume_by_cohort.parquet")
VOL["items"] = VOL.c_author_ok * VOL.month.map(LEDGER.set_index("month").eligible_share_of_author_ok) + VOL.s_eligible
MM = MMON.merge(VOL, on=["month", "cohort"])
MM["per_100k"] = 1e5 * (MM.n - MM.n_overwrite) / MM["items"]
tot = MM.groupby("month")[["n", "n_overwrite", "items"]].sum().reindex(MONTHS)
tot["overwrite_share"] = tot.n_overwrite / tot.n

# 07a volume
fig = subplots(1, 2, ["Talk about Reddit itself, per 100k items (protest overwrites removed)",
                      "Share of 'Reddit' texts that are protest overwrites (%)"], horizontal_spacing=0.1)
for coh in ["open", "dark", "other"]:
    line(fig, MM[MM.cohort == coh].set_index("month").per_100k.reindex(MONTHS), COHORT_LABELS[coh], COHORT_COLORS[coh],
         1, 1, ".0f")
fig.add_trace(go.Bar(x=X, y=100 * tot.overwrite_share, marker_color=SERIES[1], showlegend=False, customdata=MONTHS,
                     hovertemplate="%{customdata}: %{y:.3f}%<extra></extra>"), row=1, col=2)
for c in (1, 2):
    month_axis(fig, 1, c)
blackout(fig, 1, 1, "x", "y domain")
fig.update_yaxes(rangemode="tozero")
fig.update_yaxes(ticksuffix="%", row=1, col=2)
fig.update_layout(legend=dict(x=0.3, y=0.98))
finish("07a_meta_volume", fig, "How much Reddit talked about itself", 420)

# 07b theme heatmap
th = MM.groupby("month")[list(THEMES) + ["n", "n_overwrite"]].sum().reindex(MONTHS)
theme_share = 100 * th[list(THEMES)].div(th.n - th.n_overwrite, axis=0)
fig = go.Figure(go.Heatmap(z=theme_share.T.values, x=[t.replace("<br>", " ") for t in MONTH_TICKS],
                           y=[title_case(t) for t in THEMES], colorscale="Blues", colorbar=dict(title="% of Texts"),
                           text=np.round(theme_share.T.values).astype(int), texttemplate="%{text}",
                           hovertemplate="%{y}<br>%{x}: %{z:.1f}% of platform texts<extra></extra>"))
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(showgrid=False)
finish("07b_theme_heatmap", fig, "Themes in discussion of Reddit itself, by month (full data; protest overwrites excluded)", 460)

# 07c NMF topics
from sklearn.decomposition import NMF  # noqa: E402
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS, CountVectorizer, TfidfVectorizer  # noqa: E402

META_S = pd.read_parquet(R / "cache" / "q7_meta_sample.parquet")
STOP = list(ENGLISH_STOP_WORDS | {"reddit", "reddit's", "redditor", "redditors", "just", "like", "don", "people",
                                   "think", "know", "really", "ve", "im", "make", "going", "want", "thing", "way",
                                   "did", "does", "got", "sub", "subreddit", "post", "comment", "lol", "yeah"})
tfv = TfidfVectorizer(ngram_range=(1, 2), min_df=15, max_df=0.4, max_features=40_000, stop_words=STOP,
                      sublinear_tf=True, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']+\b")
Xm = tfv.fit_transform(META_S.text)
nmf = NMF(n_components=12, init="nndsvda", random_state=0, max_iter=400)
W = nmf.fit_transform(Xm)
vocab = np.array(tfv.get_feature_names_out())
topic_names = [" / ".join(vocab[np.argsort(nmf.components_[k])[::-1][:3]]) for k in range(12)]
Wn = W / np.clip(W.sum(1, keepdims=True), 1e-9, None)
topic_month = pd.DataFrame(Wn, columns=topic_names).groupby(META_S.month.values).mean().reindex(MONTHS)
fig = go.Figure(go.Heatmap(z=100 * topic_month.T.values, x=[t.replace("<br>", " ") for t in MONTH_TICKS], y=topic_names,
                           colorscale="Blues", colorbar=dict(title="Mean Topic<br>Share (%)"),
                           hovertemplate="%{y}<br>%{x}: %{z:.1f}%<extra></extra>"))
fig.update_yaxes(autorange="reversed", showgrid=False)
fig.update_xaxes(showgrid=False)
finish("07c_nmf_topics", fig, "NMF topics in discussion of Reddit, by month (stratified sample)", 500)

# 07d / 07e sentiment (RoBERTa)
SENT = pd.read_parquet(R / "cache" / "sentiment.parquet").drop_duplicates("id").set_index("id")
net = SENT.positive - SENT.negative
CONTROL_S = pd.read_parquet(R / "cache" / "q7_control_sample.parquet")
OVR_S = pd.read_parquet(R / "cache" / "q7_overwrite_sample.parquet")
for d in (META_S, CONTROL_S, OVR_S):
    d["sent"] = d.id.map(net)
META_S["cohort"] = META_S.subreddit.map(cohort_map).fillna("other")


def mean_ci(x):
    x = pd.Series(x).dropna()
    se = x.std(ddof=1) / np.sqrt(max(len(x), 1))
    return pd.Series({"mean": x.mean(), "lo": x.mean() - 1.96 * se, "hi": x.mean() + 1.96 * se})


sent_meta = META_S.groupby("month")["sent"].apply(mean_ci).unstack().reindex(MONTHS)
sent_ctrl = CONTROL_S.groupby("month")["sent"].apply(mean_ci).unstack().reindex(MONTHS)
gap = sent_meta["mean"] - sent_ctrl["mean"]
gap_se = np.sqrt(((sent_meta.hi - sent_meta.lo) / 3.92) ** 2 + ((sent_ctrl.hi - sent_ctrl.lo) / 3.92) ** 2)
ovr_share = tot.overwrite_share.reindex(MONTHS).fillna(0)
ovr_mean = OVR_S.groupby("month")["sent"].mean().reindex(MONTHS)
naive = (1 - ovr_share) * sent_meta["mean"] + ovr_share * ovr_mean.fillna(sent_meta["mean"])

fig = subplots(1, 2, ["Net sentiment (P(positive) − P(negative)), 95% CI",
                      "Sentiment gap: platform talk minus ordinary comments"], horizontal_spacing=0.1)
for lab, d, col in [("About Reddit", sent_meta, SERIES[1]), ("Ordinary Comments", sent_ctrl, SERIES[0])]:
    ci_band(fig, X, d.lo, d.hi, col, 1, 1)
    line(fig, d["mean"], lab, col, 1, 1)
line(fig, naive, "About Reddit, if Overwrites Kept", SERIES[1], 1, 1, dash="dash", width=1.5)
ci_band(fig, X, gap - 1.96 * gap_se, gap + 1.96 * gap_se, SERIES[1], 1, 2)
line(fig, gap, "Sentiment Gap", SERIES[1], 1, 2, showlegend=False)
for c, (xr, yr) in enumerate([("x", "y domain"), ("x2", "y2 domain")], start=1):
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1), row=1, col=c)
    month_axis(fig, 1, c)
    blackout(fig, 1, c, xr, yr)
fig.add_annotation(x=0, y=0.02, xref="x2", yref="y2 domain", text="June Text Was Collected ~72 Days Late",
                   showarrow=False, xanchor="left", xshift=4, yanchor="bottom", font=dict(size=10, color=TEXT2))
fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
finish("07d_sentiment", fig, "Sentiment toward Reddit (RoBERTa), compared with ordinary comments", 460)

for t, rx in THEMES.items():
    META_S[t] = META_S.text.str.contains("(?i)" + rx, regex=True)
by_cohort = META_S.groupby(["month", "cohort"])["sent"].mean().unstack().reindex(MONTHS)
theme_sent = pd.DataFrame({t: META_S[META_S[t]].groupby("month")["sent"].mean() for t in THEMES}).reindex(MONTHS)
top_themes = theme_share.mean().sort_values(ascending=False).index[:4]
fig = subplots(1, 2, ["Net sentiment about Reddit, by where it was posted", "Net sentiment by theme (four largest themes)"],
               horizontal_spacing=0.1)
for coh in ["open", "dark", "other"]:
    line(fig, by_cohort[coh], COHORT_LABELS[coh], COHORT_COLORS[coh], 1, 1)
for i, t in enumerate(top_themes):
    line(fig, theme_sent[t], title_case(t), SERIES[i + 2] if i < 2 else SERIES[i - 2 + 6], 1, 2, width=2)
for c, (xr, yr) in enumerate([("x", "y domain"), ("x2", "y2 domain")], start=1):
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1), row=1, col=c)
    month_axis(fig, 1, c)
    blackout(fig, 1, c, xr, yr)
fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
finish("07e_sentiment_by_cohort_theme", fig, "Sentiment about Reddit by cohort and by theme", 460)

# Word maps
from wordcloud import WordCloud  # noqa: E402


def cloud_trace(freqs, colormap, seed=0):
    wc = WordCloud(width=900, height=480, background_color="white", colormap=colormap, prefer_horizontal=0.95,
                   max_words=80, random_state=seed, relative_scaling=0.5, margin=4).generate_from_frequencies(freqs)
    return go.Image(z=wc.to_array(), hoverinfo="skip")


def cloud_figure(name, title, panels, height=470):
    fig = subplots(1, len(panels), [p[0] for p in panels], horizontal_spacing=0.03)
    for j, (_, freqs, cmap) in enumerate(panels, start=1):
        fig.add_trace(cloud_trace(freqs, cmap, seed=j), row=1, col=j)
        fig.update_xaxes(visible=False, row=1, col=j)
        fig.update_yaxes(visible=False, row=1, col=j)
    fig.update_layout(margin=dict(l=10, r=10, t=90, b=10))
    finish(name, fig, title, height)


def keyness(texts_a, texts_b, n=80, min_df=10):
    """Words most over-represented in A relative to B: weighted log-odds ratio (Monroe et al.) with a uniform prior."""
    cv = CountVectorizer(stop_words=STOP, min_df=min_df, token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z']{2,}\b")
    X_ = cv.fit_transform(pd.concat([texts_a, texts_b]))
    ca = np.asarray(X_[: len(texts_a)].sum(0)).ravel() + 0.5
    cb = np.asarray(X_[len(texts_a):].sum(0)).ravel() + 0.5
    na, nb = ca.sum(), cb.sum()
    delta = np.log(ca / (na - ca)) - np.log(cb / (nb - cb))
    z = delta / np.sqrt(1 / ca + 1 / cb)
    vocab_ = np.array(cv.get_feature_names_out())
    top = np.argsort(-z)[:n]
    return {vocab_[i]: float(z[i]) for i in top if z[i] > 0}


early = META_S[META_S.month.isin(["2023-06", "2023-07"])].text
late = META_S[META_S.month >= "2024-01"].text
cloud_figure("07f_word_maps_platform_talk", "Word maps: how Reddit talked about itself, 2023 vs 2024",
             [("Blackout period (June–July 2023)", keyness(early, late), "Oranges"),
              ("A year later (January–July 2024)", keyness(late, early), "Blues")])

# Q8 Tone
TONE = pd.read_parquet(R / "cache" / "q8_tone_sample.parquet")
TONE["category"] = TONE.subreddit.map(SUB_CATEGORY)
TONE["cohort"] = TONE.subreddit.map(cohort_map).fillna("other")
tox = pd.read_parquet(R / "cache" / "toxicity.parquet").drop_duplicates("id").set_index("id")
pol = pd.read_parquet(R / "cache" / "politeness.parquet").drop_duplicates("id").set_index("id")
irn = pd.read_parquet(R / "cache" / "sarcasm.parquet").drop_duplicates("id").set_index("id")
TONE["toxicity"] = TONE.id.map(tox.toxic)
TONE["politeness"] = TONE.id.map(pol.polite + pol["somewhat polite"] * 2 / 3 + pol.neutral / 3)
TONE["sarcasm"] = TONE.id.map(irn.irony)
TONES = ["toxicity", "politeness", "sarcasm"]

prof = TONE.groupby(["category", "subreddit"])[TONES].mean().reset_index()
order = prof.sort_values(["category", "toxicity"]).subreddit.tolist()
d = prof.set_index("subreddit").loc[order]
fig = subplots(1, 3, [t.capitalize() for t in TONES], shared_yaxes=True, horizontal_spacing=0.04)
for j, t in enumerate(TONES, start=1):
    for cat in TARGET_SUBS:
        m = d.category == cat
        fig.add_trace(go.Scatter(x=d[t][m], y=["r/" + s for s in d.index[m]], mode="markers", name=cat,
                                 legendgroup=cat, showlegend=j == 1,
                                 marker=dict(size=10, color=CATEGORY_COLORS[cat], line=dict(color="white", width=1.5)),
                                 hovertemplate=f"%{{y}}<br>{t.capitalize()}: %{{x:.3f}}<extra>{cat}</extra>"), row=1, col=j)
fig.update_yaxes(categoryorder="array", categoryarray=["r/" + s for s in order][::-1], showgrid=False, tickfont=dict(size=10))
fig.update_layout(legend=dict(orientation="h", y=-0.06, x=0))
finish("08a_tone_profiles", fig, "Mean tone by subreddit (all months; colour = category)", 760)

FE = pd.DataFrame(RESULTS["q8_fe"])
fig = subplots(1, 2, ["Score percentile per +1 SD of tone", "Controversial (pp) per +1 SD of tone"], horizontal_spacing=0.1)
for c, out in enumerate(["score_pct", "contro_pp"], start=1):
    for lab, col, nm in [("valid", SERIES[0], "Score-Valid Months"), ("placebo", NEUTRAL, "Frozen Months (Placebo)")]:
        dd = FE[(FE.outcome == out) & (FE["sample"] == lab)].set_index("tone").reindex(TONES)
        fig.add_trace(go.Bar(x=[t.capitalize() for t in TONES], y=dd.coef_per_sd, name=nm, marker_color=col,
                             legendgroup=nm, showlegend=c == 1,
                             error_y=dict(type="data", array=1.96 * dd.se.fillna(0), color=TEXT2, thickness=1.2, width=4),
                             customdata=dd.p, hovertemplate="%{x}: %{y:+.4f}<br>p = %{customdata:.3g}<extra>" + nm + "</extra>"),
                      row=1, col=c)
    fig.add_hline(y=0, line=dict(color="#bdbdbd", width=1), row=1, col=c)
fig.update_layout(barmode="group", legend=dict(x=0.01, y=0.99))
finish("08b_tone_vs_votes", fig, "Does tone relate to votes? Fixed-effects estimates with 95% CIs", 420)

tone_m = TONE.groupby(["month", "cohort"])[TONES].mean()
fig = subplots(1, 3, [t.capitalize() for t in TONES], horizontal_spacing=0.06)
for j, t in enumerate(TONES, start=1):
    for coh in ["open", "dark"]:
        line(fig, tone_m.xs(coh, level=1)[t].reindex(MONTHS), COHORT_LABELS[coh], COHORT_COLORS[coh], 1, j,
             showlegend=j == 1)
    month_axis(fig, 1, j, every=3)
    blackout(fig, 1, j, "x" if j == 1 else f"x{j}", "y domain" if j == 1 else f"y{j} domain")
fig.update_layout(legend=dict(orientation="h", y=-0.15, x=0))
finish("08c_tone_over_time", fig, "Tone in the 30 target subreddits, by blackout cohort", 420)

# Q13
LBL = pd.read_parquet(R / "cache" / "q13_label_by_month.parquet").set_index("month").reindex(MONTHS)
fig = subplots(1, 2, ["Median 95th-percentile score (threshold for 'viral')", "Share of posts labelled viral"],
               horizontal_spacing=0.1)
for c, col, fmt in [(1, "median_p95", ".0f"), (2, "mean_viral_rate", ".3%")]:
    shade(fig, FROZEN, row=1, col=c)
    line(fig, LBL[col], title_case(col.replace("_", " ")), SERIES[0], 1, c, fmt, showlegend=False)
    month_axis(fig, 1, c)
    fig.update_yaxes(rangemode="tozero", row=1, col=c)
fig.add_hline(y=0.05, line=dict(color=TEXT2, width=1, dash="dot"), row=1, col=2)
fig.add_annotation(x=13, y=0.05, xref="x2", yref="y2", text="5% Target", showarrow=False, xanchor="right",
                   yanchor="bottom", font=dict(size=10, color=TEXT2))
fig.update_yaxes(tickformat=".0%", row=1, col=2)
for xr, yr in [("x", "y domain"), ("x2", "y2 domain")]:
    shade_text(fig, FROZEN, "Scores Frozen<br>at Posting", xr, yr)
finish("13a_label_validity", fig, "The 'viral' label only works where scores were measured", 400)

Q13_RES = pd.DataFrame(RESULTS["q13_models"])
base_rate = Q13_RES.base_rate.iloc[0]
q13 = Q13_RES.sort_values("AP")
model_label = {"full: title + time + first hour": "Full: Title + Time + First Hour",
               "first hour only": "First Hour Only", "title only (TF-IDF logit)": "Title Only (TF-IDF)",
               "title lexical + time": "Title Lexical + Time", "time only": "Time Only"}

imp = None
if args.tables:
    sys_path = str(EXP)
    import sys
    import tempfile
    sys.argv = [sys.argv[0], args.tables, tempfile.mkdtemp(), "none"]
    sys.path.insert(0, sys_path)
    import experiments as ex  # noqa: E402
    from sklearn.inspection import permutation_importance  # noqa: E402
    Q, sets = ex.build_q13()
    tr, te = Q[Q.month.isin(ex.TRAIN)].reset_index(drop=True), Q[Q.month.isin(ex.TEST)].reset_index(drop=True)
    tr, te = ex.add_text_score(tr, te, "viral", "title", "title_score")
    feats = sets["full"]
    mdl = ex.hgb().fit(tr[feats], tr.viral)
    te_s = te.sample(min(100_000, len(te)), random_state=0)
    pi = permutation_importance(mdl, te_s[feats], te_s.viral, scoring="average_precision", n_repeats=3,
                                random_state=0, n_jobs=-1)
    imp = pd.Series(pi.importances_mean, index=feats).sort_values().tail(15)
    print("permutation importance done")

fig = subplots(1, 2 if imp is not None else 1,
               ["Average precision on May–Jul 2024 (higher is better)"]
               + (["Permutation importance (drop in AP), full model"] if imp is not None else []),
               horizontal_spacing=0.25, column_widths=[1, 1.1] if imp is not None else None)
fig.add_trace(go.Bar(y=[model_label.get(m, m) for m in q13.model], x=q13.AP, orientation="h", marker_color=SERIES[0],
                     text=[f"{v:.3f}" for v in q13.AP], textposition="outside", showlegend=False,
                     customdata=np.stack([q13["P@5%"], q13.ROC_AUC], 1),
                     hovertemplate="%{y}<br>AP %{x:.3f}<br>P@5% %{customdata[0]:.3f}<br>ROC AUC %{customdata[1]:.3f}<extra></extra>"),
              row=1, col=1)
fig.add_vline(x=base_rate, line=dict(color=TEXT2, width=1, dash="dot"), row=1, col=1)
fig.add_annotation(x=base_rate, y=-0.7, xref="x", yref="y", text="Base Rate", showarrow=False, xanchor="left",
                   xshift=4, font=dict(size=10, color=TEXT2))
fig.update_xaxes(range=[0, q13.AP.max() * 1.18], row=1, col=1)
if imp is not None:
    fig.add_trace(go.Bar(y=imp.index, x=imp.values, orientation="h", marker_color=SERIES[0], showlegend=False,
                         hovertemplate="%{y}: %{x:.4f}<extra></extra>"), row=1, col=2)
fig.update_yaxes(showgrid=False)
finish("13b_models_importance", fig, "Which information predicts a viral post?", 480)

# Q14
Q14_RES = pd.DataFrame(RESULTS["q14_models"])
q14_label = {"text only (TF-IDF logit)": "Text Only (TF-IDF)",
             "context only (thread position, time, subreddit)": "Context Only (Thread Position, Time, Subreddit)",
             "author history only": "Author History Only", "text lexical + context": "Text Lexical + Context",
             "full: text + context + author": "Full: Text + Context + Author"}
labels = ["controversial", "downvoted", "either"]
fig = subplots(1, 3, [f"{lab}: AP ÷ base rate ({Q14_RES[Q14_RES.label == lab].base_rate.iloc[0]:.2%})" for lab in labels],
               shared_yaxes=True, horizontal_spacing=0.03)
for j, lab in enumerate(labels, start=1):
    d = Q14_RES[Q14_RES.label == lab]
    lift = d.AP / d.base_rate
    fig.add_trace(go.Bar(y=[q14_label[m] for m in d.model], x=lift, orientation="h", marker_color=SERIES[0],
                         text=[f"{v:.1f}×" for v in lift], textposition="outside", showlegend=False,
                         customdata=np.stack([d.AP, d.ROC_AUC], 1),
                         hovertemplate="%{y}<br>%{x:.2f}× base rate<br>AP %{customdata[0]:.4f}<br>ROC AUC %{customdata[1]:.3f}<extra></extra>"),
                  row=1, col=j)
    fig.add_vline(x=1, line=dict(color=TEXT2, width=1, dash="dot"), row=1, col=j)
    fig.update_xaxes(range=[0, 2.9], row=1, col=j)
fig.update_yaxes(categoryorder="array", categoryarray=[q14_label[m] for m in Q14_RES[Q14_RES.label == "controversial"].model],
                 showgrid=False)
finish("14a_models", fig, "Predicting controversial and downvoted comments at posting time (notebook models)", 400)

# 14b: BERT (RoBERTa) vs TF-IDF, from the model experiments
dl_path = EXP / "q14_dl_results.json"
if dl_path.exists():
    DL = pd.DataFrame(json.load(open(dl_path)))
    NB = Q14_RES[Q14_RES.model == "full: text + context + author"].set_index("label")
    pick = {
        "Notebook Model (TF-IDF + Context + Author)": None,
        "Tuned Gradient Boosting (TF-IDF + Context + Author)": "TF-IDF + context + author (regularised HGB)",
        "+ RoBERTa (BERT) Text Embeddings": "RoBERTa + TF-IDF, + context + author (logistic on embeddings)",
    }
    colors = [NEUTRAL, SERIES[0], SERIES[1]]
    fig = subplots(1, 2, ["Average precision, full models (95% CI)", "Text alone: TF-IDF vs RoBERTa (BERT) embeddings"],
                   horizontal_spacing=0.08)
    for (nm, key), col in zip(pick.items(), colors):
        ys, lo, hi = [], [], []
        for lab in labels:
            if key is None:
                ys.append(NB.loc[lab, "AP"]); lo.append(0); hi.append(0)
            else:
                r = DL[(DL.label == lab) & (DL.model == key)].iloc[0]
                ys.append(r.AP); lo.append(r.AP - r.AP_CI[0]); hi.append(r.AP_CI[1] - r.AP)
        fig.add_trace(go.Bar(x=[lab.capitalize() for lab in labels], y=ys, name=nm, marker_color=col,
                             error_y=dict(type="data", symmetric=False, array=hi, arrayminus=lo, color=TEXT2, width=4),
                             text=[f"{v:.3f}" for v in ys], textposition="outside",
                             hovertemplate="%{x}<br>AP %{y:.4f}<extra>" + nm + "</extra>"), row=1, col=1)
    for nm, key, col in [("TF-IDF Text Only", "TF-IDF text only", SERIES[0]),
                         ("RoBERTa Text Only", "RoBERTa text only (logistic on embeddings)", SERIES[1])]:
        ys = [DL[(DL.label == lab) & (DL.model == key)].AP.iloc[0] for lab in labels]
        fig.add_trace(go.Bar(x=[lab.capitalize() for lab in labels], y=ys, name=nm, marker_color=col, opacity=0.6,
                             text=[f"{v:.3f}" for v in ys], textposition="outside", legendgroup="text",
                             hovertemplate="%{x}<br>AP %{y:.4f}<extra>" + nm + "</extra>"), row=1, col=2)
    base = Q14_RES.groupby("label").base_rate.first()
    for c in (1, 2):
        for i, lab in enumerate(labels):
            fig.add_shape(type="line", x0=i - 0.45, x1=i + 0.45, y0=base[lab], y1=base[lab],
                          line=dict(color=TEXT2, width=1, dash="dot"), row=1, col=c)
    fig.add_annotation(x=2.45, y=base["either"], xref="x2", yref="y2", text="Base Rate", showarrow=False,
                       xanchor="right", yanchor="bottom", font=dict(size=10, color=TEXT2))
    fig.update_yaxes(title_text="Average Precision", row=1, col=1)
    fig.update_layout(barmode="group", legend=dict(orientation="h", y=-0.12, x=0))
    finish("14b_bert_vs_tfidf", fig, "Deep learning test: does a BERT-family encoder (RoBERTa) read comments better?", 480)

# 14c: word map of language that predicts controversy (TF-IDF logistic weights, training months)
if args.tables:
    Q = ex.build_q14()
    tr = Q[Q.month.isin(ex.TRAIN)]
    tm = ex.text_model().fit(tr.text.fillna(""), tr.controversial)
    vec, clf = tm.steps[0][1], tm.steps[1][1]
    coef = pd.Series(clf.coef_[0], index=vec.get_feature_names_out())
    coef = coef[[not re.fullmatch(r"\d+", w) for w in coef.index]]
    pos, neg = coef.nlargest(70), -coef.nsmallest(70)
    cloud_figure("14c_word_map_controversy", "Word maps: words that make a comment more or less likely to be controversial",
                 [("More likely controversial", pos.to_dict(), "Reds"), ("Less likely controversial", neg.to_dict(), "Blues")])

# Preview page with every figure
html = ["<html><head><meta charset='utf-8'><title>NLP/ML Figures</title></head><body style='font-family:sans-serif'>"]
for i, (name, fig) in enumerate(FIGS.items()):
    html.append(f"<h3>{name}</h3>" + fig.to_html(full_html=False, include_plotlyjs="cdn" if i == 0 else False))
(OUT / "preview.html").write_text("\n".join(html) + "</body></html>")
print("preview:", OUT / "preview.html")
