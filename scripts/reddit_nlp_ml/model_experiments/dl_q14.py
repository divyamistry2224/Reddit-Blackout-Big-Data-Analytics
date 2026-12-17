"""Q14 with a deep text encoder: frozen twitter-RoBERTa embeddings (mean-pooled) -> classifier score, stacked into HGB.
"""
import json, sys, time
from pathlib import Path

import numpy as np

DATA, OUT = Path(sys.argv[1]), Path(sys.argv[2])
OUT.mkdir(parents=True, exist_ok=True)
sys.argv = [sys.argv[0], str(DATA), str(OUT), "none"]          
sys.path.insert(0, str(Path(__file__).parent))
import experiments as ex  # noqa: E402

import torch  # noqa: E402
from transformers import AutoModel, AutoTokenizer  # noqa: E402
from sklearn.linear_model import LogisticRegression  # noqa: E402
from sklearn.model_selection import GroupKFold, cross_val_predict 
from sklearn.neural_network import MLPClassifier  # noqa: E402
from sklearn.pipeline import make_pipeline  # noqa: E402
from sklearn.preprocessing import StandardScaler  # noqa: E402

ENCODER = "cardiffnlp/twitter-roberta-base-sentiment-latest"   
torch.set_num_threads(2)
T0 = time.time()
log = lambda *a: print(f"[{time.time() - T0:6.0f}s]", *a, flush=True)

Q = ex.build_q14()
Q = Q[Q.month.isin(ex.TRAIN + ex.TEST)].reset_index(drop=True)
log(f"{len(Q):,} comments to embed")

# Embeddings (resumable, length-sorted batches)
emb_path = OUT / "q14_roberta_emb.npy"
if emb_path.exists():
    E = np.load(emb_path)
else:
    tok = AutoTokenizer.from_pretrained(ENCODER)
    model = AutoModel.from_pretrained(ENCODER).eval()
    texts = Q.text.fillna("").str.slice(0, 2000).tolist()
    order = np.argsort([len(t) for t in texts])
    E = np.zeros((len(texts), model.config.hidden_size), dtype=np.float32)
    bs = 64
    with torch.inference_mode():
        for b, start in enumerate(range(0, len(order), bs)):
            idx = order[start:start + bs]
            enc = tok([texts[i] for i in idx], padding=True, truncation=True, max_length=128, return_tensors="pt")
            h = model(**enc).last_hidden_state
            m = enc["attention_mask"].unsqueeze(-1).float()
            E[idx] = ((h * m).sum(1) / m.sum(1).clamp(min=1)).numpy()
            if b % 50 == 0:
                log(f"embedded {start + len(idx):,}/{len(order):,}")
    np.save(emb_path, E)
log("embeddings ready", E.shape)

# Models
tr_mask, te_mask = Q.month.isin(ex.TRAIN).values, Q.month.isin(ex.TEST).values
groups = Q.month.values[tr_mask]
cv = GroupKFold(n_splits=5)
emb_models = {
    "logistic on embeddings": lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.05, max_iter=3000)),
    "MLP on embeddings": lambda: make_pipeline(StandardScaler(), MLPClassifier(hidden_layer_sizes=(256,), alpha=1e-2,
                                                                                early_stopping=True, max_iter=200,
                                                                                random_state=0)),
}
rows = []
for lab in ["controversial", "downvoted", "either"]:
    Qx = ex.sub_rates(Q.copy(), ex.TRAIN)
    tr, te = Qx[tr_mask].reset_index(drop=True), Qx[te_mask].reset_index(drop=True)
    tr, te = ex.add_text_score(tr, te, lab, "text", "text_score")      # TF-IDF score, as in the notebook
    y_tr, y_te = tr[lab].values, te[lab].values
    feats = ex.q14_feats(Qx, lab)
    base = ex.fit_score(lambda: ex.hgb(learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=100,
                                       l2_regularization=5.0), tr, te, feats, lab)
    rows.append({"label": lab, "model": "TF-IDF + context + author (regularised HGB)", **ex.evaluate(y_te, base),
                 "AP_CI": ex.ap_ci(y_te, base)})
    rows.append({"label": lab, "model": "TF-IDF text only", **ex.evaluate(y_te, te.text_score.values)})
    for name, make in emb_models.items():
        oof = cross_val_predict(make(), E[tr_mask], y_tr, groups=groups, cv=cv, method="predict_proba")[:, 1]
        s_te = make().fit(E[tr_mask], y_tr).predict_proba(E[te_mask])[:, 1]
        rows.append({"label": lab, "model": f"RoBERTa text only ({name})", **ex.evaluate(y_te, s_te),
                     "AP_CI": ex.ap_ci(y_te, s_te)})
        tr["emb_score"], te["emb_score"] = oof, s_te
        for combo, f in [("RoBERTa replaces TF-IDF", ["emb_score"] + feats[1:]),
                         ("RoBERTa + TF-IDF", ["emb_score"] + feats)]:
            s = ex.fit_score(lambda: ex.hgb(learning_rate=0.05, max_iter=600, max_leaf_nodes=15, min_samples_leaf=100,
                                            l2_regularization=5.0), tr, te, f, lab)
            rows.append({"label": lab, "model": f"{combo}, + context + author ({name})", **ex.evaluate(y_te, s),
                         "AP_CI": ex.ap_ci(y_te, s), "AP_gain_vs_TFIDF_CI": ex.ap_diff_ci(y_te, base, s)})
        log(lab, name, "done")
    json.dump(rows, open(OUT / "q14_dl_results.json", "w"), indent=1, default=float)
log("done")
