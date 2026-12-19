import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from metrics import *
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
CONDS = ["B0", "P1", "P2", "P3"]; T0 = json.load(open("results/run_info.json"))["T"]
df = pd.read_csv("data/welfake_clean.csv", keep_default_na=False).set_index("id"); ev = json.load(open("data/eval_ids.json"))
Y, L = {}, {}
for s in ["val_eval", "test_eval"]:
    Y[s] = df.loc[ev[s]].label_fake.values
    for c in CONDS: L[c, s] = torch.load(f"results/logits_{c}_{s}.pt").numpy()
# val AUC sanity check
aucs = {c: roc_auc_score(Y["val_eval"], softmax_p(L[c, "val_eval"], T0)) for c in CONDS}; print("val AUC", aucs)
if all(v < 0.40 for v in aucs.values()): print("ALERTA: AUC<0.40 en las 4 condiciones; etiqueta probablemente invertida"); sys.exit(2)
rows, P = [], {}
for c in CONDS:
    Tb = best_T(L[c, "val_eval"], Y["val_eval"])
    for tcfg, T in [("T_fabrica", T0), ("T_opt", Tb)]:
        pv, pt = softmax_p(L[c, "val_eval"], T), softmax_p(L[c, "test_eval"], T)
        thf = best_f1_threshold(Y["val_eval"], pv)
        for tname, thr in [("0.5", 0.5), ("F1val", thf)]:
            for s, p in [("val_eval", pv), ("test_eval", pt)]:
                m = compute(Y[s], p, thr); sel = selective(Y[s], p, thr=thr)
                row = dict(cond=c, split=s, T_cfg=tcfg, T=T, thr_cfg=tname, thr=thr, **m, sel100=sel[1.0], sel80=sel[0.8], sel60=sel[0.6])
                if s == "test_eval":
                    ci = bootstrap_ci(Y[s], p, thr)
                    for k, (lo, hi) in ci.items(): row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
                rows.append(row)
        if tcfg == "T_fabrica": P[c, "val_eval"], P[c, "test_eval"] = pv, pt
M = pd.DataFrame(rows); M.to_csv("results/metricas.csv", index=False)
# paired vs B0 (titular T, thr 0.5, test_eval)
pair = []
for c in CONDS[1:]:
    _, d = bootstrap_ci(Y["test_eval"], P[c, "test_eval"], 0.5, other=P["B0", "test_eval"])
    for k, (mu, lo, hi) in d.items(): pair.append(dict(cond=c, metric=k, diff_vs_B0=mu, lo=lo, hi=hi, signif=not (lo <= 0 <= hi)))
pd.DataFrame(pair).to_csv("results/comparacion_pareada_B0.csv", index=False)
# predictions
pr = []
for s in ["val_eval", "test_eval"]:
    d = pd.DataFrame({"id": ev[s], "split": s, "title": df.loc[ev[s]].title.values, "label_fake": Y[s]})
    for c in CONDS: d[f"P_{c}"] = P[c, s]
    pr.append(d)
PR = pd.concat(pr); PR.to_csv("results/predicciones.csv", index=False)
# TF-IDF reference
tr = df[df.index.isin(pd.read_csv("data/splits.csv").query("split=='train'").id)]
tr = pd.concat([tr[tr.label_fake == 1].sample(5000, random_state=42), tr[tr.label_fake == 0].sample(5000, random_state=42)])
vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2)); X = vec.fit_transform(tr.title + " " + tr.text)
lr = LogisticRegression(max_iter=1000).fit(X, tr.label_fake)
tf = []
for s in ["val_eval", "test_eval"]:
    d = df.loc[ev[s]]; p = lr.predict_proba(vec.transform(d.title + " " + d.text))[:, 1]; tf.append(dict(split=s, **compute(Y[s], p)))
pd.DataFrame(tf).to_csv("results/referencia_tfidf.csv", index=False)
# figures
H = M[(M.T_cfg == "T_fabrica") & (M.thr_cfg == "0.5")]
fig, ax = plt.subplots(1, 4, figsize=(16, 3.5))
for a_, c in zip(ax, CONDS):
    p, y = P[c, "test_eval"], Y["test_eval"]; b = np.minimum((p * 10).astype(int), 9)
    xs = [p[b == i].mean() for i in range(10) if (b == i).any()]; ys = [y[b == i].mean() for i in range(10) if (b == i).any()]
    a_.plot([0, 1], [0, 1], "k--"); a_.plot(xs, ys, "o-"); a_.set_title(f"{c} (test)"); a_.set_xlabel("P(falsa)"); a_.set_ylabel("frac. falsas")
plt.tight_layout(); plt.savefig("results/fig_calibracion.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(14, 3.5))
for a_, c in zip(ax, CONDS):
    r = H[(H.cond == c) & (H.split == "test_eval")].iloc[0]; cm = np.array([[r.tn, r.fp], [r.fn, r.tp]])
    a_.imshow(cm, cmap="Blues"); a_.set_title(c); a_.set_xticks([0, 1], ["real", "falsa"]); a_.set_yticks([0, 1], ["real", "falsa"]); a_.set_xlabel("predicho"); a_.set_ylabel("verdadero")
    for i in range(2):
        for j in range(2): a_.text(j, i, int(cm[i, j]), ha="center", va="center")
plt.tight_layout(); plt.savefig("results/fig_confusion.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 4, figsize=(16, 3.5), sharey=True)
for a_, c in zip(ax, CONDS):
    y = Y["val_eval"]; p = P[c, "val_eval"]; a_.hist(p[y == 1], bins=20, alpha=.6, label="falsa"); a_.hist(p[y == 0], bins=20, alpha=.6, label="real"); a_.set_title(f"{c} (val)"); a_.set_xlabel("P(falsa)")
ax[0].legend(); plt.tight_layout(); plt.savefig("results/fig_hist_P.png", dpi=110); plt.close()
fig, ax = plt.subplots(figsize=(7, 4)); w = .2
for i, (s, col) in enumerate([("val_eval", "C0"), ("test_eval", "C1")]):
    h = H[H.split == s].set_index("cond").loc[CONDS]; ax.bar(np.arange(4) + i * .3 - .15, h.roc_auc, .28, label=f"AUC {s}", color=col)
    ax.plot(np.arange(4) + i * .3 - .15, h.acc, "k_", ms=14)
ax.set_xticks(range(4), CONDS); ax.set_ylim(0, 1); ax.legend(); ax.set_title("ROC-AUC (barras) y accuracy (marca)"); plt.tight_layout(); plt.savefig("results/fig_comparacion.png", dpi=110); plt.close()
fig, ax = plt.subplots(figsize=(6, 4))
for c in CONDS:
    h = H[(H.cond == c) & (H.split == "test_eval")].iloc[0]; ax.plot([100, 80, 60], [h.sel100, h.sel80, h.sel60], "o-", label=c)
ax.invert_xaxis(); ax.set_xlabel("% ejemplos conservados"); ax.set_ylabel("accuracy"); ax.legend(); plt.tight_layout(); plt.savefig("results/fig_selectiva.png", dpi=110); plt.close()
# errors: best val cond (by AUC) and B0
best = max(CONDS, key=lambda c: aucs[c]); out = [f"best_val_cond={best}"]
v = PR[PR.split == "val_eval"]
for c in sorted({best, "B0"}):
    for name, d in [("FN graves (falsa con P baja)", v[v.label_fake == 1].nsmallest(10, f"P_{c}")), ("FP graves (real con P alta)", v[v.label_fake == 0].nlargest(10, f"P_{c}"))]:
        out.append(f"\n## {c} {name}")
        for _, r in d.iterrows(): out.append(f"P={r[f'P_{c}']:.3f} | {r.title[:90]!r} | {df.loc[r.id].text[:200]!r}")
open("results/errores.txt", "w", encoding="utf-8").write("\n".join(out))
print(H[["cond", "split", "acc", "bal_acc", "recall", "f1", "roc_auc", "nll", "ece"]].round(3).to_string()); print(pd.read_csv("results/referencia_tfidf.csv")[["split", "acc", "roc_auc"]]); print(pd.DataFrame(pair).round(3).to_string())
