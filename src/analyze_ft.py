import sys, os, json
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
from metrics import *
from sklearn.feature_extraction.text import TfidfVectorizer
D = "results/ft/"; T0 = json.load(open("results/run_info.json"))["T"]
df = pd.read_csv("data/welfake_clean.csv", keep_default_na=False).set_index("id"); ev = json.load(open("data/eval_ids.json"))
Y = {s: df.loc[ev[s]].label_fake.values for s in ev}
LG = {}
for c in ["B0", "P1", "P2", "P3"]:
    for s in ev: LG[c, s] = torch.load(f"results/logits_{c}_{s}.pt").numpy()
for s in ev: LG["FT", s] = torch.load(D + f"logits_FT_{s}.pt").numpy()
LG["FTB0", "test_eval"] = torch.load(D + "logits_FTB0_test_eval.pt").numpy()
CONDS = ["B0", "P1", "P2", "P3", "FT"]
rows, P = [], {}
for c in CONDS:
    Tb = best_T(LG[c, "val_eval"], Y["val_eval"])
    for tcfg, T in [("T_fabrica", T0), ("T_opt", Tb)]:
        pv, pt = softmax_p(LG[c, "val_eval"], T), softmax_p(LG[c, "test_eval"], T); thf = best_f1_threshold(Y["val_eval"], pv)
        for tname, thr in [("0.5", 0.5), ("F1val", thf)]:
            for s, p in [("val_eval", pv), ("test_eval", pt)]:
                m = compute(Y[s], p, thr); sel = selective(Y[s], p, thr=thr)
                row = dict(cond=c, split=s, T_cfg=tcfg, T=T, thr_cfg=tname, thr=thr, **m, sel100=sel[1.0], sel80=sel[0.8], sel60=sel[0.6])
                if s == "test_eval":
                    for k, (lo, hi) in bootstrap_ci(Y[s], p, thr).items(): row[f"{k}_lo"], row[f"{k}_hi"] = lo, hi
                rows.append(row)
        if tcfg == "T_fabrica": P[c, "val_eval"], P[c, "test_eval"] = pv, pt
# B0 evaluado con el adaptador entrenado (prompt no visto en entrenamiento)
pb = softmax_p(LG["FTB0", "test_eval"], T0); P["FTB0", "test_eval"] = pb
rows.append(dict(cond="FT_con_prompt_B0", split="test_eval", T_cfg="T_fabrica", T=T0, thr_cfg="0.5", thr=0.5, **compute(Y["test_eval"], pb), **{f"{k}_{b}": v for k, (lo, hi) in bootstrap_ci(Y["test_eval"], pb).items() for b, v in [("lo", lo), ("hi", hi)]}))
M = pd.DataFrame(rows); M.to_csv(D + "metricas_ft.csv", index=False)
pair = []
for ref in ["B0", "P1"]:
    _, d = bootstrap_ci(Y["test_eval"], P["FT", "test_eval"], 0.5, other=P[ref, "test_eval"])
    for k, (mu, lo, hi) in d.items(): pair.append(dict(comparacion=f"FT vs {ref}", metric=k, diff=mu, lo=lo, hi=hi, signif=not (lo <= 0 <= hi)))
pd.DataFrame(pair).to_csv(D + "comparacion_pareada_FT.csv", index=False)
pr = []
for s in ev:
    d = pd.DataFrame({"id": ev[s], "split": s, "title": df.loc[ev[s]].title.values, "label_fake": Y[s]})
    for c in CONDS: d[f"P_{c}"] = P[c, s]
    pr.append(d)
PR = pd.concat(pr); PR.to_csv(D + "predicciones_ft.csv", index=False)
# --- chequeos de honestidad ---
tids = json.load(open("data/train_ids_ft.json")); assert not (set(tids) & (set(ev["val_eval"]) | set(ev["test_eval"]))); fuga = 0
sp = pd.read_csv("data/splits.csv").set_index("id").split; assert (sp.loc[tids] == "train").all()
txt = lambda ids: (df.loc[ids].title + " " + df.loc[ids].text).tolist()
vec = TfidfVectorizer(max_features=50000, ngram_range=(1, 2), sublinear_tf=True).fit(txt(tids) + txt(ev["test_eval"]))
S = (vec.transform(txt(ev["test_eval"])) @ vec.transform(txt(tids)).T).toarray(); mx = S.max(1); nd = mx >= 0.9
pt = P["FT", "test_eval"]; yt = Y["test_eval"]; pb1 = P["P1", "test_eval"]
nd_info = dict(n_casi_dup=int(nd.sum()), max_sim=float(mx.max()), fuga_ids=fuga, acc_ft_todo=float(((pt >= .5) == yt).mean()), acc_ft_sin=float(((pt[~nd] >= .5) == yt[~nd]).mean()),
               acc_p1_todo=float(((pb1 >= .5) == yt).mean()), acc_p1_sin=float(((pb1[~nd] >= .5) == yt[~nd]).mean()), n_sin=int((~nd).sum()),
               acc_ft_con=float(((pt[nd] >= .5) == yt[nd]).mean()) if nd.any() else None)
json.dump(nd_info, open(D + "chequeo_casi_duplicados.json", "w"), indent=1); print(nd_info)
# errores FT en val
v = PR[(PR.split == "val_eval")]; out = []
for name, d in [("FN graves (falsa con P baja)", v[v.label_fake == 1].nsmallest(10, "P_FT")), ("FP graves (real con P alta)", v[v.label_fake == 0].nlargest(10, "P_FT"))]:
    out.append(f"## FT {name}")
    for _, r in d.iterrows(): out.append(f"P={r.P_FT:.3f} | {r.title[:90]!r} | {df.loc[r.id].text[:200]!r}")
open(D + "errores_ft.txt", "w", encoding="utf-8").write("\n".join(out))
# --- figuras ---
COL = {"B0": "#6b7280", "P1": "#2563eb", "P2": "#d97706", "P3": "#9333ea", "FT": "#dc2626", "TF-IDF": "#16a34a"}
tl = pd.read_csv(D + "train_log.csv"); vl = pd.read_csv(D + "val_log.csv")
fig, ax = plt.subplots(figsize=(7, 4)); ax.plot(tl.paso, tl.loss, alpha=.3, label="entrenamiento (por paso)"); ax.plot(tl.paso, tl.loss.rolling(10, min_periods=1).mean(), label="entrenamiento (media móvil 10)")
ax.plot(vl.paso, vl.val_loss, "o-", color="C3", label="validación (100 ej.)"); ax.set_xlabel("paso del optimizador (8 ejemplos)"); ax.set_ylabel("pérdida"); ax.legend(); plt.tight_layout(); plt.savefig(D + "fig_ft_loss.png", dpi=110); plt.close()
H = lambda c, s, th="0.5": M[(M.cond == c) & (M.split == s) & (M.T_cfg == "T_fabrica") & (M.thr_cfg == th)].iloc[0]
tf = pd.read_csv("results/referencia_tfidf.csv").set_index("split").loc["test_eval"]
names = CONDS + ["TF-IDF"]; acc = [H(c, "test_eval").acc for c in CONDS] + [tf.acc]; auc = [H(c, "test_eval").roc_auc for c in CONDS] + [tf.roc_auc]
fig, ax = plt.subplots(figsize=(8, 4)); x = np.arange(6)
ax.bar(x - .2, acc, .38, color=[COL[n] for n in names], label="accuracy"); ax.bar(x + .2, auc, .38, color=[COL[n] for n in names], alpha=.45, label="ROC-AUC")
for i, (a_, b_) in enumerate(zip(acc, auc)): ax.text(i - .2, a_ + .01, f"{a_:.2f}", ha="center", fontsize=8); ax.text(i + .2, b_ + .01, f"{b_:.2f}", ha="center", fontsize=8)
ax.set_xticks(x, names); ax.set_ylim(0, 1.08); ax.set_title("test_eval: accuracy (oscuro) y ROC-AUC (claro), umbral 0,5"); plt.tight_layout(); plt.savefig(D + "fig_ft_comparacion.png", dpi=110); plt.close()
fig, ax = plt.subplots(1, 2, figsize=(9, 4))
for a_, c in zip(ax, ["P1", "FT"]):
    p = P[c, "test_eval"]; b = np.minimum((p * 10).astype(int), 9); a_.plot([0, 1], [0, 1], "k--")
    a_.plot([p[b == i].mean() for i in range(10) if (b == i).any()], [yt[b == i].mean() for i in range(10) if (b == i).any()], "o-", color=COL[c]); a_.set_title(f"{c} (test) ECE={H(c,'test_eval').ece:.3f}"); a_.set_xlabel("P(falsa)"); a_.set_ylabel("fracción falsas")
plt.tight_layout(); plt.savefig(D + "fig_ft_calibracion.png", dpi=110); plt.close()
fig, ax = plt.subplots(figsize=(6, 4))
for c in ["B0", "P1", "FT"]:
    h = H(c, "test_eval"); ax.plot([100, 80, 60], [h.sel100, h.sel80, h.sel60], "o-", color=COL[c], label=c)
ax.axhline(tf.acc, color=COL["TF-IDF"], ls="--", label="TF-IDF (100 %)"); ax.invert_xaxis(); ax.set_xlabel("% de ejemplos más seguros"); ax.set_ylabel("accuracy"); ax.legend(); plt.tight_layout(); plt.savefig(D + "fig_ft_selectiva.png", dpi=110); plt.close()
show = M[(M.split == "test_eval") & (M.T_cfg == "T_fabrica")][["cond", "thr_cfg", "acc", "recall", "f1", "roc_auc", "nll", "ece", "sel80", "sel60"]].round(3)
print(show.to_string()); print(pd.DataFrame(pair).round(3).to_string())
