import numpy as np
from sklearn.metrics import (accuracy_score, balanced_accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, average_precision_score, brier_score_loss, confusion_matrix)

def softmax_p(logits, T):
    z = np.asarray(logits, dtype=np.float64) / T
    z = z - z.max(1, keepdims=True); e = np.exp(z)
    return (e / e.sum(1, keepdims=True))[:, 0]          # P(falsa)

def nll(y, p, eps=1e-12):
    p = np.clip(p, eps, 1 - eps); return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))

def ece(y, p, bins=10):
    idx = np.minimum((p * bins).astype(int), bins - 1); e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any(): e += m.mean() * abs(y[m].mean() - p[m].mean())
    return float(e)

def best_T(logits, y, grid=np.round(np.arange(0.5, 3.0001, 0.05), 2)):
    return float(grid[int(np.argmin([nll(y, softmax_p(logits, t)) for t in grid]))])

def best_f1_threshold(y, p):
    ths = np.unique(np.round(p, 4)); fs = [f1_score(y, (p >= t).astype(int), zero_division=0) for t in ths]
    return float(ths[int(np.argmax(fs))])

def compute(y, p, thr=0.5):
    yh = (p >= thr).astype(int); tn, fp, fn, tp = confusion_matrix(y, yh, labels=[0, 1]).ravel()
    return dict(acc=accuracy_score(y, yh), bal_acc=balanced_accuracy_score(y, yh),
                precision=precision_score(y, yh, zero_division=0), recall=recall_score(y, yh, zero_division=0),
                f1=f1_score(y, yh, zero_division=0), roc_auc=roc_auc_score(y, p), avg_prec=average_precision_score(y, p),
                nll=nll(y, p), brier=brier_score_loss(y, p), ece=ece(y, p), tn=tn, fp=fp, fn=fn, tp=tp)

def selective(y, p, fracs=(1.0, 0.8, 0.6), thr=0.5):
    order = np.argsort(-np.maximum(p, 1 - p)); out = {}
    for f in fracs:
        k = int(round(len(y) * f)); sel = order[:k]
        out[f] = float(((p[sel] >= thr).astype(int) == y[sel]).mean())
    return out

def bootstrap_ci(y, p, thr=0.5, n=1000, seed=0, other=None):
    rng = np.random.RandomState(seed); N = len(y); res = {k: [] for k in ["acc", "recall", "f1", "roc_auc"]}; diffs = {k: [] for k in res}
    for _ in range(n):
        i = rng.randint(0, N, N)
        if len(np.unique(y[i])) < 2: continue
        m = compute(y[i], p[i], thr)
        for k in res: res[k].append(m[k])
        if other is not None:
            mo = compute(y[i], other[i], thr)
            for k in res: diffs[k].append(m[k] - mo[k])
    ci = {k: (float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in res.items()}
    if other is None: return ci
    return ci, {k: (float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))) for k, v in diffs.items()}
