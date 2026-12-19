import sys, re, glob, os, json, hashlib
import pandas as pd, numpy as np
from sklearn.model_selection import train_test_split
CSV = sys.argv[1]
log = {}
df = pd.read_csv(CSV); log["raw_rows"] = len(df)
first = df.columns[0]; df = df.rename(columns={first: "orig_id"})
df["title"] = df["title"].fillna("").astype(str); df["text"] = df["text"].fillna("").astype(str)
df = df.dropna(subset=["label"]); log["after_label_na"] = len(df)
df = df[(df.title + df.text).str.strip().str.len() >= 80]; log["after_min80"] = len(df)
norm = lambda s: re.sub(r"\s+", " ", s.lower()).strip()
df["key"] = (df.title + " " + df.text).map(norm)
nl = df.groupby("key").label.nunique(); conf = nl[nl > 1].index
df = df[~df.key.isin(conf)]; log["after_conflicting_removed"] = len(df); log["conflicting_keys"] = int(len(conf))
df = df.drop_duplicates("key"); log["after_dedup"] = len(df)
df["label"] = df.label.astype(int); df["label_fake"] = (df.label == 1).astype(int)   # VERIFICADO: en este CSV label=1 = falsa (ver REPORT.md)
df = df.drop(columns="key").reset_index(drop=True); df["id"] = np.arange(len(df))
df[["id","orig_id","title","text","label","label_fake"]].to_csv("data/welfake_clean.csv", index=False)
# splits
ids = df.id.values; y = df.label_fake.values
tr, rest = train_test_split(ids, test_size=0.10, stratify=y, random_state=42)
yr = df.set_index("id").loc[rest, "label_fake"].values
va, te = train_test_split(rest, test_size=0.5, stratify=yr, random_state=42)
sp = pd.concat([pd.DataFrame({"id": tr, "split": "train"}), pd.DataFrame({"id": va, "split": "val"}), pd.DataFrame({"id": te, "split": "test"})]).sort_values("id")
sp.to_csv("data/splits.csv", index=False)
ev = {}
for s in ["val", "test"]:
    d = df[df.id.isin(sp[sp.split == s].id)]
    f = d[d.label_fake == 1].sample(250, random_state=42).id.tolist()
    r = d[d.label_fake == 0].sample(250, random_state=42).id.tolist()
    ev[f"{s}_eval"] = sorted(f + r)
json.dump(ev, open("data/eval_ids.json", "w"))
log["csv_path"] = CSV; log["csv_sha256"] = hashlib.sha256(open(CSV, "rb").read()).hexdigest()
log["split_counts"] = sp.merge(df[["id","label_fake"]]).groupby(["split","label_fake"]).size().unstack().to_dict()
log["mean_chars"] = float((df.title.str.len() + df.text.str.len()).mean())
json.dump(log, open("results/prep_log.json", "w"), indent=1); print(json.dumps(log, indent=1))
# label check
rng = np.random.RandomState(1)
for lab in [0, 1]:
    print(f"\n===== label={lab} =====")
    for _, r in df[df.label == lab].sample(8, random_state=7).iterrows():
        print(f"[{r.id}] len={len(r.text)} | {r.title[:120]!r}\n    {r.text[:200]!r}")
