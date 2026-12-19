import sys, os, json, time, datetime, hashlib, re, argparse
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd, torch
from common import *
import common, transformers, peft, kagglehub
from prompts import PROMPTS
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
os.makedirs("results", exist_ok=True)
df = pd.read_csv("data/welfake_clean.csv", keep_default_na=False).set_index("id"); ev = json.load(open("data/eval_ids.json"))
json.dump(PROMPTS, open("results/prompts.json", "w"), indent=1, ensure_ascii=False)
# P3 examples must not be in the dataset
ex = ["secret elite plan to microchip", "common vegetable cures cancer in 24 hours", "central bank kept interest rates unchanged on wednesday", "city council voted 7-2 on tuesday to approve a new transit budget"]
blob = (df.title.fillna("") + " " + df.text.fillna("")).str.lower().str.replace(r"\s+", " ", regex=True)
print("P3 example hits in dataset:", {e: int(blob.str.contains(e, regex=False).sum()) for e in ex})
T = cfg["temperatures"]["noul"]; print("T =", T, "AMP =", AMP)
rend, lens, times = [], {}, {}
for c, q in PROMPTS.items():
    d = df.loc[ev["val_eval"][0]]; ids, _ = codificar(preparar_estado(d.title, d.text), q)
    rend.append(f"===== {c} =====\n{tok.decode(ids[0])}\n")
open("results/prompts_renderizados.txt", "w", encoding="utf-8").write("\n".join(rend))
for split in ["val_eval", "test_eval"]:
    idl = ev[split][:8] if a.smoke else ev[split]
    estados = [preparar_estado(df.loc[i].title, df.loc[i].text) for i in idl]
    for c, q in PROMPTS.items():
        t0 = time.time(); L = logits_de(estados, q); times[f"{c}_{split}"] = time.time() - t0
        lens.setdefault(c, []).extend(codificar(s, q)[0].shape[1] for s in estados[:50])
        if not a.smoke: torch.save(L, f"results/logits_{c}_{split}.pt")
        print(split, c, tuple(L.shape), f"{times[f'{c}_{split}']:.0f}s", flush=True)
info = dict(date=str(datetime.datetime.now()), gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__, kagglehub=kagglehub.__version__,
            model_repo=REPO, T=T, amp=str(AMP), prompt_tokens={c: dict(mean=float(np.mean(v)), max=int(max(v))) for c, v in lens.items()},
            seconds=times, total_seconds=sum(times.values()), smoke=a.smoke, **{k: v for k, v in json.load(open("results/prep_log.json")).items() if k in ("csv_path", "csv_sha256")})
try:
    from huggingface_hub import model_info; info["model_revision"] = model_info(REPO).sha
except Exception as e: info["model_revision"] = f"unknown ({e})"
json.dump(info, open("results/run_info.json" if not a.smoke else "results/run_info_smoke.json", "w"), indent=1)
print(json.dumps(info["prompt_tokens"]), info["total_seconds"])
