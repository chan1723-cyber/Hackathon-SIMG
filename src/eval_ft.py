import sys, os, json, time
sys.path.insert(0, os.path.dirname(__file__))
import pandas as pd, torch
import common
from common import logits_de, preparar_estado, cfg
from prompts import PROMPTS
AD = sys.argv[1] if len(sys.argv) > 1 else "adapters/ft_p1/best"
common.modelo.load_adapter(AD, adapter_name="ft"); common.modelo.set_adapter("ft")
print("adaptador activo:", common.modelo.active_adapter, "T =", cfg["temperatures"]["noul"], flush=True)
df = pd.read_csv("data/welfake_clean.csv", keep_default_na=False).set_index("id"); ev = json.load(open("data/eval_ids.json"))
st = {s: [preparar_estado(df.loc[i].title, df.loc[i].text) for i in ev[s]] for s in ev}
os.makedirs("results/ft", exist_ok=True); t = {}
for name, split, q in [("FT", "val_eval", "P1"), ("FT", "test_eval", "P1"), ("FTB0", "test_eval", "B0")]:
    t0 = time.time(); L = logits_de(st[split], PROMPTS[q]); t[f"{name}_{split}"] = time.time() - t0
    torch.save(L, f"results/ft/logits_{name}_{split}.pt"); print(name, split, tuple(L.shape), f"{t[f'{name}_{split}']:.0f}s", flush=True)
json.dump(t, open("results/ft/eval_times.json", "w"))
