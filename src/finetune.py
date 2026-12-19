import sys, os, json, math, random, time, argparse, csv
sys.path.insert(0, os.path.dirname(__file__))
import numpy as np, pandas as pd, torch, torch.nn.functional as F
ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); ap.add_argument("--n", type=int, default=2000)
ap.add_argument("--lr", type=float, default=1e-4); ap.add_argument("--max_min", type=float, default=50); ap.add_argument("--out", default="adapters/ft_p1")
a = ap.parse_args()
from common import modelo, tok, cfg, dispositivo, codificar, logits_opciones, preparar_estado
from prompts import PROMPTS
Q = PROMPTS["P1"]; T = cfg["temperatures"]["noul"]; ACCUM, LR, N = 8, a.lr, (16 if a.smoke else a.n)
random.seed(42); torch.manual_seed(42); np.random.seed(42)
os.makedirs("results/ft", exist_ok=True); os.makedirs(a.out, exist_ok=True)
df = pd.read_csv("data/welfake_clean.csv", keep_default_na=False).merge(pd.read_csv("data/splits.csv"), on="id")
ev = json.load(open("data/eval_ids.json")); evset = set(ev["val_eval"]) | set(ev["test_eval"])
tr = df[df.split == "train"]
muestra = pd.concat([tr[tr.label_fake == 1].sample(N // 2, random_state=42), tr[tr.label_fake == 0].sample(N // 2, random_state=42)]).sample(frac=1, random_state=42)
assert not (set(muestra.id) & evset), "FUGA: ids de entrenamiento en val_eval/test_eval"
assert (muestra.split == "train").all()
if not a.smoke: json.dump(muestra.id.tolist(), open("data/train_ids_ft.json", "w"))
vd = df[df.id.isin(ev["val_eval"])]
val_chk = list(pd.concat([vd[vd.label_fake == 1].sample(50, random_state=42), vd[vd.label_fake == 0].sample(50, random_state=42)]).itertuples())
for n, p in modelo.named_parameters():
    p.requires_grad = "lora_" in n
    if p.requires_grad and p.dtype != torch.float32: p.data = p.data.float()
params = [p for p in modelo.parameters() if p.requires_grad]
print("entrenables:", sum(p.numel() for p in params), "dtype:", {str(p.dtype) for p in params}, flush=True)
modelo.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False}); modelo.enable_input_require_grads(); modelo.config.use_cache = False
opt = torch.optim.AdamW(params, lr=LR, weight_decay=0.0)
pasos = N // ACCUM; calent = max(1, int(0.1 * pasos))
lr_at = lambda s: LR * (s + 1) / calent if s < calent else LR * 0.5 * (1 + math.cos(math.pi * (s - calent) / max(1, pasos - calent)))
estado = lambda r: preparar_estado(r.title, r.text); objetivo = lambda r: 0 if r.label_fake == 1 else 1

def set_train(flag):
    # evita PreTrainedModel.train(), que activa kernels descargados del Hub (kernels-community/fla)
    for m in modelo.modules(): m.training = flag

@torch.no_grad()
def validar(filas):
    set_train(False); L = 0; ok = 0
    for r in filas:
        lg = logits_opciones(*codificar(estado(r), Q)).unsqueeze(0); y = torch.tensor([objetivo(r)], device=dispositivo)
        L += F.cross_entropy(lg / T, y).item(); ok += int(lg.argmax(-1).item() == y.item())
    set_train(True); return L / len(filas), ok / len(filas)

tl = open("results/ft/train_log.csv" if not a.smoke else "results/ft/train_log_smoke.csv", "w", newline=""); tw = csv.writer(tl); tw.writerow(["paso", "ejemplos", "loss", "lr", "seg", "mem_gb"])
vl_f = open("results/ft/val_log.csv" if not a.smoke else "results/ft/val_log_smoke.csv", "w", newline=""); vw = csv.writer(vl_f); vw.writerow(["paso", "ejemplos", "val_loss", "val_acc", "seg"])
if not a.smoke:
    v0 = validar(val_chk); vw.writerow([0, 0, v0[0], v0[1], 0]); vl_f.flush(); print("val inicial (paso 0):", v0, flush=True); mejor = v0[0]
else: mejor = 1e9
set_train(True); t0 = time.time(); acum = []; mejor_paso = 0; parado = False; vistos = 0
torch.cuda.reset_peak_memory_stats()
for i, r in enumerate(muestra.itertuples()):
    ids, n = codificar(estado(r), Q); lg = logits_opciones(ids, n)
    loss = F.cross_entropy((lg / T).unsqueeze(0), torch.tensor([objetivo(r)], device=dispositivo))
    if not torch.isfinite(loss): print("PÉRDIDA NO FINITA en ejemplo", i, loss.item()); sys.exit(3)
    (loss / ACCUM).backward(); acum.append(loss.item()); vistos = i + 1
    if vistos % ACCUM == 0:
        paso = vistos // ACCUM
        for g in opt.param_groups: g["lr"] = lr_at(paso - 1)
        torch.nn.utils.clip_grad_norm_(params, 1.0); opt.step(); opt.zero_grad(set_to_none=True)
        ml = float(np.mean(acum)); acum = []; seg = time.time() - t0
        tw.writerow([paso, vistos, ml, opt.param_groups[0]["lr"], seg, torch.cuda.max_memory_allocated() / 2**30]); tl.flush()
        if paso % 5 == 0 or a.smoke: print(f"paso {paso}/{pasos} loss {ml:.4f} {seg/60:.1f} min ({seg/vistos:.2f} s/ej)", flush=True)
        if not a.smoke and paso % 50 == 0:
            vl, va = validar(val_chk); vw.writerow([paso, vistos, vl, va, time.time() - t0]); vl_f.flush(); print(f"  VAL paso {paso}: loss {vl:.4f} acc {va:.3f}", flush=True)
            if vl < mejor: mejor = vl; mejor_paso = paso; modelo.save_pretrained(a.out + "/best")
        if (time.time() - t0) / 60 > a.max_min: print("TIEMPO MÁXIMO: parada limpia"); parado = True; break
dur = time.time() - t0
if not a.smoke:
    modelo.save_pretrained(a.out + "/last")
    if mejor_paso == 0: print("AVISO: ninguna validación mejoró el paso 0; 'best' no se guardó"); 
    json.dump(dict(n_ejemplos=vistos, n_plan=N, pasos=vistos // ACCUM, lr=LR, accum=ACCUM, T=T, seg=dur, mem_pico_gb=torch.cuda.max_memory_allocated() / 2**30,
                   entrenables=sum(p.numel() for p in params), mejor_paso=mejor_paso, mejor_val_loss=mejor, parada_por_tiempo=parado), open("results/ft/run_info_ft.json", "w"), indent=1)
print(f"FIN: {vistos} ejemplos en {dur/60:.1f} min ({dur/vistos:.2f} s/ej), mem pico {torch.cuda.max_memory_allocated()/2**30:.1f} GB")
