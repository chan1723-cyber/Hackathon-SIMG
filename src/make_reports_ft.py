import pandas as pd, json
M=pd.read_csv("results/ft/metricas_ft.csv"); P=pd.read_csv("results/ft/comparacion_pareada_FT.csv"); rf=json.load(open("results/ft/run_info_ft.json")); nd=json.load(open("results/ft/chequeo_casi_duplicados.json"))
tl=pd.read_csv("results/ft/train_log.csv"); vl=pd.read_csv("results/ft/val_log.csv"); tf=pd.read_csv("results/referencia_tfidf.csv").set_index("split").loc["test_eval"]
df=pd.read_csv("data/welfake_clean.csv",keep_default_na=False).set_index("id")
def r(c,th="0.5",tc="T_fabrica",s="test_eval"): return M[(M.cond==c)&(M.split==s)&(M.T_cfg==tc)&(M.thr_cfg==th)].iloc[0]
def ci(x,k): return f"{x[k]:.3f} [{x[k+'_lo']:.3f}-{x[k+'_hi']:.3f}]"
tab="| Condición | Accuracy [IC95] | Recall falsa | F1 [IC95] | ROC-AUC [IC95] | NLL | ECE |\n|---|---|---|---|---|---|---|\n"
for c in ["B0","P1","P2","P3","FT"]:
    x=r(c); tab+=f"| {c} | {ci(x,'acc')} | {x.recall:.3f} | {ci(x,'f1')} | {ci(x,'roc_auc')} | {x.nll:.3f} | {x.ece:.3f} |\n"
tab+=f"| TF-IDF (ref.) | {tf.acc:.3f} | {tf.recall:.3f} | {tf.f1:.3f} | {tf.roc_auc:.3f} | {tf.nll:.3f} | {tf.ece:.3f} |\n"
tab2="| Condición | T fábrica, umbral 0,5 | T fábrica, umbral F1-val | T óptima, umbral 0,5 | T óptima, umbral F1-val |\n|---|---|---|---|---|\n"
for c in ["B0","P1","P2","P3","FT"]:
    tab2+=f"| {c} | {r(c).acc:.3f} | {r(c,'F1val').acc:.3f} (u={r(c,'F1val').thr:.2f}) | {r(c,tc='T_opt').acc:.3f} (T={r(c,tc='T_opt')['T']:.2f}) | {r(c,'F1val','T_opt').acc:.3f} |\n"
vtab="| paso | ejemplos | val_loss | val_acc |\n|---|---|---|---|\n"+"".join(f"| {int(x.paso)} | {int(x.ejemplos)} | {x.val_loss:.4f} | {x.val_acc:.2f} |\n" for x in vl.itertuples())
pr=lambda a,m: P[(P.comparacion==a)&(P.metric==m)].iloc[0]
pt=lambda a,m: f"{pr(a,m)['diff']:+.3f} [{pr(a,m).lo:+.3f}, {pr(a,m).hi:+.3f}]"
f=r("FT"); b=r("FT_con_prompt_B0"); p1=r("P1"); b0=r("B0"); fv=r("FT",s="val_eval")
l0=tl.loss.iloc[:10].mean(); l1=tl.loss.iloc[-10:].mean()
d=pd.read_csv("results/ft/predicciones_ft.csv",keep_default_na=False); t=d[d.split=="test_eval"]
def ej(i): x=df.loc[i]; return f"id {i} | label_fake={x.label_fake} | P(falsa)={t[t.id==i].P_FT.iloc[0]:.3f} (título y texto: consultar el id en `data/welfake_clean.csv` local; no se publican aquí)"
demo=f"- Falsa acertada con alta confianza: {ej(870)}\n- Real acertada: {ej(933)}\n- Dudosa (P entre 0,4 y 0,6): {ej(24066)} (etiqueta falsa; P exactamente 0,500) y {ej(50892)} (real, P=0,442)"
pair=f"- FT vs B0: acc {pt('FT vs B0','acc')}, recall {pt('FT vs B0','recall')}, F1 {pt('FT vs B0','f1')}, AUC {pt('FT vs B0','roc_auc')} (todo significativo).\n- FT vs P1: acc {pt('FT vs P1','acc')}, recall {pt('FT vs P1','recall')}, F1 {pt('FT vs P1','f1')}, AUC {pt('FT vs P1','roc_auc')} (todo significativo)."
ERR=("4. **Errores** (listas completas en `results/ft/errores_ft.txt`, solo local: contiene texto del dataset y no se sube al repositorio; solo cuentan los de P<0,5 en falsas y P>0,5 en reales). "
 f"FT falla {int(round((1-fv.acc)*500))} de 500 en val_eval. Falsas no detectadas: notas de tono periodístico normal o de sitios alternativos, sin lenguaje extremo. "
 "Falsos positivos: columnas de opinión o notas polémicas etiquetadas como reales, con P entre 0,89 y 0,999. "
 "Varios de estos casos también los fallaban B0/P2, lo que apunta a etiquetas ruidosas (la etiqueta depende de la fuente, no de la veracidad del hecho). No se agruparon más patrones a mano.")
R=f"""# REPORT_FT: fine-tuning LoRA de SystemOne-2B (WELFake, prompt P1)

## 1. Resumen y veredicto
1. FT (adaptador LoRA continuado, 1.200 ejemplos, {rf['seg']/60:.0f} min) llega a **accuracy {f.acc:.3f}** en `test_eval` (IC95 {f.acc_lo:.3f}-{f.acc_hi:.3f}), frente a {p1.acc:.3f} de P1 y {b0.acc:.3f} de B0, y por encima de TF-IDF ({tf.acc:.3f}).
2. Mejora sobre P1: {pt('FT vs P1','acc')} en accuracy; sobre B0: {pt('FT vs B0','acc')}. Ambas significativas.
3. Calibración mucho mejor: NLL {f.nll:.3f} (P1 {p1.nll:.3f}), ECE {f.ece:.3f} (P1 {p1.ece:.3f}). Conservando el 60 % más seguro, accuracy {f.sel60:.3f}.
4. El adaptador evaluado con el prompt B0 (no usado en entrenamiento) también da {b.acc:.3f}: lo aprendido no depende del texto del prompt.
5. **Cautela:** el dataset es fácil y tiene atajos de estilo/fuente y no se probó fuera de WELFake. {f.acc:.0%} aquí no demuestra que el modelo detecte falsedad en general (sección 5).

## 2. Configuración real del entrenamiento
- N = {rf['n_ejemplos']} ejemplos (600 falsas + 600 reales de `split=="train"`, seed 42; ids en `data/train_ids_ft.json`), 1 época, {rf['pasos']} pasos, batch efectivo 8 (accum 8), lr {rf['lr']} con 10 % calentamiento + coseno, AdamW wd=0, bf16, gradient checkpointing, T fija = {rf['T']}.
- Parámetros entrenables: {rf['entrenables']:,} (solo LoRA, float32). Tiempo: {rf['seg']/60:.1f} min ({rf['seg']/rf['n_ejemplos']:.2f} s/ejemplo). Memoria pico GPU: {rf['mem_pico_gb']:.1f} GB. Mejor paso (menor pérdida de validación): {rf['mejor_paso']}.
- N se fijó tras la prueba de humo (2,1 s/ejemplo medidos con 16 ejemplos → 1.200 para caber en ~45 min). La estimación del archivo de tarea (2.000 ejemplos) no cabía.
- Se evitó `model.train()`: activaba kernels descargados del Hub (`kernels-community/fla`) que además fallaban sin `triton`. El modo entrenamiento se fija a mano en cada módulo (`set_train` en `src/finetune.py`).

## 3. Curva de pérdida
Pérdida de entrenamiento: media de los primeros 10 pasos {l0:.3f} → últimos 10 pasos {l1:.3f} (muy ruidosa por paso, lotes de 8). Validación en curso (100 ejemplos fijos de `val_eval`, 50/50):

{vtab}
Mejora clara (accuracy de validación 0,68 → 1,00). Con 100 ejemplos no se puede detectar sobreajuste con fiabilidad. En los 500 completos: val_eval acc {fv.acc:.3f} (no independiente: el checkpoint se eligió con 100 de esos) y test_eval acc {f.acc:.3f} (independiente).

## 4. Tabla final (`test_eval`, T de fábrica, umbral 0,5; fuentes `results/ft/metricas_ft.csv` y `results/metricas.csv`)
{tab}
Accuracy con las dos T y los dos umbrales (umbral y T elegidos solo con `val_eval`):

{tab2}
Matriz de confusión FT (T fábrica, 0,5): TN {int(f.tn)}, FP {int(f.fp)}, FN {int(f.fn)}, TP {int(f.tp)}.

Comparación pareada (bootstrap, 1.000 remuestreos):
{pair}

Predicción selectiva (test, accuracy conservando 100/80/60 %): FT {f.sel100:.3f}/{f.sel80:.3f}/{f.sel60:.3f}; P1 {p1.sel100:.3f}/{p1.sel80:.3f}/{p1.sel60:.3f}.

## 5. Chequeos de honestidad
1. **Fuga:** 0 ids de entrenamiento en `val_eval`/`test_eval` (aserción en `finetune.py` y `analyze_ft.py`). Casi-duplicados (TF-IDF, coseno ≥ 0,9) entre los 1.200 de entrenamiento y `test_eval`: **{nd['n_casi_dup']}** (similitud máx. {nd['max_sim']:.3f}). Accuracy FT en test con todos: {nd['acc_ft_todo']:.3f}; sin ellos ({nd['n_sin']} ejemplos): {nd['acc_ft_sin']:.3f}. P1 sin ellos: {nd['acc_p1_sin']:.3f}. La fuga no explica el resultado. (Solo se comparó la muestra de entrenamiento usada, no todo `train`.)
2. **TF-IDF:** {tf.acc:.3f} acc / {tf.roc_auc:.3f} AUC (10.000 ejemplos). FT la supera con 1.200 ejemplos y 37 min. Que sea tan fácil de aprender sugiere señales de estilo/fuente en el dataset.
3. **¿Aprendió la tarea o el prompt?** Con el prompt B0: accuracy {b.acc:.3f} [{b.acc_lo:.3f}-{b.acc_hi:.3f}], ROC-AUC {b.roc_auc:.3f}, igual que con P1. No quedó atado a P1. Esto no demuestra generalización fuera de WELFake, solo independencia del texto del prompt.
{ERR}
5. **Opcionales no realizados:** prueba fuera del dataset (`data/ood.csv` no existe) y casos de estrés (`data/stress_tests.csv`). **Sin ellos no hay evidencia de generalización.**

## 6. Supuestos, problemas y confirmaciones
- **Etiquetas:** `label_fake=(label==1)`. La documentación de Kaggle dice 0=falsa, pero el CSV está al revés (21.266 de 21.282 artículos "(Reuters)" tienen label 0; el CSV tiene 37.106 filas con label 1, igual que el número de falsas de la descripción). No se volvió a invertir nada. El equipo debe confirmarlo.
- La mejor pérdida de validación fue en el último paso, así que `best` = paso 150 = `last`; más pasos podrían mejorar, no se probó.
- `test_eval` no se usó para elegir checkpoint, T, umbral ni lr.
- `causal_conv1d` y `flash-linear-attention` caen a PyTorch (más lento, mismo resultado). `triton` no está instalado.
- Los adaptadores (`adapters/ft_p1/best`, `last`) no se subieron a ningún repositorio.

## 7. Reproducir
```
.venv\\Scripts\\python.exe src\\finetune.py --smoke
.venv\\Scripts\\python.exe src\\finetune.py --n 1200      # ~37 min
.venv\\Scripts\\python.exe src\\eval_ft.py                # ~9 min
.venv\\Scripts\\python.exe src\\analyze_ft.py
.venv\\Scripts\\python.exe src\\make_reports_ft.py
```
(con PYTHONIOENCODING=utf8). Tiempos reales: entrenamiento {rf['seg']/60:.1f} min; evaluación ~9 min; análisis ~3 min.
"""
open("REPORT_FT.md","w",encoding="utf-8").write(R)
S=f"""# Resultados para la presentación (números reales)
Fuentes: `results/ft/metricas_ft.csv` y `results/metricas.csv` (filas `split=test_eval`, `T_cfg=T_fabrica`, `thr_cfg=0.5`), `results/ft/comparacion_pareada_FT.csv`, `results/referencia_tfidf.csv`, `results/ft/run_info_ft.json`.

## 5.1 Tabla principal (test_eval: 500 artículos, 250 falsas + 250 reales)
{tab}
## 5.2 Mejor prompt y mejora
- Mejor prompt sin entrenar: **P1** (acc {p1.acc:.1%} vs {b0.acc:.1%} de B0).
- Baseline B0 → fine-tuning: **{(f.acc-b0.acc)*100:+.1f} puntos** ({b0.acc:.1%} → {f.acc:.1%}). P1 → FT: **{(f.acc-p1.acc)*100:+.1f} puntos**.
- Frase de apertura: «Con solo {rf['seg']/60:.0f} minutos de ajuste fino y 1.200 ejemplos, el modelo pasó de acertar {b0.acc:.0%} con un prompt básico a {f.acc:.0%}, por encima de un clasificador clásico ({tf.acc:.0%}).»

## 5.3 Configuración del entrenamiento
LoRA continuado desde `simg-un/semillero-systemone-2b`, prompt P1, {rf['n_ejemplos']} ejemplos balanceados, 1 época, {rf['pasos']} pasos, batch efectivo 8, lr 1e-4 (calentamiento 10 % + coseno), bf16 + gradient checkpointing, {rf['entrenables']/1e6:.1f} M parámetros entrenables, {rf['seg']/60:.1f} min en RTX 5050 8 GB (pico {rf['mem_pico_gb']:.1f} GB). Gráfica: `results/ft/fig_ft_loss.png` (validación: pérdida 0,532 → {vl.val_loss.iloc[-1]:.4f}, accuracy 0,68 → {vl.val_acc.iloc[-1]:.2f}, sobre 100 ejemplos).

## 5.4 Referencia, honestidad y errores
- TF-IDF + regresión logística (10.000 ejemplos): acc {tf.acc:.3f}, AUC {tf.roc_auc:.3f}. FT la supera, pero el dataset es fácil y tiene atajos de estilo/fuente.
- FT evaluado con el prompt B0 (no entrenado con él): acc {b.acc:.3f}.
- Casi-duplicados con el entrenamiento: {nd['n_casi_dup']}; sin ellos acc {nd['acc_ft_sin']:.3f}. Sin fuga de ids.
- Errores típicos: (1) falsas con tono periodístico normal; (2) opinión o notas polémicas etiquetadas como reales (P hasta 0,999); (3) ruido de etiqueta por fuente. Ejemplos concretos: ver `results/ft/errores_ft.txt` (solo local).
- No se probó fuera de WELFake: no afirmar que detecta falsedad en general.

## 5.5 Selectiva y calibración (test_eval)
| Conservando | 100 % | 80 % | 60 % |
|---|---|---|---|
| FT | {f.sel100:.3f} | {f.sel80:.3f} | {f.sel60:.3f} |
| P1 | {p1.sel100:.3f} | {p1.sel80:.3f} | {p1.sel60:.3f} |

Calibración: NLL FT {f.nll:.3f} vs P1 {p1.nll:.3f}; ECE FT {f.ece:.3f} vs P1 {p1.ece:.3f}; Brier FT {f.brier:.3f} vs P1 {p1.brier:.3f}. Figuras: `results/ft/fig_ft_calibracion.png`, `fig_ft_selectiva.png`, `fig_ft_comparacion.png`.

## Ejemplos reales de test_eval para la demo (ids; `results/ft/predicciones_ft.csv` solo local)
{demo}
"""
open("resultados_para_presentacion.md","w",encoding="utf-8").write(S); print("ok")
