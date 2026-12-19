# Resultados para la presentación (números reales)
Fuentes: `results/ft/metricas_ft.csv` y `results/metricas.csv` (filas `split=test_eval`, `T_cfg=T_fabrica`, `thr_cfg=0.5`), `results/ft/comparacion_pareada_FT.csv`, `results/referencia_tfidf.csv`, `results/ft/run_info_ft.json`.

## 5.1 Tabla principal (test_eval: 500 artículos, 250 falsas + 250 reales)
| Condición | Accuracy [IC95] | Recall falsa | F1 [IC95] | ROC-AUC [IC95] | NLL | ECE |
|---|---|---|---|---|---|---|
| B0 | 0.738 [0.698-0.774] | 0.552 | 0.678 [0.625-0.724] | 0.879 [0.847-0.907] | 0.530 | 0.181 |
| P1 | 0.786 [0.752-0.820] | 0.644 | 0.751 [0.708-0.794] | 0.892 [0.861-0.918] | 0.501 | 0.152 |
| P2 | 0.668 [0.624-0.708] | 0.360 | 0.520 [0.455-0.580] | 0.908 [0.880-0.932] | 0.614 | 0.239 |
| P3 | 0.684 [0.644-0.726] | 0.392 | 0.554 [0.486-0.612] | 0.907 [0.878-0.930] | 0.616 | 0.238 |
| FT | 0.990 [0.980-0.998] | 0.988 | 0.990 [0.980-0.998] | 0.999 [0.997-1.000] | 0.047 | 0.010 |
| TF-IDF (ref.) | 0.912 | 0.924 | 0.913 | 0.977 | 0.252 | 0.091 |

## 5.2 Mejor prompt y mejora
- Mejor prompt sin entrenar: **P1** (acc 78.6% vs 73.8% de B0).
- Baseline B0 → fine-tuning: **+25.2 puntos** (73.8% → 99.0%). P1 → FT: **+20.4 puntos**.
- Frase de apertura: «Con solo 37 minutos de ajuste fino y 1.200 ejemplos, el modelo pasó de acertar 74% con un prompt básico a 99%, por encima de un clasificador clásico (91%).»

## 5.3 Configuración del entrenamiento
LoRA continuado desde `simg-un/semillero-systemone-2b`, prompt P1, 1200 ejemplos balanceados, 1 época, 150 pasos, batch efectivo 8, lr 1e-4 (calentamiento 10 % + coseno), bf16 + gradient checkpointing, 16.8 M parámetros entrenables, 36.9 min en RTX 5050 8 GB (pico 4.1 GB). Gráfica: `results/ft/fig_ft_loss.png` (validación: pérdida 0,532 → 0.0010, accuracy 0,68 → 1.00, sobre 100 ejemplos).

## 5.4 Referencia, honestidad y errores
- TF-IDF + regresión logística (10.000 ejemplos): acc 0.912, AUC 0.977. FT la supera, pero el dataset es fácil y tiene atajos de estilo/fuente.
- FT evaluado con el prompt B0 (no entrenado con él): acc 0.990.
- Casi-duplicados con el entrenamiento: 3; sin ellos acc 0.990. Sin fuga de ids.
- Errores típicos: (1) falsas con tono periodístico normal; (2) opinión o notas polémicas etiquetadas como reales (P hasta 0,999); (3) ruido de etiqueta por fuente. Ejemplos concretos: ver `results/ft/errores_ft.txt` (solo local).
- No se probó fuera de WELFake: no afirmar que detecta falsedad en general.

## 5.5 Selectiva y calibración (test_eval)
| Conservando | 100 % | 80 % | 60 % |
|---|---|---|---|
| FT | 0.990 | 0.998 | 1.000 |
| P1 | 0.786 | 0.797 | 0.857 |

Calibración: NLL FT 0.047 vs P1 0.501; ECE FT 0.010 vs P1 0.152; Brier FT 0.009 vs P1 0.166. Figuras: `results/ft/fig_ft_calibracion.png`, `fig_ft_selectiva.png`, `fig_ft_comparacion.png`.

## Ejemplos reales de test_eval para la demo (ids; `results/ft/predicciones_ft.csv` solo local)
- Falsa acertada con alta confianza: id 870 | label_fake=1 | P(falsa)=0.999 (título y texto: consultar el id en `data/welfake_clean.csv` local; no se publican aquí)
- Real acertada: id 933 | label_fake=0 | P(falsa)=0.000 (título y texto: consultar el id en `data/welfake_clean.csv` local; no se publican aquí)
- Dudosa (P entre 0,4 y 0,6): id 24066 | label_fake=1 | P(falsa)=0.500 (título y texto: consultar el id en `data/welfake_clean.csv` local; no se publican aquí) (etiqueta falsa; P exactamente 0,500) y id 50892 | label_fake=0 | P(falsa)=0.442 (título y texto: consultar el id en `data/welfake_clean.csv` local; no se publican aquí) (real, P=0,442)
