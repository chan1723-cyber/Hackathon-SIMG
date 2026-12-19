# REPORT_FT: fine-tuning LoRA de SystemOne-2B (WELFake, prompt P1)

## 1. Resumen y veredicto
1. FT (adaptador LoRA continuado, 1.200 ejemplos, 37 min) llega a **accuracy 0.990** en `test_eval` (IC95 0.980-0.998), frente a 0.786 de P1 y 0.738 de B0, y por encima de TF-IDF (0.912).
2. Mejora sobre P1: +0.204 [+0.168, +0.238] en accuracy; sobre B0: +0.252 [+0.216, +0.292]. Ambas significativas.
3. Calibración mucho mejor: NLL 0.047 (P1 0.501), ECE 0.010 (P1 0.152). Conservando el 60 % más seguro, accuracy 1.000.
4. El adaptador evaluado con el prompt B0 (no usado en entrenamiento) también da 0.990: lo aprendido no depende del texto del prompt.
5. **Cautela:** el dataset es fácil y tiene atajos de estilo/fuente y no se probó fuera de WELFake. 99% aquí no demuestra que el modelo detecte falsedad en general (sección 5).

## 2. Configuración real del entrenamiento
- N = 1200 ejemplos (600 falsas + 600 reales de `split=="train"`, seed 42; ids en `data/train_ids_ft.json`), 1 época, 150 pasos, batch efectivo 8 (accum 8), lr 0.0001 con 10 % calentamiento + coseno, AdamW wd=0, bf16, gradient checkpointing, T fija = 1.07.
- Parámetros entrenables: 16,819,200 (solo LoRA, float32). Tiempo: 36.9 min (1.85 s/ejemplo). Memoria pico GPU: 4.1 GB. Mejor paso (menor pérdida de validación): 150.
- N se fijó tras la prueba de humo (2,1 s/ejemplo medidos con 16 ejemplos → 1.200 para caber en ~45 min). La estimación del archivo de tarea (2.000 ejemplos) no cabía.
- Se evitó `model.train()`: activaba kernels descargados del Hub (`kernels-community/fla`) que además fallaban sin `triton`. El modo entrenamiento se fija a mano en cada módulo (`set_train` en `src/finetune.py`).

## 3. Curva de pérdida
Pérdida de entrenamiento: media de los primeros 10 pasos 0.339 → últimos 10 pasos 0.037 (muy ruidosa por paso, lotes de 8). Validación en curso (100 ejemplos fijos de `val_eval`, 50/50):

| paso | ejemplos | val_loss | val_acc |
|---|---|---|---|
| 0 | 0 | 0.5315 | 0.68 |
| 50 | 400 | 0.6767 | 0.87 |
| 100 | 800 | 0.0425 | 0.98 |
| 150 | 1200 | 0.0010 | 1.00 |

Mejora clara (accuracy de validación 0,68 → 1,00). Con 100 ejemplos no se puede detectar sobreajuste con fiabilidad. En los 500 completos: val_eval acc 0.982 (no independiente: el checkpoint se eligió con 100 de esos) y test_eval acc 0.990 (independiente).

## 4. Tabla final (`test_eval`, T de fábrica, umbral 0,5; fuentes `results/ft/metricas_ft.csv` y `results/metricas.csv`)
| Condición | Accuracy [IC95] | Recall falsa | F1 [IC95] | ROC-AUC [IC95] | NLL | ECE |
|---|---|---|---|---|---|---|
| B0 | 0.738 [0.698-0.774] | 0.552 | 0.678 [0.625-0.724] | 0.879 [0.847-0.907] | 0.530 | 0.181 |
| P1 | 0.786 [0.752-0.820] | 0.644 | 0.751 [0.708-0.794] | 0.892 [0.861-0.918] | 0.501 | 0.152 |
| P2 | 0.668 [0.624-0.708] | 0.360 | 0.520 [0.455-0.580] | 0.908 [0.880-0.932] | 0.614 | 0.239 |
| P3 | 0.684 [0.644-0.726] | 0.392 | 0.554 [0.486-0.612] | 0.907 [0.878-0.930] | 0.616 | 0.238 |
| FT | 0.990 [0.980-0.998] | 0.988 | 0.990 [0.980-0.998] | 0.999 [0.997-1.000] | 0.047 | 0.010 |
| TF-IDF (ref.) | 0.912 | 0.924 | 0.913 | 0.977 | 0.252 | 0.091 |

Accuracy con las dos T y los dos umbrales (umbral y T elegidos solo con `val_eval`):

| Condición | T fábrica, umbral 0,5 | T fábrica, umbral F1-val | T óptima, umbral 0,5 | T óptima, umbral F1-val |
|---|---|---|---|---|
| B0 | 0.738 | 0.820 (u=0.28) | 0.738 (T=0.85) | 0.820 |
| P1 | 0.786 | 0.806 (u=0.33) | 0.786 (T=0.80) | 0.806 |
| P2 | 0.668 | 0.832 (u=0.12) | 0.668 (T=2.00) | 0.818 |
| P3 | 0.684 | 0.830 (u=0.12) | 0.684 (T=2.00) | 0.814 |
| FT | 0.990 | 0.990 (u=0.00) | 0.990 (T=1.75) | 0.990 |

Matriz de confusión FT (T fábrica, 0,5): TN 248, FP 2, FN 3, TP 247.

Comparación pareada (bootstrap, 1.000 remuestreos):
- FT vs B0: acc +0.252 [+0.216, +0.292], recall +0.436 [+0.378, +0.494], F1 +0.313 [+0.266, +0.365], AUC +0.120 [+0.092, +0.152] (todo significativo).
- FT vs P1: acc +0.204 [+0.168, +0.238], recall +0.344 [+0.288, +0.401], F1 +0.240 [+0.196, +0.283], AUC +0.107 [+0.081, +0.137] (todo significativo).

Predicción selectiva (test, accuracy conservando 100/80/60 %): FT 0.990/0.998/1.000; P1 0.786/0.797/0.857.

## 5. Chequeos de honestidad
1. **Fuga:** 0 ids de entrenamiento en `val_eval`/`test_eval` (aserción en `finetune.py` y `analyze_ft.py`). Casi-duplicados (TF-IDF, coseno ≥ 0,9) entre los 1.200 de entrenamiento y `test_eval`: **3** (similitud máx. 0.991). Accuracy FT en test con todos: 0.990; sin ellos (497 ejemplos): 0.990. P1 sin ellos: 0.789. La fuga no explica el resultado. (Solo se comparó la muestra de entrenamiento usada, no todo `train`.)
2. **TF-IDF:** 0.912 acc / 0.977 AUC (10.000 ejemplos). FT la supera con 1.200 ejemplos y 37 min. Que sea tan fácil de aprender sugiere señales de estilo/fuente en el dataset.
3. **¿Aprendió la tarea o el prompt?** Con el prompt B0: accuracy 0.990 [0.980-0.998], ROC-AUC 0.999, igual que con P1. No quedó atado a P1. Esto no demuestra generalización fuera de WELFake, solo independencia del texto del prompt.
4. **Errores** (listas completas en `results/ft/errores_ft.txt`, solo local: contiene texto del dataset y no se sube al repositorio; solo cuentan los de P<0,5 en falsas y P>0,5 en reales). FT falla 9 de 500 en val_eval. Falsas no detectadas: notas de tono periodístico normal o de sitios alternativos, sin lenguaje extremo. Falsos positivos: columnas de opinión o notas polémicas etiquetadas como reales, con P entre 0,89 y 0,999. Varios de estos casos también los fallaban B0/P2, lo que apunta a etiquetas ruidosas (la etiqueta depende de la fuente, no de la veracidad del hecho). No se agruparon más patrones a mano.
5. **Opcionales no realizados:** prueba fuera del dataset (`data/ood.csv` no existe) y casos de estrés (`data/stress_tests.csv`). **Sin ellos no hay evidencia de generalización.**

## 6. Supuestos, problemas y confirmaciones
- **Etiquetas:** `label_fake=(label==1)`. La documentación de Kaggle dice 0=falsa, pero el CSV está al revés (21.266 de 21.282 artículos "(Reuters)" tienen label 0; el CSV tiene 37.106 filas con label 1, igual que el número de falsas de la descripción). No se volvió a invertir nada. El equipo debe confirmarlo.
- La mejor pérdida de validación fue en el último paso, así que `best` = paso 150 = `last`; más pasos podrían mejorar, no se probó.
- `test_eval` no se usó para elegir checkpoint, T, umbral ni lr.
- `causal_conv1d` y `flash-linear-attention` caen a PyTorch (más lento, mismo resultado). `triton` no está instalado.
- Los adaptadores (`adapters/ft_p1/best`, `last`) no se subieron a ningún repositorio.

## 7. Reproducir
```
.venv\Scripts\python.exe src\finetune.py --smoke
.venv\Scripts\python.exe src\finetune.py --n 1200      # ~37 min
.venv\Scripts\python.exe src\eval_ft.py                # ~9 min
.venv\Scripts\python.exe src\analyze_ft.py
.venv\Scripts\python.exe src\make_reports_ft.py
```
(con PYTHONIOENCODING=utf8). Tiempos reales: entrenamiento 36.9 min; evaluación ~9 min; análisis ~3 min.
