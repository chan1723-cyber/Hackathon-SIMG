# REPORT: B0/P1/P2/P3 sobre SystemOne-2B (WELFake)

Versión visual y explicada: `informe_resultados.html`.

## 1. Resumen y recomendación
1. Con configuración de fábrica (T=1,07, umbral 0,5) el mejor es **P1** (test acc 0,786 vs 0,738 de B0; diferencia significativa).
2. Más detalle no ayudó: P2/P3 detectan pocas falsas (recall 0,36/0,39) pero **ordenan mejor** (ROC-AUC 0,908/0,907 vs 0,879 de B0). Su problema es el umbral.
3. Con umbral ajustado en val (F1), los 4 quedan en 0,81-0,83 de accuracy en test, con intervalos solapados: la diferencia entre prompts casi desaparece.
4. TF-IDF + regresión logística saca 0.912 acc y 0.977 AUC en test_eval: el dataset es fácil; los prompts quedan por debajo.
5. **Recomendación:** usar **P1** como referencia para el fine-tuning (mejor acc/F1/NLL con valores por defecto, corto), reportando también el umbral ajustado. Selección hecha solo con `val_eval` (P1 acc 0,756 y NLL 0,504 por defecto; P2 tiene el mayor AUC 0,894 pero 0,888 de P1 está dentro del ruido).

## 2. Verificación de etiquetas (3.3): la documentación está invertida
La documentación de Kaggle dice 0 = falsa, 1 = real; en el CSV ocurre lo contrario. Evidencia independiente:
- Conteos del CSV crudo: `label=1` → 37.106 filas, `label=0` → 35.028. La descripción dice 37.106 falsas y 35.028 reales.
- De 21.282 artículos con "(Reuters)" en el texto, 21.266 tienen `label=0`.
- Muestra de 8 ejemplos por clase: `label=0` = Reuters/prensa neutra; `label=1` = sensacionalista/hiperpartidista (ids 15603, 8645, 25402, 397...).
- Con la convención documentada, el ROC-AUC en val_eval fue 0,118/0,100/0,107/0,108 (B0/P1/P2/P3), es decir ≈0,90 invertido. Esa corrida se conserva en `results/_diagnostico_etiqueta_invertida/`.
- Primero se detuvo el trabajo y se pidió confirmación; el usuario citó la documentación (0 = falsa). Se decidió usar `label_fake = (label == 1)` por la evidencia anterior. **El equipo debe confirmarlo** (decisión basada en datos, no en la documentación).
- Con `label_fake=(label==1)`: ROC-AUC val 0,870/0,888/0,894/0,891, coherente con un modelo razonable.

## 3. Resultados (T de fábrica, umbral 0,5; intervalos bootstrap 95 % en test)
### test_eval
| Prompt | Acc | Recall falsa | Prec | F1 | ROC-AUC | NLL | ECE |
|---|---|---|---|---|---|---|---|
| B0 | 0.738 [0.70-0.77] | 0.552 [0.49-0.61] | 0.879 | 0.678 [0.63-0.72] | 0.879 [0.85-0.91] | 0.530 | 0.181 |
| P1 | 0.786 [0.75-0.82] | 0.644 [0.59-0.70] | 0.899 | 0.751 [0.71-0.79] | 0.892 [0.86-0.92] | 0.501 | 0.152 |
| P2 | 0.668 [0.62-0.71] | 0.360 [0.30-0.42] | 0.938 | 0.520 [0.45-0.58] | 0.908 [0.88-0.93] | 0.614 | 0.239 |
| P3 | 0.684 [0.64-0.73] | 0.392 [0.33-0.45] | 0.942 | 0.554 [0.49-0.61] | 0.907 [0.88-0.93] | 0.616 | 0.238 |

### val_eval
| Prompt | Acc | Recall falsa | Prec | F1 | ROC-AUC | NLL | ECE |
|---|---|---|---|---|---|---|---|
| B0 | 0.734 | 0.564 | 0.855 | 0.680 | 0.870 | 0.533 | 0.166 |
| P1 | 0.756 | 0.600 | 0.872 | 0.711 | 0.888 | 0.504 | 0.153 |
| P2 | 0.674 | 0.376 | 0.931 | 0.536 | 0.894 | 0.639 | 0.240 |
| P3 | 0.666 | 0.360 | 0.928 | 0.519 | 0.891 | 0.636 | 0.235 |

Comparación pareada vs B0 (test): P1 mejora acc (+0,048), recall (+0,092) y F1 (+0,073), todo significativo; P2/P3 empeoran acc (−0,070/−0,054) y recall, y mejoran AUC (+0,029/+0,028). Detalle en `results/comparacion_pareada_B0.csv`. Umbral óptimo de F1 (val) aplicado a test y T óptima: en `results/metricas.csv`.

## 4. Referencia TF-IDF y dificultad del dataset
10.000 ejemplos balanceados de train, `TfidfVectorizer(50000, (1,2))` + LR: test acc **0.912**, ROC-AUC **0.977**. **Advertencia:** el dataset es fácil o tiene atajos (estilo, fuente); un fine-tuning que "gane" dice poco si no supera claramente esta referencia ni se prueba fuera del dataset.

## 5. Análisis de errores (ver `results/errores.txt`, solo local: contiene texto del dataset)
- Falsas con P baja: política partidista/opinión en tono periodístico normal, sin sensacionalismo.
- Reales con P alta: columnas de opinión y titulares fuertes de NYT, Breitbart, entrevistas. El modelo confunde opinión/emoción con falsedad.
- Ruido de etiqueta por fuente (p. ej. un artículo en español de Sputnik etiquetado falso).
- P2/P3 desplazan casi todo hacia "real" (histograma): solo 7/250 falsos positivos pero ~160/250 falsas pasan.
- La calibración de P2/P3 está lejos de la diagonal (subconfianza en "falsa").

## 6. Supuestos, problemas y pendientes
- Etiqueta: ver sección 2 (confirmar).
- El CSV ya traía 72.134 filas (no 78.098); tras `title+text`≥80 caracteres quedan 71.663; 0 claves con etiquetas conflictivas; **63.280 tras quitar 8.383 duplicados exactos**.
- No se verificó solapamiento casi-duplicado entre splits (solo duplicados exactos antes de dividir).
- Los ejemplos de P3 no aparecen en el dataset (búsqueda de subcadenas, 0 resultados).
- No se hicieron las pruebas opcionales (7.3 fuera del dataset, 7.4 estrés).
- Una primera corrida falló por títulos vacíos leídos como NaN (corregido con `keep_default_na=False`).
- Descarga del modelo base lenta al inicio (~0,7 MB/s) y luego normal; no afecta resultados.
- Tokens del prompt (media/máx): B0 441/535, P1 493/587, P2 569/663, P3 675/769.
- Las advertencias de transformers indican que `causal_conv1d` y `flash-linear-attention` caen a implementación PyTorch (más lenta, mismo resultado).

## 7. Reproducir
```
python -m venv .venv  # CUDA 12.8: pip install torch --index-url https://download.pytorch.org/whl/cu128
python src/prep_data.py <ruta WELFake_Dataset.csv>
python src/eval_prompts.py [--smoke]
python src/analyze.py
python src/build_html.py
```
Tiempo de inferencia: 25.1 min (RTX 5050 8 GB, bf16). Revisión del adaptador: `results/run_info.json`.
