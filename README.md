# Detector de noticias falsas con SystemOne-2B (Jasbro)

BACKPROP Hackathon, 19 dic 2026. Equipo Jasbro: Jose Alvarez, Sebastian Bernal y Nicolas Rueda.

Clasifica noticias en inglés como **falsas** o **reales** con el modelo de decisión `simg-un/semillero-systemone-2b` (adaptador LoRA sobre `Qwen/Qwen3.5-2B`), usando el dataset WELFake.

## Cómo se entrenó
LoRA continuado desde el adaptador oficial, prompt P1, 1.200 ejemplos balanceados de `train`, 1 época, 150 pasos, batch efectivo 8, lr 1e-4, bf16 y gradient checkpointing. Ciclo de entrenamiento propio con PyTorch (backpropagation); solo se entrenan los pesos LoRA (~16,8 M parámetros). Duró ~37 min en una RTX 5050 de 8 GB.

## Resultados (500 noticias de prueba nunca vistas, 250 falsas y 250 reales)
| Condición | Accuracy |
|---|---|
| Sin ayuda (prompt mínimo B0) | 73,8 % |
| Mejores instrucciones (prompt P1) | 78,6 % |
| Entrenado por nosotros (FT) | 99,0 % |

Detalle, intervalos de confianza y chequeos en [REPORT_FT.md](REPORT_FT.md) y [resultados_para_presentacion.md](resultados_para_presentacion.md). La evaluación de los 4 prompts está en [REPORT.md](REPORT.md) e [informe_resultados.html](informe_resultados.html).

## Aviso honesto
Un modelo simple (TF-IDF + regresión logística) ya saca 91,2 % en el mismo conjunto de prueba, así que el dataset es fácil y tiene atajos de estilo y fuente. No se probó con noticias de otras fuentes, por lo que no afirmamos que el modelo detecte la falsedad en general. Además, en el CSV de Kaggle la etiqueta está al revés de la documentación (`label=1` = falsa); ver `REPORT_FT.md`.

## Estructura
- `src/`: código (`prep_data.py`, `prompts.py`, `common.py`, `metrics.py`, `eval_prompts.py`, `analyze.py`, `build_html.py`, `finetune.py`, `eval_ft.py`, `analyze_ft.py`, `make_reports_ft.py`).
- `data/`: solo archivos de ids (`eval_ids.json`, `train_ids_ft.json`).
- `results/` y `results/ft/`: métricas, predicciones, figuras y registros.

## Reproducir
Requiere GPU NVIDIA con PyTorch CUDA 12.8 y el CSV de WELFake (Kaggle `saurabhshahane/fake-news-classification`). Orden, copiado de `REPORT.md` y `REPORT_FT.md`:
```
python src/prep_data.py <ruta WELFake_Dataset.csv>
python src/eval_prompts.py
python src/analyze.py
python src/build_html.py
python src/finetune.py --smoke
python src/finetune.py --n 1200
python src/eval_ft.py
python src/analyze_ft.py
python src/make_reports_ft.py
```
(con `PYTHONIOENCODING=utf8`).

## Qué no está en el repositorio
Los adaptadores entrenados (peso) y los datos del dataset (`data/*.csv`, licencia y tamaño) no se incluyen; se regeneran con los scripts anteriores.
