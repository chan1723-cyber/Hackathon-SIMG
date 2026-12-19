import base64, json, pandas as pd, html
M = pd.read_csv("results/metricas.csv"); TF = pd.read_csv("results/referencia_tfidf.csv"); PA = pd.read_csv("results/comparacion_pareada_B0.csv")
info = json.load(open("results/run_info.json")); C = ["B0", "P1", "P2", "P3"]
COL = {"B0": "#6b7280", "P1": "#2563eb", "P2": "#d97706", "P3": "#9333ea"}
NAME = {"B0": "B0 · mínimo", "P1": "P1 · definición", "P2": "P2 · señales", "P3": "P3 · señales + ejemplos"}
def row(c, s, tc="T_fabrica", th="0.5"): return M[(M.cond == c) & (M.split == s) & (M.T_cfg == tc) & (M.thr_cfg == th)].iloc[0]
def img(p): return "data:image/png;base64," + base64.b64encode(open(p, "rb").read()).decode()
def bars(metric, split, tc="T_fabrica", th="0.5", fmt="{:.1%}", tf=None, lo=None):
    out = ""
    items = [(c, row(c, split, tc, th)[metric]) for c in C]
    if tf is not None: items.append(("TF-IDF", tf))
    for c, v in items:
        out += f'<div class="bar"><span class="lab">{NAME.get(c, "TF-IDF (referencia)")}</span><div class="track"><div class="fill" style="width:{v*100:.1f}%;background:{COL.get(c, "#16a34a")}"></div></div><b>{fmt.format(v)}</b></div>'
    return out
def tbl(split, tc="T_fabrica", th="0.5"):
    h = "<table><tr><th>Prompt</th><th>Accuracy</th><th>Recall (falsas halladas)</th><th>Precisión</th><th>F1</th><th>ROC-AUC</th><th>NLL</th><th>ECE</th></tr>"
    for c in C:
        r = row(c, split, tc, th); ci = lambda k: f' <small>[{r[k+"_lo"]:.2f}–{r[k+"_hi"]:.2f}]</small>' if split == "test_eval" and k + "_lo" in r else ""
        h += f"<tr><td><b style='color:{COL[c]}'>{c}</b></td><td>{r.acc:.3f}{ci('acc')}</td><td>{r.recall:.3f}{ci('recall')}</td><td>{r.precision:.3f}</td><td>{r.f1:.3f}{ci('f1')}</td><td>{r.roc_auc:.3f}{ci('roc_auc')}</td><td>{r.nll:.3f}</td><td>{r.ece:.3f}</td></tr>"
    return h + "</table>"
def conf(c):
    r = row(c, "test_eval"); return f"<table class='cm'><tr><th></th><th>Dijo real</th><th>Dijo falsa</th></tr><tr><th>Era real</th><td class='ok'>{int(r.tn)}</td><td class='bad'>{int(r.fp)}</td></tr><tr><th>Era falsa</th><td class='bad'>{int(r.fn)}</td><td class='ok'>{int(r.tp)}</td></tr></table>"
tf_t = TF[TF.split == "test_eval"].iloc[0]
pair = "<table><tr><th>Prompt vs B0</th><th>Δ accuracy</th><th>Δ recall</th><th>Δ F1</th><th>Δ ROC-AUC</th></tr>"
for c in C[1:]:
    d = PA[PA.cond == c].set_index("metric")
    f = lambda k: f"{d.loc[k,'diff_vs_B0']:+.3f} <small>[{d.loc[k,'lo']:+.3f}, {d.loc[k,'hi']:+.3f}]</small>" + (" ✔" if d.loc[k, "signif"] else " (no sig.)")
    pair += f"<tr><td><b style='color:{COL[c]}'>{c}</b></td><td>{f('acc')}</td><td>{f('recall')}</td><td>{f('f1')}</td><td>{f('roc_auc')}</td></tr>"
pair += "</table>"
th_tbl = "<table><tr><th>Prompt</th><th>Umbral 0,5: accuracy</th><th>Umbral 0,5: F1</th><th>Umbral óptimo (val)</th><th>Accuracy</th><th>F1</th></tr>"
for c in C:
    a, b = row(c, "test_eval"), row(c, "test_eval", th="F1val")
    th_tbl += f"<tr><td><b style='color:{COL[c]}'>{c}</b></td><td>{a.acc:.3f}</td><td>{a.f1:.3f}</td><td>{b.thr:.2f}</td><td>{b.acc:.3f}</td><td>{b.f1:.3f}</td></tr>"
th_tbl += "</table>"
sel = "<table><tr><th>Prompt</th><th>Conservando 100 %</th><th>80 % más seguros</th><th>60 % más seguros</th></tr>" + "".join(
    f"<tr><td><b style='color:{COL[c]}'>{c}</b></td><td>{row(c,'test_eval').sel100:.3f}</td><td>{row(c,'test_eval').sel80:.3f}</td><td>{row(c,'test_eval').sel60:.3f}</td></tr>" for c in C) + "</table>"
tok = "".join(f"<tr><td><b style='color:{COL[c]}'>{c}</b></td><td>{info['prompt_tokens'][c]['mean']:.0f}</td><td>{info['prompt_tokens'][c]['max']}</td></tr>" for c in C)
H = f"""<!doctype html><html lang="es"><meta charset="utf-8"><title>Detección de fake news con SystemOne-2B · resultados</title>
<style>
body{{font:16px/1.55 system-ui,Segoe UI,sans-serif;max-width:980px;margin:auto;padding:24px;color:#1f2937;background:#fafafa}}
h1{{font-size:28px}}h2{{margin-top:44px;border-bottom:2px solid #e5e7eb;padding-bottom:6px}}h3{{margin-top:26px}}
.card{{background:#fff;border:1px solid #e5e7eb;border-radius:10px;padding:16px 20px;margin:14px 0}}
.key{{background:#eff6ff;border-color:#bfdbfe}}.warn{{background:#fff7ed;border-color:#fed7aa}}.ok2{{background:#f0fdf4;border-color:#bbf7d0}}
table{{border-collapse:collapse;width:100%;margin:10px 0;font-size:14px}}th,td{{border:1px solid #e5e7eb;padding:6px 9px;text-align:center}}th{{background:#f3f4f6}}
small{{color:#6b7280}}.bar{{display:flex;align-items:center;gap:10px;margin:6px 0}}.lab{{width:210px;font-size:14px}}
.track{{flex:1;background:#e5e7eb;border-radius:6px;height:20px}}.fill{{height:20px;border-radius:6px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:12px}}
.cm td.ok{{background:#dcfce7}}.cm td.bad{{background:#fee2e2}}img{{max-width:100%;border:1px solid #e5e7eb;border-radius:8px;background:#fff}}
dt{{font-weight:600;margin-top:10px}}dd{{margin:2px 0 0 0}}code{{background:#f3f4f6;padding:1px 5px;border-radius:4px}}
</style><body>
<h1>¿Puede SystemOne-2B detectar noticias falsas solo con un buen prompt?</h1>
<p>Evaluación del modelo <b>sin entrenarlo</b> (solo cambiando el texto de la pregunta) sobre WELFake: 4 prompts, 500 artículos de validación y 500 de prueba. Hackathon BACKPROP · 19 dic 2026.</p>

<div class="card key"><h3 style="margin-top:0">Resumen en 5 líneas</h3><ol>
<li>Con la configuración de fábrica, el mejor prompt es <b>P1</b> (una definición clara de «noticia falsa»): acierta <b>{row('P1','test_eval').acc:.1%}</b> en prueba, frente a <b>{row('B0','test_eval').acc:.1%}</b> del prompt mínimo B0. La mejora es estadísticamente significativa.</li>
<li>Poner más detalle <b>no ayudó</b>: P2 y P3 (con señales y ejemplos) detectan menos falsas (solo {row('P2','test_eval').recall:.0%} y {row('P3','test_eval').recall:.0%}) porque se vuelven muy cautelosos y dicen «real» casi siempre.</li>
<li>Pero P2 y P3 <b>ordenan mejor</b> (ROC-AUC {row('P2','test_eval').roc_auc:.2f} vs {row('B0','test_eval').roc_auc:.2f}): su problema es el umbral de decisión. Si se ajusta el umbral con validación, los cuatro prompts quedan en ~{row('B0','test_eval',th='F1val').acc:.0%}–{row('P2','test_eval',th='F1val').acc:.0%} y la diferencia entre ellos desaparece.</li>
<li>Un modelo clásico trivial (TF-IDF + regresión logística) saca <b>{tf_t.acc:.1%}</b>: el dataset es fácil y tiene atajos de estilo. Los prompts quedan <b>por debajo</b> de esa referencia.</li>
<li><b>Recomendación:</b> usar <b>P1</b> como referencia para comparar con el fine-tuning (mejor resultado con configuración por defecto y mejor calibrado), y reportar también el umbral ajustado.</li></ol></div>

<h2>1 · Qué se hizo, en palabras simples</h2>
<div class="card"><p>SystemOne-2B es un modelo que no escribe texto: lee una noticia y una pregunta («¿es falsa?»), y devuelve <b>una probabilidad</b> de que la respuesta sea «sí». Aquí «sí» = <b>noticia falsa</b>.</p>
<p>Probamos 4 formas de escribir esa pregunta (los <i>prompts</i>), de menos a más detalle:</p>
<ul><li><b style="color:{COL['B0']}">B0</b> · «¿Es falsa esta noticia?». El mínimo, sirve de punto de partida.</li>
<li><b style="color:{COL['P1']}">P1</b> · define qué es noticia falsa (inventada o engañosa presentada como real).</li>
<li><b style="color:{COL['P2']}">P2</b> · P1 + lista de señales (lenguaje sensacionalista, sin fuentes, conspiración, sátira…).</li>
<li><b style="color:{COL['P3']}">P3</b> · P2 + 4 ejemplos escritos dentro del prompt.</li></ul>
<p>Datos: <b>WELFake</b> (artículos en inglés, 63.280 tras limpiar duplicados). Se separó validación (para elegir) y prueba (solo para informar); cada una con 250 falsas y 250 reales, así que <b>acertar al azar daría 50 %</b>. Nada se entrenó.</p></div>

<div class="card warn"><b>Corrección importante de las etiquetas.</b> La documentación de Kaggle dice «0 = falsa, 1 = real», pero en el archivo ocurre lo contrario. Tres pruebas independientes lo confirman: (1) el CSV trae 37.106 filas con <code>label=1</code> y 35.028 con <code>label=0</code>, y la propia descripción dice 37.106 falsas y 35.028 reales; (2) de 21.282 artículos con «(Reuters)» en el texto, 21.266 tienen <code>label=0</code>; (3) con la etiqueta «oficial» el ROC-AUC del modelo salió ≈ 0,10 en los 4 prompts (ordenaba justo al revés). Todos los resultados de abajo usan <b>label=1 = falsa</b>.</div>

<h2>2 · Cómo leer las métricas</h2>
<div class="card"><dl>
<dt>Accuracy (acierto)</dt><dd>De cada 100 noticias, cuántas clasifica bien. Con 50 % de cada clase, azar = 50 %.</dd>
<dt>Recall de «falsa»</dt><dd>De las noticias falsas que hay, qué porcentaje detecta. Bajo = se le escapan muchas.</dd>
<dt>Precisión de «falsa»</dt><dd>Cuando dice «falsa», qué porcentaje de veces tiene razón. Bajo = acusa de falsas noticias reales.</dd>
<dt>F1</dt><dd>Un solo número que equilibra recall y precisión.</dd>
<dt>ROC-AUC</dt><dd>Qué tan bien <i>ordena</i> las noticias de más a menos sospechosa, sin importar dónde se ponga el corte. 0,5 = azar, 1 = perfecto.</dd>
<dt>NLL, Brier, ECE (calibración)</dt><dd>Qué tan honestas son las probabilidades: si dice «80 % falsa», ¿de verdad lo es el 80 %? Menos es mejor.</dd>
<dt>Intervalo [a–b]</dt><dd>Con solo 500 ejemplos hay incertidumbre; el intervalo al 95 % muestra el rango plausible. Si dos intervalos se solapan mucho, la diferencia puede ser ruido.</dd></dl></div>

<h2>3 · Resultados principales (configuración de fábrica, umbral 0,5)</h2>
<h3>Accuracy en el conjunto de prueba</h3><div class="card">{bars('acc','test_eval',tf=tf_t.acc)}<small>La referencia TF-IDF es un modelo clásico entrenado con 10.000 ejemplos, solo para medir lo fácil que es el dataset.</small></div>
<h3>Recall de «falsa» (prueba): ¿cuántas falsas encuentra?</h3><div class="card">{bars('recall','test_eval')}</div>
<h3>ROC-AUC (prueba): ¿qué tan bien ordena?</h3><div class="card">{bars('roc_auc','test_eval')}</div>
<h3>Tabla completa · prueba (con intervalos 95 %)</h3>{tbl('test_eval')}
<h3>Tabla completa · validación (aquí se elige)</h3>{tbl('val_eval')}
<h3>¿Las diferencias contra B0 son reales? (bootstrap pareado, prueba)</h3>{pair}
<p>✔ = el intervalo no incluye 0. P1 mejora a B0 en accuracy y recall. P2/P3 empeoran accuracy y recall pero mejoran ROC-AUC.</p>

<h2>4 · Dónde se equivoca cada prompt</h2>
<div class="grid">{''.join(f"<div class='card'><b style='color:{COL[c]}'>{c}</b>{conf(c)}</div>" for c in C)}</div>
<p>P2 y P3 casi nunca acusan por error a una noticia real (solo 7 de 250), pero dejan pasar ~160 de 250 falsas. B0 y P1 son más equilibrados.</p>
<img src="{img('results/fig_confusion.png')}" alt="matrices de confusión">

<h2>5 · El umbral cambia la historia</h2>
<p>Hasta ahora «falsa» significaba probabilidad ≥ 0,5. P2 y P3 son tan conservadores que casi nada llega a 0,5. Si el corte se elige con la <b>validación</b> (el que maximiza F1) y se aplica a la prueba:</p>
{th_tbl}
<div class="card ok2">Con el umbral ajustado los 4 prompts quedan en ~80–83 % y sus intervalos se solapan casi por completo: <b>el prompt importa menos que la calibración del corte.</b> Para fine-tuning, esto sugiere que parte de la mejora «aparente» puede venir solo de calibrar.</div>
<h3>Distribución de las probabilidades (validación)</h3><img src="{img('results/fig_hist_P.png')}" alt="histogramas">
<p>Si las barras azules (falsas) y naranjas (reales) están bien separadas, el modelo distingue bien. En P2/P3 todo se desplaza hacia la izquierda («real»).</p>
<h3>Calibración (prueba)</h3><img src="{img('results/fig_calibracion.png')}" alt="calibración">
<p>Si la curva está sobre la diagonal, las probabilidades son honestas. Las curvas por encima de la diagonal indican que el modelo es <b>subconfiado</b> en «falsa». Temperatura óptima: B0 {row('B0','val_eval','T_opt')['T']:.2f}, P1 {row('P1','val_eval','T_opt')['T']:.2f}, P2 {row('P2','val_eval','T_opt')['T']:.2f}, P3 {row('P3','val_eval','T_opt')['T']:.2f} (fábrica 1,07); la ganancia es pequeña.</p>

<h2>6 · «Si duda, que lo revise un humano»</h2>
<p>Ordenando por confianza y quedándonos solo con los casos más seguros, el acierto sube un poco:</p>{sel}
<img src="{img('results/fig_selectiva.png')}" style="max-width:480px" alt="selectiva">

<h2>7 · Cuidado: ¿es fácil este dataset?</h2>
<div class="card warn"><b>Sí.</b> TF-IDF + regresión logística (un modelo de hace décadas, 1 minuto de CPU) saca <b>{tf_t.acc:.1%}</b> de accuracy y ROC-AUC <b>{tf_t.roc_auc:.3f}</b> en la misma prueba. Es decir, hay atajos de estilo/fuente (mayúsculas, «- Breitbart», «(Reuters)», «[VIDEO]»…). Un fine-tuning que llegue a 95 % no demuestra que entienda la falsedad. Además WELFake es casi todo política de EE. UU. 2016–2017, y las etiquetas parecen depender de la <i>fuente</i>, no de si el hecho es cierto.</div>

<h2>8 · Análisis de errores</h2>
<div class="card"><ul>
<li><b>Falsas que no detecta</b> (P baja): textos partidistas o de opinión pero con tono «de periodista», sin lenguaje extremo: notas políticas escritas en tono normal. El modelo busca sensacionalismo y no lo ve.</li>
<li><b>Reales que acusa de falsas</b> (P alta): artículos de opinión con carga emocional o titulares fuertes de fuentes «reales» (New York Times, Breitbart, entrevistas, columnas). El modelo confunde <i>opinión</i> con <i>falsedad</i>.</li>
<li><b>Etiquetas por fuente:</b> un artículo en español de Sputnik aparece como «falso»; el modelo no puede saberlo solo por el texto. Esto indica ruido de etiqueta que ningún prompt corrige.</li>
<li><b>Límite de fondo:</b> el modelo no tiene internet; juzga solo el estilo. Eso rinde en WELFake y fallaría con falsedades escritas con tono neutro.</li></ul>
Las listas de los 10 peores casos por tipo (B0 y P2) están en <code>results/errores.txt</code> (solo local: contiene texto del dataset).</div>

<h2>9 · Longitud de los prompts</h2>
<table><tr><th>Prompt</th><th>Tokens (media)</th><th>Tokens (máx.)</th></tr>{tok}</table>
<p>P3 es el más largo (~680 tokens), y también el que no aportó mejora respecto a P2: coincide con la idea de que el prompt más detallado no siempre gana.</p>

<h2>10 · Conclusión y recomendación</h2>
<div class="card key"><ul>
<li><b>Prompt de referencia: P1.</b> Mejor accuracy/F1/calibración con la configuración de fábrica (~{row('P1','test_eval').acc:.0%}) y significativamente mejor que B0. Es corto y simple.</li>
<li>Para comparar con el fine-tuning, reportar P1 con umbral 0,5 <b>y</b> con umbral ajustado en validación (~{row('P1','test_eval',th='F1val').acc:.0%}); ahí P1, P2 y P3 son equivalentes.</li>
<li>La referencia TF-IDF ({tf_t.acc:.0%}) es el listón realista: un fine-tuning debería superarla claramente para ser interesante.</li>
<li>Pendiente opcional: probar fuera del dataset (<code>data/ood.csv</code>) y pruebas de estrés; no se hicieron.</li></ul></div>

<h2>11 · Reproducir</h2>
<div class="card"><code>python src/prep_data.py &lt;ruta WELFake_Dataset.csv&gt;</code> → <code>python src/eval_prompts.py</code> → <code>python src/analyze.py</code> → <code>python src/build_html.py</code><br>
GPU: {info['gpu']} · torch {info['torch']} · transformers {info['transformers']} · peft {info['peft']} · tiempo de inferencia: {info['total_seconds']/60:.1f} min · revisión del modelo adaptador/base en <code>results/run_info.json</code> · T de fábrica = {info['T']}.</div>
</body></html>"""
open("informe_resultados.html", "w", encoding="utf-8").write(H); print("ok", len(H))
