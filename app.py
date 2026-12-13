"""MyoLens viewer (Gradio). Run:  .venv\\Scripts\\python app.py  -> http://127.0.0.1:7860

Data handling: DICOM is read read-only into memory; results live in the browser session
state; images are sent as in-memory base64 PNG (no Gradio file cache). Nothing is saved.
"""
import atexit
from html import escape
from pathlib import Path
import os
import shutil
import sys
import tempfile

# Gradio may still create a temp dir; keep it private and delete it on exit. Only the main
# process does this: on Windows, worker processes (TotalSegmentator/nnU-Net) re-import this
# module as "__mp_main__" and must not create (and leak) their own directories.
os.environ["GRADIO_ANALYTICS_ENABLED"] = "False"
if __name__ == "__main__":
    _GTMP = tempfile.mkdtemp(prefix="md_gradio_")
    os.environ["GRADIO_TEMP_DIR"] = _GTMP
    atexit.register(shutil.rmtree, _GTMP, True)

import gradio as gr  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from myolens import analysis, grading, explainability  # noqa: E402
from myolens.io_dicom import find_series, read_series  # noqa: E402
from myolens.labels import REGION_ES  # noqa: E402
from myolens.example import example  # noqa: E402
from myolens.phantom import REFERENCE as PHANTOM_REF, make_phantom  # noqa: E402
from myolens.pipeline import analyse_volume  # noqa: E402
from myolens.render import PALETTES, label_color, render_slice  # noqa: E402
from myolens.segment import MuscleMapSegmenter  # noqa: E402

DEFAULT_ROOT = os.environ.get("MD_CASES", os.path.join("Muscle Decode", "casos"))
if "MD_CASES" not in os.environ and not os.path.isdir(DEFAULT_ROOT):
    nested_cases = Path("Muscle Decode") / "Muscle Decode" / "casos"
    if nested_cases.is_dir():
        DEFAULT_ROOT = str(nested_cases)
MODEL = None


def model():
    global MODEL
    if MODEL is None:
        from myolens.segment import MuscleMapSegmenter
        MODEL = MuscleMapSegmenter()
    return MODEL


SYNTH = "Fantoma sintético"
OVERVIEW = ("Vista general", -1)
PREVIEW, REFERENCE = make_phantom()
NAMES = ["Recto femoral", "Vasto lateral", "Sartorio"]
REFERENCE_NAMES = {i: NAMES[(i - 1) % 3] + (" derecho" if i <= 3 else " izquierdo")
                   for i in PHANTOM_REF}


def list_series(root):
    try:
        s = find_series(root)
    except Exception:
        s = []
    rel = [SYNTH] + [os.path.relpath(x, root) for x in s]
    return gr.update(choices=rel, value=SYNTH)


def findings_df(res):
    rows = []
    for i, f in enumerate([f for f in res["findings"] if not f["is_bone"]], start=1):
        fat = f.get("fat") or {}
        if fat.get("grade") is not None:
            lo, hi = fat["pct_range"]
            g_lo, g_hi = fat["grade_range"]
            fat_txt = f"{fat['pct']:.1f} %"
            if lo != hi:
                fat_txt += f" ({min(lo, hi):.1f}–{max(lo, hi):.1f})"
            grade_txt = fat["grade_name"] + (f" (rango {min(g_lo, g_hi)}–{max(g_lo, g_hi)})" if g_lo != g_hi else "")
            fat_why = "; ".join(fat["flags"]) or f"{fat['n_slices']} cortes medidos"
        else:
            fat_txt, grade_txt, fat_why = "", "no evaluable", fat.get("reason") or ""
        rows.append({"#": i, "estado": f["status"].capitalize(),
                     "músculo": f["name_es"], "infiltración grasa (Mercuri est.)": grade_txt,
                     "Señal T1 alta": fat_txt, "gradación: detalle": fat_why,
                     "región": REGION_ES.get(f["model_region"], f["model_region"]),
                     "cortes": f"{f['slices'][0]}–{f['slices'][-1]} ({f['n_slices']})",
                     "mejor corte": f["best_slice"], "área máx cm²": f["max_area_cm2"],
                     "vol. cm³": f["volume_cm3"], "confianza": f["mean_confidence"],
                     "acuerdo": f["tta_agreement"], "Dice TotalSeg": f["totalseg_dice"],
                     "simetría I/D": f["contralateral_volume_ratio"], "motivo": "; ".join(f["reasons"]),
                     "_label": f["label"]})
    for m in res["missing"]:
        rows.append({"#": "", "estado": "no detectado", "músculo": m["name_es"],
                     "infiltración grasa (Mercuri est.)": "no evaluable",
                     "gradación: detalle": (m.get("fat") or {}).get("reason", "músculo no detectado"),
                     "región": REGION_ES.get(m["region"], m["region"]), "motivo": "; ".join(m["reasons"])})
    return pd.DataFrame(rows)


def run(root, series, use_ts, use_clean=True, palette="Estándar", progress=gr.Progress()):
    if not series:
        return reset_view(series, palette, "Elige una serie")
    ref = None
    if series == SYNTH:
        vol, ref = make_phantom(model().table)
    else:
        try:
            vol = read_series(os.path.join(root, series))
        except Exception as e:  # SeriesError or unreadable folder: explain it and clear old results
            msg = f"Serie no válida: {e}" if isinstance(e, ValueError) else f"No se pudo leer la serie: {e}"
            gr.Warning(msg)
            return reset_view(series, palette, msg)
    def report_progress(fraction):
        stage = "Buscando la escala adecuada…" if fraction < 0.4 else "Segmentando músculos…"
        if fraction >= 1:
            stage = "Verificando con TotalSegmentator…" if use_ts else "Calculando los hallazgos…"
        progress(0.05 + (0.65 if use_ts else 0.85) * fraction, desc=stage)

    report_progress(0)
    res = analyse_volume(vol, model(), use_totalseg=use_ts, clean=use_clean, progress=report_progress)
    if use_ts and res["totalseg"] is None:
        res["crosscheck_warning"] = "La verificación con TotalSegmentator no se completó. Se muestran los resultados de MuscleMap."
        gr.Warning(res["crosscheck_warning"])
    res["table"] = model().table
    st = res["seg"].get("scale_table") or []
    scales_md = "\n".join(
        f"| {'**' + str(r['scale']) + ' ◀**' if r.get('chosen') else r['scale']} | {r['coverage']} | {r['confidence']} | "
        f"{r['n_labels']} | {r['score']} | {'sí' if r.get('within_plateau') else ''} |" for r in st)
    s = res["summary"]
    prov = res["provenance"]
    md = (f"### Resumen — {series}\n"
          f"- Cortes: **{vol.n_slices}** · espaciado {vol.spacing[0]:.2f}×{vol.spacing[1]:.2f}×{vol.spacing[2]:.1f} mm · edad {vol.meta.get('age', '?')}\n"
          f"- Músculos encontrados **{s['muscles_found']}** → {s['identified']} identificados · {s['doubtful']} dudosos · {s['unassessable']} no evaluables · {s['expected_not_found']} esperados no detectados\n"
          f"- Cortes por región: {', '.join(f'{REGION_ES.get(k, k)} {v}' for k, v in s['slices_per_region'].items())}\n"
          f"- Lateralidad coherente: {s['side_check_pass_rate']} · acuerdo ensemble medio: {s['mean_tta_agreement']} · confianza media: {s['mean_confidence']} · Dice medio vs TotalSegmentator: {s['totalseg_mean_dice']}\n\n"
          f"**Trazabilidad** — modelo: {prov['segmentation_model']}; verificación cruzada: {prov['cross_check']}; ensemble: {prov['tta']}; "
          f"dispositivo {prov['device']}; tiempos {prov['seconds']}; umbrales {prov['thresholds']}\n\n"
          + (f"**Limpieza anatómica** — {prov['cleanup']['stray_pieces_reassigned']} trozos sueltos reasignados al músculo que los rodea "
             f"o eliminados ({prov['cleanup']['voxel_fraction'] * 100:.2f} % de los vóxeles etiquetados)\n\n"
             if isinstance(prov.get("cleanup"), dict) else "**Limpieza anatómica** — desactivada\n\n")
          + f""
          f"**Elección de escala (adaptación al tamaño del niño)** — "
          + ("se elige la ampliación con mayor puntuación (cobertura × confianza)"
             if model().SCALE_RULE == "argmax" else
             f"se elige la MAYOR ampliación cuya puntuación (cobertura × confianza) es ≥ {int(model().PLATEAU_P * 100)} % de la mejor")
          + "; en meseta = escalas con ≥ " + f"{int(model().PLATEAU_P * 100)} % de la mejor puntuación\n\n"
          f"| escala | cobertura | confianza | nº etiquetas | puntuación | en meseta |\n|---|---|---|---|---|---|\n{scales_md}\n")
    warns = vol.meta.get("warnings", [])
    if warns:
        md += "\n**Avisos de la serie**\n" + "\n".join(f"- {w}" for w in warns) + "\n"
    fs = res.get("fat_summary")
    if fs:
        if not fs["series_gradable"]:
            md += f"\n**Infiltración grasa** — serie no evaluable: {fs['reason']}\n"
        else:
            grades = [f["fat"]["grade"] for f in res["findings"] if not f["is_bone"]]
            counts = {g: grades.count(g) for g in range(5)}
            md += (f"\n**Infiltración grasa ({fs['scale']})** — "
                   + " · ".join(f"grado {g}: {n}" for g, n in counts.items() if n)
                   + f" · no evaluables: {grades.count(None) + len(res['missing'])}\n\n"
                   f"Método: {fs['method']}. Cociente grasa/músculo de la serie: {fs['fat_muscle_ratio']}. "
                   "Comparado con PDFF Dixon en datos públicos (tools/grading_bench.py). En T1 los grados 0 y 1 "
                   "se distinguen con menos seguridad; por eso se muestra el rango.\n")
            if fs.get("warning"):
                md += f"\n{fs['warning']}\n"
    if ref is not None:  # synthetic phantom: compare with its invented reference
        lab = res["seg"]["labels"]
        rows = []
        for anat, side in PHANTOM_REF.values():
            v = model().table.values_for(anat, side)[0]
            a, b = lab == v, ref == v
            rows.append(f"| {model().table.name_es(v)} | {2 * (a & b).sum() / max(1, a.sum() + b.sum()):.2f} |")
        md += ("\n**Fantoma sintético (adaptado del prototipo de Marc)** — anatomía inventada y simplificada; "
               "sirve para enseñar el flujo sin datos de pacientes, no como medida de precisión.\n\n"
               "| músculo de referencia | Dice |\n|---|---|\n" + "\n".join(rows) + "\n")
    progress(0.98, desc="Preparando la imagen y los hallazgos…")
    return present(res, md, palette, series)


def run_example(palette="Estándar"):
    return present(dict(example(graded=True), demo=True), "### Ejemplo sintético · máscaras y mediciones simuladas",
                   palette, "Ejemplo sintético")


def present(res, md, palette, series):
    vol = res["volume"]
    if "summary" not in res:  # synthetic example ships without the series summary
        res["summary"] = analysis.summarize(res["findings"], res["missing"], res["regions"], [])
    res["profiles"] = explainability.build_profiles(res)
    res["numbers"] = {f["label"]: i for i, f in enumerate([f for f in res["findings"] if not f["is_bone"]], start=1)}
    df = findings_df(res)
    choices = [OVERVIEW] + [(f"{res['numbers'][f['label']]}. {f['name_es']}", f["label"])
                                     for f in res["findings"] if not f["is_bone"]]
    k = vol.n_slices // 2
    columns = {"músculo": "Músculo y lado", "estado": "Contorno",
               "infiltración grasa (Mercuri est.)": "Mercuri estimado",
               "Señal T1 alta": "Señal T1 alta", "gradación: detalle": "Revisión"}
    compact = df.reindex(columns=list(columns)).rename(columns=columns).fillna("—")
    if len(df):
        md += "\n\n### Medidas por músculo\n\n" + df.drop(columns=["_label"], errors="ignore").fillna("—").to_html(index=False)
    return (res, md, gr.update(value=compact, visible=True),
            gr.update(maximum=max(1, vol.n_slices - 1), value=k, interactive=vol.n_slices > 1),
            gr.update(choices=choices, value=-1, interactive=True, visible=True),
            *draw(res, k, False, 8, -1, False, True, palette, False, series),
            False, 8, False, True, False, explainability.report(res))


def frame(uri, k, vol, region, note=""):
    gaps = vol.meta.get("gap_after", [])
    for i in (k - 1, k):
        if 0 <= i < len(gaps) and gaps[i]:
            distance = vol.meta["spacing_to_next_mm"][i]
            note += f"<p>Salto de {distance:g} mm entre cortes {i} y {i + 1}.</p>"
    return f"""<div class="scan">
      <div><strong>{escape(region)}</strong><span>Corte {k} / {vol.n_slices - 1} · z {vol.slice_z_mm(k):g} mm</span></div>
      <img alt="Corte axial {k}, {escape(region)}. Derecha del paciente a la izquierda." src="{uri}">
      </div>{note}"""


def legend(names, palette):
    entries = []
    for number, name in names.items():
        color = label_color(number, palette)
        entries.append(f'<li><b style="background:rgb{color}">{number}</b>{escape(name)}</li>')
    return '<ul class="key">' + "".join(entries) + '</ul>'


def preview(k, palette, original, contours=True):
    labels = REFERENCE[k]
    uri = render_slice(PREVIEW.data[k], np.zeros_like(labels) if original else labels, None,
                       numbers={i: i for i in REFERENCE_NAMES}, palette=palette, contours=contours)
    panel = ('<h2>Referencia sintética</h2><p>Contornos de ejemplo del muslo.</p>'
             + legend(REFERENCE_NAMES, palette)
             + '<p class="hint">Pulsa Analizar para comparar la predicción con esta referencia.</p>')
    return frame(uri, k, PREVIEW, "Muslo · Vista previa"), panel, ""


def reset_view(series, palette, error=""):
    synthetic = series == SYNTH and not error
    k = PREVIEW.n_slices // 2 if synthetic else 0
    message = escape(error or "Pulsa Analizar para visualizar la serie.")
    display = preview(k, palette, False) if synthetic else (
        f'<div role="status" class="empty">{message}</div>', "<h2>Hallazgos</h2>", "")
    return (None, "", gr.update(value=pd.DataFrame(), visible=False),
            gr.update(maximum=PREVIEW.n_slices - 1 if synthetic else 1, value=k, interactive=synthetic),
            gr.update(choices=[OVERVIEW], value=-1, interactive=False, visible=False), *display,
            False, 8, False, True, False, "")


def draw(res, k, show_grid, grid_n, highlight, show_unc, contours, palette, original, series):
    if not res:
        if series == SYNTH:
            return preview(int(k), palette, original, contours)
        return gr.skip(), gr.skip(), ""
    vol, seg = res["volume"], res["seg"]
    table = res.get("table") or model().table
    k = max(0, min(int(k), vol.n_slices - 1))
    lab, conf, agr = seg["labels"][k], seg["confidence"][k], seg["tta_agree"][k]
    if original:
        show_grid = False
    cells = analysis.grid_cells(lab, conf, agr, int(grid_n), table) if show_grid else []
    hl = None if highlight in (None, -1) else int(highlight)
    fat2d, fat_note = None, ""
    sel = next((f for f in res["findings"] if f["label"] == hl and not f["is_bone"]), None) if hl else None
    if sel is not None and sel.get("fat"):
        fat = sel["fat"]
        row = next((e for e in fat["evidence"] if e["slice"] == k), None)
        if row is not None:  # show exactly the voxels counted as fatty in this slice
            fat2d = grading.interior(seg["labels"][k] == hl) & (vol.data[k] >= row["threshold"])
            marker = "rosa" if palette == "Tritanopia" else "ámbar"
            fat_note = f"Señal T1 alta en este corte · {row['pct']:.1f} %"
            if not original:
                fat_note += f" · resaltada en {marker}"
        elif fat["grade"] is not None:
            fat_note = "Este corte no contribuyó al grado."
    uri = render_slice(vol.data[k], np.zeros_like(lab) if original else lab, table,
                       numbers=res["numbers"], highlight=hl, palette=palette,
                       grid_n=int(grid_n) if show_grid and not original else 0,
                       grid_cells=cells, contours=contours,
                       uncertain2d=(agr.astype(np.float32) < analysis.TTA_OK) if show_unc and not original else None,
                       fat2d=None if original else fat2d)
    note = "<p>Rayado blanco · baja concordancia</p>" if show_unc and not original else ""
    html = frame(uri, k, vol, res["regions"][k]["region_es"], note)
    panel = "<h2>Hallazgos</h2>"
    fs = res.get("fat_summary") or {}
    warning = fs.get("warning") or fs.get("reason")
    if res.get("crosscheck_warning"):
        panel += f'<p class="hint">{res["crosscheck_warning"]}</p>'
    if warning:
        panel += f'<p class="hint">{escape(warning)}</p>'
    if sel:
        fat = sel.get("fat") or {}
        panel += f'<h3>{escape(sel["name_es"])}</h3><p>Contorno · {sel["status"]}</p>'
        if fat.get("grade") is not None:
            panel += (f'<strong>Mercuri estimado · {fat["grade"]}/4</strong>'
                      f'<p>Señal T1 alta global · {fat["pct"]} % en {fat["n_slices"]} cortes</p>')
        else:
            panel += "<strong>Grado no evaluable</strong>"
        for reason in [fat_note, fat.get("reason"), *fat.get("flags", []), *sel["reasons"]]:
            if reason:
                panel += f"<p>{escape(reason)}</p>"
    else:
        summary = res["summary"]
        panel += (f'<p>{summary["identified"]} identificados · {summary["doubtful"]} dudosos · '
                  f'{summary["unassessable"]} no evaluables · {len(res["missing"])} sin detectar</p>')
    if not original:
        names = {n: table.name_es(v) for v, n in res["numbers"].items() if (lab == v).any()}
        if names:
            panel += "<h3>En este corte</h3>" + legend(names, palette)
    panel += explainability.evidence(res, hl, k)  # Marc: why, slice by slice, with jump buttons
    cdf = pd.DataFrame(cells).drop(columns=["row", "col", "label"], errors="ignore") if cells else pd.DataFrame()
    cdf = cdf.rename(columns={"cell": "celda", "name_es": "músculo dominante", "fraction": "fracción celda",
                              "n_labels": "nº etiquetas", "confidence": "confianza", "tta_agreement": "acuerdo"})
    panel = f'<section class="review-scroll" tabindex="0" aria-label="Hallazgos del corte">{panel}</section>'
    return html, panel, cdf.to_html(index=False) if len(cdf) else ""


def on_select(res, evt: gr.SelectData):
    if not res:
        return gr.update(), gr.update()
    row = evt.index[0]
    muscles = [f for f in res["findings"] if not f["is_bone"]]
    if getattr(evt, "row_value", None):
        name = evt.row_value[0]
        row = next((i for i, f in enumerate(muscles) if f["name_es"] == name), len(muscles))
    if row < len(muscles):
        f = muscles[row]
        return on_pick(res, f["label"]), gr.update(value=f["label"])
    missing = res["missing"][row - len(muscles)]
    region = [r["slice"] for r in res["regions"] if r["region"] == missing["region"]]
    return gr.update(value=region[len(region)//2] if region else 0), gr.update(value=-1)


def jump_to_evidence(res, target):
    if not res or not target:
        return gr.update(), gr.update()
    label, index = map(int, target.split(",")[:2])
    if (label != -1 and label not in res["numbers"]) or not 0 <= index < res["volume"].n_slices:
        return gr.update(), gr.update()
    return gr.update(value=index), gr.update(value=label)


_CSS = """
.md-report {border-left:4px solid #20847e; padding-left:20px!important}
.md-report summary {font-weight:600;cursor:pointer;padding:9px;background:#7298aa15;margin:4px 0}
.md-report td,.md-report th {text-align:left;padding:10px;border-bottom:1px solid #7298aa55;vertical-align:top}
.md-report button {margin:3px}
#md-target {display:none!important}
.md-evidence {line-height:1.55; padding:12px}
.md-evidence p, .md-evidence li {margin:8px 0}
.md-evidence button {color:inherit; border:1px solid #7298aa; border-radius:5px; padding:3px 7px; cursor:pointer}
.md-evidence button:hover {outline:2px solid #238c88}
.md-track {display:grid; grid-template-columns:78px 1fr; align-items:center; font-size:13px; margin:9px 0}
.md-bars {display:flex; gap:1px; min-width:0}
.md-bars button {display:flex; align-items:flex-end; padding:0; border:0; border-radius:2px; min-width:0; flex:1; height:45px; background:#8295a925}
.md-bars span {display:block; width:100%}
.md-bars [aria-current] {outline:2px solid #6797e9; outline-offset:1px}
.md-fat {margin:10px 0; padding:8px 12px; border-left:3px solid #238c88}
"""

_NAVIGATION = """() => {
    document.addEventListener('click', event => {
        const button = event.target.closest('.md-evidence button[data-slice]');
        if (!button) return;
        const trigger = document.getElementById('md-target');
        trigger.dataset.target = [button.dataset.label, button.dataset.slice].join(',');
        trigger.click();
        if (button.closest('.md-report')) document.getElementById('md-slice').scrollIntoView({block:'center'});
    });
}"""


def on_pick(res, label):
    """Muscle chosen in the highlight list: go to its representative slice (as a table click does)."""
    f = next((f for f in (res or {}).get("findings", []) if f["label"] == label), None)
    if f is None:
        return gr.update()
    k = (f.get("fat") or {}).get("evidence_slice")
    return gr.update(value=k if k is not None else f["best_slice"])


_CLEAR_JS = """() => { Object.keys(localStorage).filter(k => k.startsWith('gradio:')).forEach(k => localStorage.removeItem(k)); }"""

with gr.Blocks(title="MyoLens · Visor de RM muscular") as demo:
    state = gr.State(None)
    middle = PREVIEW.n_slices // 2
    initial_view, initial_panel, _ = preview(middle, "Estándar", False)
    with gr.Row(elem_id="brand", equal_height=True):
        gr.HTML('<header><i aria-hidden="true"></i><h1>Myo<span>Lens</span></h1>'
                '<span>Visor de RM muscular</span></header>', scale=3)
        palette = gr.Dropdown(list(PALETTES), value="Estándar", label="Color y daltonismo",
                              filterable=False, min_width=210, scale=1)
    with gr.Row(elem_id="source", equal_height=True):
        series = gr.Dropdown([SYNTH], value=SYNTH, label="Serie de RM", scale=4, min_width=160)
        go = gr.Button("Analizar", variant="primary", min_width=110, scale=1)
        show_example = gr.Button("Ejemplo sintético", min_width=110, scale=1)
    with gr.Accordion("Carpeta y opciones de análisis", open=False):
        root = gr.Textbox(value=DEFAULT_ROOT, label="Carpeta de casos (solo lectura)")
        with gr.Row():
            use_ts = gr.Checkbox(value=False, label="Verificación con TotalSegmentator")
            use_clean = gr.Checkbox(value=True, label="Limpieza anatómica")
        gr.Markdown("Procesamiento local en memoria. Las imágenes y los resultados se descartan al cerrar la sesión.")
    with gr.Row(elem_id="workspace"):
        with gr.Column(scale=3, min_width=320, elem_id="viewer"):
            view = gr.HTML(initial_view)
            k = gr.Slider(0, PREVIEW.n_slices - 1, step=1, value=middle, label="Corte axial", interactive=True)
            with gr.Row():
                original = gr.Checkbox(False, label="Solo RM original", min_width=140)
                contours = gr.Checkbox(True, label="Contornos", min_width=115)
        with gr.Column(scale=2, min_width=290, elem_id="review"):
            highlight = gr.Dropdown([OVERVIEW], value=-1, label="Músculo", interactive=False, visible=False)
            panel = gr.HTML(initial_panel, elem_id="findings")
    table = gr.Dataframe(interactive=False, wrap=True, visible=False, pinned_columns=1, buttons=["fullscreen"],
                         column_widths=["22%", "14%", "21%", "16%", "27%"], elem_id="measurements",
                         label="Hallazgos por músculo · selecciona una fila para ver el corte")
    report = gr.HTML()  # Marc: explanation report (evidence per muscle, literature patterns)
    target = gr.Textbox(visible=False)
    trigger = gr.Button("Ir al corte", elem_id="md-target")
    with gr.Accordion("Cuadrícula y concordancia", open=False):
        show_unc = gr.Checkbox(False, label="Marcar baja concordancia")
        show_grid = gr.Checkbox(False, label="Mostrar cuadrícula")
        grid_n = gr.Slider(4, 16, step=1, value=8, label="Celdas por lado")
        grid_html = gr.HTML(elem_id="cells")
    with gr.Accordion("Detalles del análisis", open=False):
        summary = gr.Markdown(elem_id="technical")
    if os.environ.get("MD_ADULT_VALIDATION"):
        from myolens.myosegmentum_view import build_validation_tab
        with gr.Accordion("Validación Dixon · MyoSegmenTUM", open=False):
            build_validation_tab(demo)
    inputs = [state, k, show_grid, grid_n, highlight, show_unc, contours, palette, original, series]
    display = [view, panel, grid_html]
    outputs = [state, summary, table, k, highlight, view, panel, grid_html,
               show_grid, grid_n, show_unc, contours, original, report]
    root.change(list_series, root, series).then(reset_view, [series, palette], outputs)
    series.input(reset_view, [series, palette], outputs)
    demo.load(list_series, root, series)
    go.click(run, [root, series, use_ts, use_clean, palette], outputs, show_progress_on=view)
    show_example.click(run_example, [palette], outputs)
    demo.load(None, js=_NAVIGATION)
    trigger.click(jump_to_evidence, [state, target], [k, highlight],
                  js="(state, _) => [state, document.getElementById('md-target').dataset.target]").then(draw, inputs, display)
    gr.on(triggers=[control.input for control in (k, show_grid, grid_n, show_unc, contours, palette, original)],
          fn=draw, inputs=inputs, outputs=display, trigger_mode="always_last", show_progress="hidden")
    table.select(on_select, state, [k, highlight]).then(draw, inputs, display)
    highlight.input(on_pick, [state, highlight], k).then(draw, inputs, display)


if __name__ == "__main__":
    css = Path(__file__).with_name("viewer.css").read_text(encoding="utf-8")
    demo.queue().launch(server_name=os.environ.get("MD_HOST", "127.0.0.1"),
                        server_port=int(os.environ.get("MD_PORT", 7860)),
                        theme=gr.themes.Soft(primary_hue="blue", font=["Segoe UI", "Arial", "sans-serif"]),
                        css=css + _CSS, run_history=False, footer_links=[], js=_CLEAR_JS)
