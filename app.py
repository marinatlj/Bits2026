"""MuscleDecode viewer (Gradio). Run:  .venv\\Scripts\\python app.py  -> http://127.0.0.1:7860

Data handling: DICOM is read read-only into memory; results live in the browser session
state; images are sent as in-memory base64 PNG (no Gradio file cache). Nothing is saved.
"""
import atexit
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
from muscledecode import analysis, grading  # noqa: E402
from muscledecode.io_dicom import find_series, read_series  # noqa: E402
from muscledecode.labels import REGION_ES  # noqa: E402
from muscledecode.phantom import REFERENCE as PHANTOM_REF, make_phantom  # noqa: E402
from muscledecode.pipeline import analyse_volume  # noqa: E402
from muscledecode.render import label_color, render_slice  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402

DEFAULT_ROOT = os.environ.get("MD_CASES", os.path.join("Muscle Decode", "casos"))
MODEL = None


def model():
    global MODEL
    if MODEL is None:
        MODEL = MuscleMapSegmenter()
    return MODEL


STATUS_ICON = {"identificado": "✅", "dudoso": "⚠️", "no evaluable": "⛔"}
SYNTH = "★ Fantoma sintético (demo pública, sin datos de pacientes)"


def list_series(root):
    try:
        s = find_series(root)
    except Exception:
        s = []
    rel = [SYNTH] + [os.path.relpath(x, root) for x in s]
    return gr.update(choices=rel, value=rel[1] if len(rel) > 1 else SYNTH)


def findings_df(res):
    rows = []
    for i, f in enumerate([f for f in res["findings"] if not f["is_bone"]], start=1):
        fat = f.get("fat") or {}
        if fat.get("grade") is not None:
            lo, hi = fat["pct_range"]
            g_lo, g_hi = fat["grade_range"]
            fat_txt = f"{fat['pct']:.0f} % ({min(lo, hi):.0f}–{max(lo, hi):.0f})"
            grade_txt = fat["grade_name"] + (f" (rango {min(g_lo, g_hi)}–{max(g_lo, g_hi)})" if g_lo != g_hi else "")
            fat_why = "; ".join(fat["flags"]) or f"{fat['n_slices']} cortes medidos"
        else:
            fat_txt, grade_txt, fat_why = "", "no evaluable", fat.get("reason") or ""
        rows.append({"#": i, "estado": STATUS_ICON[f["status"]] + " " + f["status"],
                     "músculo": f["name_es"], "infiltración grasa (Mercuri est.)": grade_txt,
                     "% volumen graso": fat_txt, "gradación: detalle": fat_why,
                     "región": REGION_ES.get(f["model_region"], f["model_region"]),
                     "cortes": f"{f['slices'][0]}–{f['slices'][-1]} ({f['n_slices']})",
                     "mejor corte": f["best_slice"], "área máx cm²": f["max_area_cm2"],
                     "vol. cm³": f["volume_cm3"], "confianza": f["mean_confidence"],
                     "acuerdo": f["tta_agreement"], "Dice TotalSeg": f["totalseg_dice"],
                     "simetría I/D": f["contralateral_volume_ratio"], "motivo": "; ".join(f["reasons"]),
                     "_label": f["label"]})
    for m in res["missing"]:
        rows.append({"#": "", "estado": "⛔ no detectado", "músculo": m["name_es"],
                     "infiltración grasa (Mercuri est.)": "no evaluable",
                     "gradación: detalle": (m.get("fat") or {}).get("reason", "músculo no detectado"),
                     "región": REGION_ES.get(m["region"], m["region"]), "motivo": "; ".join(m["reasons"])})
    return pd.DataFrame(rows)


def run(root, series, use_ts, use_clean=True, progress=gr.Progress()):
    if not series:
        raise gr.Error("Elige una serie")
    ref = None
    if series == SYNTH:
        vol, ref = make_phantom(model().table)
    else:
        try:
            vol = read_series(os.path.join(root, series))
        except Exception as e:  # SeriesError or unreadable folder: explain it and clear old results
            msg = f"Serie no válida: {e}" if isinstance(e, ValueError) else f"No se pudo leer la serie: {e}"
            gr.Warning(msg)
            return (None, f"### ❌ {series}\n\n**{msg}**\n\nNo se muestra ningún resultado para esta serie.",
                    pd.DataFrame(), gr.update(maximum=1, value=0),
                    gr.update(choices=[("(ninguno)", -1)], value=-1), "", "", pd.DataFrame())
    progress(0.05, desc="Segmentando (MuscleMap, multiescala + espejo)…")
    res = analyse_volume(vol, model(), use_totalseg=use_ts, clean=use_clean,
                         progress=lambda f: progress(0.05 + 0.6 * f, desc="Segmentando…"))
    res["numbers"] = {f["label"]: i for i, f in enumerate([f for f in res["findings"] if not f["is_bone"]], start=1)}
    df = findings_df(res)
    st = res["seg"].get("scale_table") or []
    scales_md = "\n".join(
        f"| {'**' + str(r['scale']) + ' ◀**' if r.get('chosen') else r['scale']} | {r['coverage']} | {r['confidence']} | "
        f"{r['n_labels']} | {r['score']} | {'sí' if r.get('within_plateau') else ''} |" for r in st)
    s = res["summary"]
    prov = res["provenance"]
    md = (f"### Resumen — {series}\n"
          f"- Cortes: **{vol.n_slices}** · espaciado {vol.spacing[0]:.2f}×{vol.spacing[1]:.2f}×{vol.spacing[2]:.1f} mm · edad {vol.meta.get('age', '?')}\n"
          f"- Músculos encontrados **{s['muscles_found']}** → ✅ {s['identified']} identificados · ⚠️ {s['doubtful']} dudosos · ⛔ {s['unassessable']} no evaluables · ⛔ {s['expected_not_found']} esperados no detectados\n"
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
        md += "\n**⚠️ Avisos de la serie**\n" + "\n".join(f"- {w}" for w in warns) + "\n"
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
                   "Validado frente a PDFF Dixon en datos públicos (tools/grading_bench.py). En T1 los grados 0 y 1 "
                   "se distinguen con menos seguridad; por eso se muestra el rango.\n")
            if fs.get("warning"):
                md += f"\n⚠️ {fs['warning']}\n"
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
    choices = [("(ninguno)", -1)] + [(f"{res['numbers'][f['label']]}. {f['name_es']}", f["label"])
                                     for f in res["findings"] if not f["is_bone"]]
    k = vol.n_slices // 2
    return (res, md, df.drop(columns=["_label"], errors="ignore"),
            gr.update(maximum=vol.n_slices - 1, value=k), gr.update(choices=choices, value=-1),
            *draw(res, k, False, 8, -1, False, True))


def draw(res, k, show_grid, grid_n, highlight, show_unc, contours):
    if not res:
        return "", "", pd.DataFrame()
    vol, seg = res["volume"], res["seg"]
    k = int(k)
    lab, conf, agr = seg["labels"][k], seg["confidence"][k], seg["tta_agree"][k]
    cells = analysis.grid_cells(lab, conf, agr, int(grid_n), model().table) if show_grid else []
    hl = None if highlight in (None, -1) else int(highlight)
    fat2d, fat_note = None, ""
    sel = next((f for f in res["findings"] if f["label"] == hl and not f["is_bone"]), None) if hl else None
    if sel is not None and sel.get("fat"):
        fat = sel["fat"]
        row = next((e for e in fat["evidence"] if e["slice"] == k), None)
        if row is not None:  # show exactly the voxels counted as fatty in this slice
            fat2d = grading.interior(seg["labels"][k] == hl) & (vol.data[k] >= row["threshold"])
            fat_note = (f" · <b>{sel['name_es']}</b>: {row['pct']:.0f} % de su volumen con señal de grasa en este corte "
                        f"(grado global {fat['grade_name']}, {fat['pct']:.0f} %); vóxeles grasos en <span style='color:#ffb000'>ámbar</span>")
        elif fat["grade"] is None:
            fat_note = f" · <b>{sel['name_es']}</b>: infiltración no evaluable ({fat['reason']})"
        else:
            fat_note = (f" · <b>{sel['name_es']}</b>: grado {fat['grade_name']} ({fat['pct']:.0f} %); este corte no se usó "
                        f"para graduar — corte representativo: {fat['evidence_slice']}")
    uri = render_slice(vol.data[k], lab, model().table, numbers=res["numbers"], highlight=hl,
                       grid_n=int(grid_n) if show_grid else 0, grid_cells=cells, contours=contours,
                       uncertain2d=(agr.astype(np.float32) < analysis.TTA_OK) if show_unc else None, fat2d=fat2d)
    r = res["regions"][k]
    legend = " ".join(
        f"<span style='display:inline-block;margin:2px 6px;'><span style='background:rgb{label_color(v)};"
        f"display:inline-block;width:10px;height:10px;'></span> {n}. {model().table.name_es(v)}</span>"
        for v, n in res["numbers"].items() if (lab == v).any())
    gaps = vol.meta.get("gap_after") or []
    gap_note = ""
    if k < len(gaps) and gaps[k]:
        gap_note += f" · <span style='color:#e67e22'>⚠️ salto de {vol.meta['spacing_to_next_mm'][k]} mm hasta el corte siguiente</span>"
    if 0 < k <= len(gaps) and gaps[k - 1]:
        gap_note += f" · <span style='color:#e67e22'>⚠️ salto de {vol.meta['spacing_to_next_mm'][k - 1]} mm desde el corte anterior</span>"
    html = (f"<div><b>Corte {k}</b> · z = {r['z_mm']} mm · región: <b>{r['region_es']}</b> "
            f"(áreas muscular por región mm²: {r['scores_mm2']}){gap_note}{fat_note}</div>"
            f"<img src='{uri}' style='max-width:100%;image-rendering:pixelated;'/>"
            f"<div style='font-size:12px'>{legend}</div>"
            f"<div style='font-size:11px;color:#888'>Convención radiológica: derecha del paciente a la izquierda de la imagen."
            f"{' Rayado rojo = baja concordancia del ensemble.' if show_unc else ''}</div>")
    cdf = pd.DataFrame(cells).drop(columns=["row", "col", "label"], errors="ignore") if cells else pd.DataFrame()
    cdf = cdf.rename(columns={"cell": "celda", "name_es": "músculo dominante", "fraction": "fracción celda",
                              "n_labels": "nº etiquetas", "confidence": "confianza", "tta_agreement": "acuerdo"})
    return html, cdf.to_html(index=False) if len(cdf) else "", cdf


def on_select(res, evt: gr.SelectData):
    if not res:
        return gr.update(), gr.update()
    row = evt.index[0]
    muscles = [f for f in res["findings"] if not f["is_bone"]]
    if row < len(muscles):
        f = muscles[row]
        k = (f.get("fat") or {}).get("evidence_slice")  # graded muscle: go to its representative slice
        return gr.update(value=k if k is not None else f["best_slice"]), gr.update(value=f["label"])
    return gr.update(), gr.update()


def on_pick(res, label):
    """Muscle chosen in the highlight list: go to its representative slice (as a table click does)."""
    f = next((f for f in (res or {}).get("findings", []) if f["label"] == label), None)
    if f is None:
        return gr.update()
    k = (f.get("fat") or {}).get("evidence_slice")
    return gr.update(value=k if k is not None else f["best_slice"])


_CLEAR_JS = """() => { Object.keys(localStorage).filter(k => k.startsWith('gradio:')).forEach(k => localStorage.removeItem(k)); }"""

with gr.Blocks(title="MuscleDecode — identificación y contorno muscular") as demo:
    gr.Markdown("## MuscleDecode · identificación y delimitación de músculos (RM T1 de cuerpo entero pediátrica)\n"
                "Todo se procesa en memoria; no se guardan imágenes, máscaras ni informes.")
    state = gr.State(None)
    with gr.Row():
        root = gr.Textbox(value=DEFAULT_ROOT, label="Carpeta de casos (solo lectura)", scale=3)
        _init = [SYNTH] + ([os.path.relpath(x, DEFAULT_ROOT) for x in find_series(DEFAULT_ROOT)] if os.path.isdir(DEFAULT_ROOT) else [])
        series = gr.Dropdown(label="Serie", choices=_init, value=_init[1] if len(_init) > 1 else SYNTH,
                             allow_custom_value=True, scale=3)
        use_ts = gr.Checkbox(value=True, label="Verificación cruzada con TotalSegmentator", scale=1)
        use_clean = gr.Checkbox(value=True, label="Limpieza anatómica (un trozo por músculo y corte)", scale=1)
        go = gr.Button("Analizar", variant="primary", scale=1)
    summary = gr.Markdown()
    with gr.Row():
        with gr.Column(scale=3):
            k = gr.Slider(0, 1, step=1, value=0, label="Corte")
            with gr.Row():
                show_grid = gr.Checkbox(False, label="Cuadrícula")
                grid_n = gr.Slider(4, 16, step=1, value=8, label="N×N")
                show_unc = gr.Checkbox(False, label="Marcar baja concordancia")
                contours = gr.Checkbox(True, label="Contornos")
            highlight = gr.Dropdown(label="Resaltar músculo", choices=[("(ninguno)", -1)], value=-1,
                                    allow_custom_value=True)
            view = gr.HTML()
        with gr.Column(scale=2):
            gr.Markdown("**Celdas de la cuadrícula (corte actual)**: músculo dominante, fracción de la celda, confianza y acuerdo")
            grid_html = gr.HTML()
            grid_df = gr.State()
    gr.Markdown("### Hallazgos por músculo (clic en una fila → va a su mejor corte)")
    table = gr.Dataframe(interactive=False, wrap=True)

    root.change(list_series, root, series)
    demo.load(list_series, root, series)
    go.click(run, [root, series, use_ts, use_clean], [state, summary, table, k, highlight, view, grid_html, grid_df])
    for c in (k, show_grid, grid_n, highlight, show_unc, contours):
        c.change(draw, [state, k, show_grid, grid_n, highlight, show_unc, contours], [view, grid_html, grid_df])
    table.select(on_select, state, [k, highlight])
    highlight.input(on_pick, [state, highlight], k)  # user's choice only (not the programmatic update above)

if __name__ == "__main__":
    # run_history=False: Gradio 6 otherwise stores every run (incl. rendered slices) in the
    # browser's localStorage, which would be a persistent copy of patient images.
    demo.queue().launch(server_name=os.environ.get("MD_HOST", "127.0.0.1"),
                        server_port=int(os.environ.get("MD_PORT", 7860)),
                        run_history=False, footer_links=[], js=_CLEAR_JS)
