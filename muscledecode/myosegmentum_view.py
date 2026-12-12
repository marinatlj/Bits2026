"""Optional adult validation tab for the local MuscleDecode viewer."""
from __future__ import annotations

import os
from html import escape
from pathlib import Path

import gradio as gr
import nibabel as nib
import pandas as pd

from .labels import LabelTable
from .myosegmentum import DEFAULT_ROOT, load_reference, load_stack
from .render import render_slice


def build_validation_tab(demo, *, autoload=False):
    root = Path(os.environ.get("MD_ADULT_VALIDATION", DEFAULT_ROOT))
    try:
        references = load_reference(root)
    except (OSError, ValueError, KeyError) as error:
        gr.Markdown(f"No se encontró un CSV de referencia válido en `{root}`. {error}")
        return

    stacks = sorted(references)
    choices = [(f"{subject} · bloque {block}", i) for i, (subject, block) in enumerate(stacks)]
    gr.Markdown("Fracción grasa Dixon (PDFF) medida sobre las máscaras manuales de MyoSegmenTUM.")
    if not choices:
        gr.Markdown("El CSV de referencia no contiene bloques.")
        return

    state = gr.State()
    with gr.Row():
        stack_input = gr.Dropdown(label="Caso y bloque", choices=choices, value=0, scale=3)
        run = gr.Button("Comprobar bloque", variant="primary", scale=1)
    summary = gr.Markdown()
    with gr.Row():
        group_input = gr.Dropdown(label="Grupo muscular", choices=[], scale=2)
        cut = gr.Slider(0, 1, step=1, value=0, label="Corte", scale=2)
    view = gr.HTML(show_label=False)
    results = gr.Dataframe(interactive=False, buttons=["fullscreen"], show_label=False, wrap=True)

    def show_slice(data, k, label):
        if not data:
            return ""
        k = int(k)
        volume, labels = data["volume"], data["labels"]
        row = next((r for r in data["rows"] if r["label"] == label), None)
        uri = render_slice(volume.data[k], labels[k], LabelTable(data["entries"]),
                           window=(0, 100), highlight=label, orientation=nib.aff2axcodes(volume.affine)[:2])
        title = f"{row['group'].capitalize()} {row['side']}." if row else volume.name
        detail = f"{escape(volume.name)} · corte {k} · PDFF de 0 a 100 %"
        reading = f"<strong>{row['mean']:.1f} % de PDFF medio</strong>" if row else ""
        return (f'<section class="md-view"><div class="md-view-heading"><div><h2>{escape(title)}</h2>'
                f'<p>{detail}</p></div>{reading}</div><img class="md-scan" src="{uri}" '
                f'alt="Mapa Dixon con máscaras manuales, corte {k}"></section>')

    def show_block(index):
        subject, block = stacks[int(index)]
        try:
            data = load_stack(root, subject, block, references[subject, block])
        except (OSError, ValueError, RuntimeError) as error:
            raise gr.Error(str(error)) from None
        rows = data["rows"]
        first = rows[0]
        options = [(f"{r['group'].capitalize()} {r['side']}.", r["label"]) for r in rows]
        numbers = pd.DataFrame([{
            "Grupo": r["group"].capitalize(), "Lado": r["side"],
            "PDFF medio (%)": round(r["mean"], 2), "Media CSV (%)": r["ref"]["mean"],
            "Mediana (%)": round(r["median"], 2), "Mediana CSV (%)": r["ref"]["median"],
            "Vóxeles ajustados (%)": round(100 * r["adjusted"] / r["voxels"], 1),
            "Coincide con CSV": "Sí" if r["matches_csv"] else "Revisar",
        } for r in rows])
        matches = sum(r["matches_csv"] for r in rows)
        text = (f"**Coinciden {matches} de {len(rows)} mediciones** con el CSV a la precisión de sus decimales. "
                "Para reproducir el CSV, los valores del mapa fuera de rango se ajustan a 0–100 %.")
        return (data, text, gr.update(choices=options, value=first["label"]),
                gr.update(maximum=data["volume"].n_slices - 1, value=first["slice"]),
                show_slice(data, first["slice"], first["label"]), numbers)

    def focus(data, label):
        if data:
            for row in data["rows"]:
                if row["label"] == label:
                    return gr.update(value=row["slice"])
        return gr.update()

    outputs = [state, summary, group_input, cut, view, results]
    run.click(show_block, stack_input, outputs)
    if autoload:
        demo.load(show_block, stack_input, outputs)
    cut.input(show_slice, [state, cut, group_input], view)
    group_input.input(focus, [state, group_input], cut).then(show_slice, [state, cut, group_input], view)
