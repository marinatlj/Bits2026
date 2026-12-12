"""Local literature review. Never uses confidence, area or missing masks as fat grades."""
import json
from collections import defaultdict
from html import escape
from pathlib import Path

from . import analysis
from .labels import ES, SIDE_ES

PATTERNS = json.loads(Path(__file__).with_name("patterns.json").read_text(encoding="utf8"))


def observations(result, excluded=()):
    """Only explicit reviewed ordinal measurements. Reject duplicate or ambiguous keys."""
    index = defaultdict(list)
    for f in result["findings"]:
        if f["is_bone"] or f["status"] != "identificado" or f["side"] not in ("left", "right"):
            continue
        label = f["label"]
        for item in (result.get("fat") or {}).get(label, []):
            k = item.get("slice")
            if type(k) is not int or k in excluded:
                continue
            pt = result["profiles"].get(label, {}).get(k)
            if not pt or not (pt["agreement"] >= analysis.TTA_OK and pt["confidence"] >= analysis.CONF_OK):
                continue
            grade, scale = item.get("grade"), item.get("scale")
            if (item.get("reviewed") is not True or not str(item.get("basis") or "").strip()
                    or scale != "Mercuri-0-4" or type(grade) is not int or not 0 <= grade <= 4):
                continue
            index[f["side"], k, f["anatomy"]].append((label, grade))
    return {key: values[0] for key, values in index.items() if len(values) == 1}


def contrasts(pattern, data):
    """Show the direction of each observed pair, never a disease score."""
    for (side, k, muscle), (label, grade) in sorted(data.items()):
        if muscle not in pattern["higher"]:
            continue
        for other in pattern["lower"]:
            match = data.get((side, k, other))
            if match is None:
                continue
            second, value = match
            direction = "Mismo sentido" if grade > value else "Sentido contrario" if grade < value else "Sin diferencia"
            yield side, k, label, muscle, grade, second, other, value, direction


def automatic_rows(result, excluded):
    """Separate T1 signal from reviewed grades. Keep matched, reliable slices only."""
    data = {}
    for f in result["findings"]:
        est = f.get("fat_infiltration") or {}
        if f["status"] != "identificado" or est.get("grade") is None or f["side"] not in ("left", "right"):
            continue
        for row in est["evidence"]:
            k = row["slice"]
            pt = result["profiles"][f["label"]].get(k)
            if k in excluded or not pt or not (pt["agreement"] >= analysis.TTA_OK and pt["confidence"] >= analysis.CONF_OK):
                continue
            data[f["side"], k, f["anatomy"]] = f["label"], row
    return data


def paired_signal(pattern, data, jump):
    pairs = defaultdict(list)
    for (side, k, a), (lab, x) in sorted(data.items()):
        if a not in pattern["higher"]:
            continue
        for b in pattern["lower"]:
            match = data.get((side,k,b))
            if match:
                lab2, y = match
                pairs[side,a,b,lab,lab2].append((k,x,y))
    lines = []
    for (side,a,b,lab,lab2), samples in pairs.items():
        if len(samples) < 2:
            continue
        def avg(at, key):
            return sum(100 * r[at][key] / r[at]["pixels"] for r in samples) / len(samples)
        x, y = avg(1,"bright_pixels"), avg(2,"bright_pixels")
        direction = "Diferencia sensible al umbral o sin separación"
        if avg(1,"low_count") > avg(2,"high_count"):
            direction = "Mismo sentido que el patrón"
        elif avg(1,"high_count") < avg(2,"low_count"):
            direction = "Sentido contrario al patrón"
        links = " ".join(jump(lab,k,str(k)) + " / " + jump(lab2,k,str(k)) for k,_,_ in samples)
        lines.append(f'<li>{SIDE_ES[side]} · {ES[a]} {x:.1f}% frente a {ES[b]} {y:.1f}% · {direction}'
                     f'<details><summary>{len(samples)} cortes comunes · primer / segundo músculo</summary>{links}</details></li>')
    if not lines:
        return ""
    return ('<details class="md-auto"><summary>Señal T1 automática · sin revisión médica</summary>'
            '<p>Media del porcentaje de píxeles brillantes en los mismos cortes, con igual peso por corte. '
            'Se requieren dos o más cortes por lado. El sentido se muestra solo si los intervalos al variar el umbral no se solapan. '
            'No es una medición Dixon ni una estimación de riesgo.</p><ul>' + "".join(lines) + "</ul></details>")


def panel(result, jump, excluded=()):
    data = observations(result, excluded)
    intro = ("Se comparan grados revisados de la misma escala, lado y corte." if data else
             "Sin grados comparables revisados. Se muestran únicamente referencias bibliográficas.")
    auto = automatic_rows(result, excluded)
    if auto and not data:
        intro = "Contrastes exploratorios de señal T1, separados de los grados revisados."
    blocks = []
    for p in PATTERNS:
        def names(key):
            return ", ".join(ES[m] for m in p[key]) or "Sin contraste individual codificado"

        refs = " · ".join(escape(s["file"]) + " (PDF, pág. " + ", ".join(map(str, s["pages"])) + ")"
                          for s in p["sources"])
        rows = []
        for side, k, lab, a, x, lab2, b, y, direction in contrasts(p, data):
            first = jump(lab, k, f"{ES[a]} · {x}")
            second = jump(lab2, k, f"{ES[b]} · {y}")
            rows.append(f"<li>{SIDE_ES[side]} · corte {k} · {first} frente a {second} · {direction}</li>")
        summary = ("<details><summary>Contrastes observados · Mercuri 0–4</summary><ul>"
                   + "".join(rows) + "</ul></details>" if rows else
                   "<small>Sin comparación individual disponible.</small>")
        automatic = paired_signal(p, auto, jump)
        if automatic and not rows:
            summary = ""
        blocks.append(f"""<details class="md-pattern"><summary>{escape(p['code'])} · {escape(p['title'])}</summary>
        <p><b>Mayor afectación descrita</b> · {names('higher')}</p>
        <p><b>Preservación relativa</b> · {names('lower')}</p>
        <p>{escape(p['context'])}</p><p><small>{refs}</small></p>{summary}{automatic}</details>""")
    return f"""<details class="md-literature"><summary>Patrones publicados · {len(blocks)} grupos</summary>
    <p>{intro} Los patrones se solapan. Esta selección bibliográfica no está validada como
    clasificador y no estima probabilidades. La ausencia de una medición no implica preservación.</p>
    {''.join(blocks)}</details>"""
