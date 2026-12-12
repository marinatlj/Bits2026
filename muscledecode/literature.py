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


def panel(result, jump, excluded=()):
    data = observations(result, excluded)
    intro = ("Se comparan grados revisados de la misma escala, lado y corte." if data else
             "Sin grados comparables revisados. Se muestran únicamente referencias bibliográficas.")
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
        blocks.append(f"""<details class="md-pattern"><summary>{escape(p['code'])} · {escape(p['title'])}</summary>
        <p><b>Mayor afectación descrita</b> · {names('higher')}</p>
        <p><b>Preservación relativa</b> · {names('lower')}</p>
        <p>{escape(p['context'])}</p><p><small>{refs}</small></p>{summary}</details>""")
    return f"""<details class="md-literature"><summary>Patrones publicados · {len(blocks)} grupos</summary>
    <p>{intro} Los patrones se solapan. Esta selección bibliográfica no está validada como
    clasificador y no estima probabilidades. La ausencia de una medición no implica preservación.</p>
    {''.join(blocks)}</details>"""
