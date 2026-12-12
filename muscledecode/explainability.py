"""Trace each statement to the segmentation or to a supplied fat measurement."""
from html import escape

import numpy as np

from . import analysis


def build_profiles(result):
    """Reuse the segmentation's area threshold and original zero-based indices."""
    seg = result["seg"]
    pixel_area = float(np.prod(result["volume"].spacing[:2]))
    profiles = {}
    for finding in result["findings"]:
        if finding["is_bone"]:
            continue
        label = finding["label"]
        points = {}
        for k in finding["slices"]:
            mask = seg["labels"][k] == label
            points[k] = {
                "area": float(mask.sum()) * pixel_area / 100,
                "confidence": float(seg["confidence"][k][mask].mean(dtype=np.float64)),
                "agreement": float(seg["tta_agree"][k][mask].mean(dtype=np.float64)),
            }
        profiles[label] = points
    return profiles


def _jump(label, k, text, title=""):
    return (f'<button type="button" data-label="{int(label)}" data-slice="{int(k)}" '
            f'title="{escape(title, quote=True)}">{escape(text)}</button>')


def _chart(points, count, label, active, key, title, scale):
    bars = []
    for k in range(count):
        point = points.get(k)
        current = ' aria-current="true"' if k == active else ""
        if point:
            value = point[key]
            amount = f"{value:.2f} cm²" if key == "area" else f"{value:.1%}"
            height = 100 * value / scale
            color = "#238c88"
            if key == "agreement" and value < analysis.TTA_OK:
                color = "#c46b25"
            if key == "confidence" and value < analysis.CONF_OK:
                color = "#c46b25"
        else:
            amount = "sin detección suficiente"
            height, color = 0, "transparent"
        hint = f"{title} · corte {k} · {amount}"
        bars.append(f'<button type="button" data-label="{label}" data-slice="{k}"{current} '
                    f'aria-label="{hint}" title="{hint}">'
                    f'<span style="height:{height:.2f}%;background:{color}"></span></button>')
    return f'<div class="md-track">{title}<div class="md-bars">{"".join(bars)}</div></div>'


def _fat(result, label):
    """Optional contract: result['fat'][label] is a list of sourced assessments.

    Each item supplies slice (zero-based), grade (including scale or units)
    and basis (method and measurement). Missing input means no assessment.
    """
    lines = []
    for item in (result.get("fat") or {}).get(label, []):
        k = item.get("slice")
        if not isinstance(k, (int, np.integer)) or not 0 <= k < result["volume"].n_slices:
            continue
        if item.get("grade") is None or not item.get("basis"):
            continue
        lines.append(f'{_jump(label, k, f"Corte {k}")} · {escape(str(item["grade"]))} '
                     f'· {escape(str(item["basis"]))}')
    if not lines:
        return ""
    return '<div class="md-fat"><b>Infiltración grasa</b><br>' + "<br>".join(lines) + "</div>"


def evidence(result, label, active):
    findings = [f for f in result["findings"] if not f["is_bone"]]
    finding = next((f for f in findings if f["label"] == label), None)
    if finding is None:
        return "<p>Selecciona un músculo para ver sus mediciones y los cortes que las sustentan.</p>"
    points = result["profiles"][label]
    count = result["volume"].n_slices
    first, last = min(points), max(points)
    peak = finding["best_slice"]
    weakest = min(points, key=lambda k: points[k]["agreement"])
    current = points.get(active)
    if current:
        detail = (f'{current["area"]:.2f} cm² · confianza {current["confidence"]:.1%} '
                  f'· acuerdo {current["agreement"]:.1%}')
    else:
        detail = f"Sin detección de al menos {analysis.MIN_AREA_MM2:g} mm²."
    gaps = [_jump(label, k, str(k)) for k in range(first, last + 1) if k not in points]
    gap_note = "Cortes intermedios sin detección suficiente " + " ".join(gaps) if gaps else ""
    meta = result["volume"].meta
    jumps = {k for k, flag in enumerate(meta.get("gap_after", [])) if flag and k+1 < count}
    acquisition = []
    for k in sorted(jumps):
        distance = meta["spacing_to_next_mm"][k]
        acquisition.append(f'Salto de adquisición de {distance:g} mm entre '
                           f'{_jump(label, k, str(k))} y {_jump(label, k+1, str(k+1))}. '
                           'Sin imágenes intermedias para evaluar continuidad.')
    changes = []
    for k in points:
        if k - 1 in points and k - 1 not in jumps:
            change = points[k]["area"] - points[k - 1]["area"]
            changes.append((abs(change), k, change))
    change_note = ""
    if changes:
        _, end, delta = max(changes)
        change_note = (f'Mayor variación de área entre cortes consecutivos '
                       f'{_jump(label, end-1, str(end-1))} → {_jump(label, end, str(end))} '
                       f'({delta:+.2f} cm²).')
    charts = "".join(_chart(points, count, label, active, key, title, maximum)
                     for key, title, maximum in (
                         ("area", "Área", points[peak]["area"]),
                         ("confidence", "Confianza", 1),
                         ("agreement", "Acuerdo", 1)))
    checks = []
    if finding["side_check"] is not None:
        checks.append("Lateralidad " + ("coherente" if finding["side_check"] else "incoherente"))
    if finding["totalseg_dice"] is not None:
        checks.append(f'Dice entre modelos {finding["totalseg_dice"]:.3f}')
    return f"""
    <section class="md-evidence">
      <h3>{escape(finding["name_es"])} · {escape(finding["status"])}</h3>
      <p>{escape(". ".join(finding["reasons"]))}</p>
      <p>Serie · {len(points)} de {count} cortes · confianza media {finding["mean_confidence"]:.1%}
      · acuerdo medio {finding["tta_agreement"]:.1%}</p>
      <p>{" · ".join(checks)}</p>
      <p><b>Corte {active}</b> · {detail}</p>
      {charts}
      <small>Pulsa una barra para abrir el corte. Naranja indica valores bajo el umbral.
      El área se muestra respecto al máximo del músculo.</small>
      <p>{_jump(label, peak, f"Área máxima · {peak}")} {_jump(label, weakest, f"Menor acuerdo · {weakest}")}</p>
      <p>{"<br>".join(acquisition)}</p><p>{gap_note}</p><p>{change_note}</p>
      <details><summary>Cómo se interpreta</summary>
      La confianza resume la puntuación del modelo en la máscara.
      El acuerdo mide cuántas variantes de escala y espejo coinciden con la etiqueta final.
      Umbrales de revisión de la serie · confianza {analysis.CONF_OK:.0%}, acuerdo {analysis.TTA_OK:.0%}.
      Son controles heurísticos de segmentación. La valoración de grasa requiere su propia medición.
      </details>
      {_fat(result, label)}
    </section>"""


def report(result):
    rows = []
    for f in result["findings"]:
        if f["is_bone"]:
            continue
        label, k = f["label"], f["best_slice"]
        rows.append(f'<li><b>{escape(f["name_es"])}</b> · {escape(f["status"])} · '
                    f'{escape(". ".join(f["reasons"]))}. '
                    f'{f["n_slices"]} cortes · {_jump(label, k, f"Área máxima · corte {k}")}'
                    f'{_fat(result, label)}</li>')
    for missing in result["missing"]:
        covered = [r["slice"] for r in result["regions"] if r["region"] == missing["region"]]
        link = _jump(-1, covered[len(covered)//2], "Ver región") if covered else ""
        rows.append(f'<li><b>{escape(missing["name_es"])}</b> · No evaluable. '
                    f'Sin detección suficiente en la región prevista. {link}</li>')
    return '<section class="md-evidence"><ul>' + "".join(rows) + "</ul></section>"
