"""Trace each statement to the segmentation or to a supplied fat measurement."""
from html import escape

import numpy as np

from . import analysis, literature, grading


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
            y, x = np.nonzero(mask)
            points[k] = {
                "center": np.array([x.mean(), y.mean()]) * result["volume"].spacing[:2],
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


def _fat(result, label, active=None):
    """Optional contract: result['fat'][label] is a list of sourced assessments.

    Each item supplies slice (zero-based), grade (including scale or units)
    and basis (method and measurement). Missing input means no assessment.
    """
    lines = []
    est = next((f.get("fat_infiltration") for f in result["findings"] if f["label"] == label), None)
    if est:
        grade = est["grade"]
        if grade is None:
            lines.append("T1 no evaluable · " + escape(est["reason"] or "sin evidencia"))
        else:
            k = est["evidence_slice"]
            lo, hi = est["grade_range"]
            lines.append(f'<span class="md-t1">Grado T1 estimado {grade}/4 · {grading.GRADE_NAMES[grade]} · '
                         f'{est["bright_pct"]:.1f}% de píxeles brillantes en {len(est["evidence"])} cortes. '
                         f'Rango al variar el umbral {lo}–{hi}. '
                         f'{_jump(label,k,f"Corte representativo · {k}")}</span>')
            if est.get("sensitivity"):
                lines.append("<b>Revisar antes de interpretar</b> · " + ". ".join(est["sensitivity"]) + ".")
                if est["influential"]:
                    lines.append("Cortes influyentes " + " ".join(_jump(label,i,str(i)) for i in est["influential"]))
            if est.get("core_pct") is not None:
                lines.append(f'Interior {est["core_pct"]:.1f}% brillante · cobertura {est["coverage"]:.1%}.')
            if est["recovered_pixels"]:
                lines.append(f'Antes de completar el contorno {est["original_pct"]:.1f}%.' if est["original_pct"] is not None
                             else "Sin estimación previa a la corrección del contorno.")
            if active is not None:
                row = next((r for r in est["evidence"] if r["slice"] == active), None)
                lines.append(f'Corte {active} · {row["bright_pixels"]}/{row["pixels"]} píxeles brillantes · '
                             f'umbral {row["threshold"]:.1f} · {row["recovered_pixels"]} píxeles añadidos.'
                             if row else "Este corte no contribuyó al grado.")
        if est["pdff"]:
            d = est["pdff"]
            lines.append(f'Dixon PDFF · {d["pct"]:.1f}% ' + _jump(label,d["evidence_slice"],"Ver referencia"))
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
      <p>{_reason(finding)}</p>
      <p>Serie · {len(points)} de {count} cortes · confianza media {finding["mean_confidence"]:.1%}
      · acuerdo medio {finding["tta_agreement"]:.1%}</p>
      <p>{" · ".join(checks)}</p>
      <p><b>Corte {active}</b> · {detail}</p>
      <p>{_comparison(result,label,active)}</p>
      {charts}
      <small>Pulsa una barra para abrir el corte. Naranja indica valores bajo el umbral.
      El área se muestra respecto al máximo del músculo.</small>
      <p>{_jump(label, peak, f"Área máxima · {peak}")} {_jump(label, weakest, f"Menor acuerdo · {weakest}")}</p>
      <p>{"<br>".join(acquisition)}</p><p>{gap_note}</p><p>{change_note}</p><p>{_continuity(result,label)}</p>
      <details><summary>Cómo se interpreta</summary>
      La confianza resume la puntuación del modelo en la máscara.
      El acuerdo mide cuántas variantes de escala y espejo coinciden con la etiqueta final.
      Umbrales de revisión de la serie · confianza {analysis.CONF_OK:.0%}, acuerdo {analysis.TTA_OK:.0%}.
      Son controles heurísticos de segmentación. La valoración de grasa requiere su propia medición.
      </details>
      {_fat(result, label, active)}
    </section>"""


def _reason(f):
    reasons = []
    if f["status"] == "no evaluable":
        reasons.append(f'El {f["fov_edge_fraction"]:.1%} de la máscara toca el borde. Compruebe el campo de visión.')
    if f["side_check"] is False:
        reasons.append("Revise el lado asignado frente al músculo contralateral.")
    if f["mean_confidence"] < analysis.CONF_OK:
        reasons.append(f'La confianza media es del {f["mean_confidence"]:.1%}, por debajo del {analysis.CONF_OK:.0%}.')
    if f["tta_agreement"] < analysis.TTA_OK:
        reasons.append(f'Las predicciones coinciden en un {f["tta_agreement"]:.1%} de media. El umbral de revisión es {analysis.TTA_OK:.0%}.')
    if f["totalseg_dice"] is not None and f["totalseg_dice"] < 0.3:
        reasons.append(f'Los modelos delimitan zonas distintas (Dice {f["totalseg_dice"]:.2f}, umbral 0,30).')
    if f["n_slices"] == 1:
        reasons.append("Solo hay un corte con detección suficiente. No se puede verificar la continuidad.")
    return " ".join(reasons) or "La identificación supera los controles automáticos disponibles."


def _continuity(result, label):
    points = result["profiles"][label]
    gaps = result["volume"].meta.get("gap_after", [])
    pairs = [k for k in points if k-1 in points and not (k <= len(gaps) and gaps[k-1])]
    if not pairs:
        return "Sin pares de cortes contiguos comparables."
    measures = [
        ("Desplazamiento del centro en el plano", lambda a,b: np.linalg.norm(a["center"]-b["center"]), "mm"),
        ("Cambio de confianza", lambda a,b: abs(a["confidence"]-b["confidence"])*100, "puntos porcentuales"),
    ]
    lines = []
    for title, metric, unit in measures:
        value, k = max((metric(points[j],points[j-1]),j) for j in pairs)
        lines.append(f'{title} · {value:.1f} {unit} entre {_jump(label,k-1,str(k-1))} y {_jump(label,k,str(k))}')
    return "Máximos entre cortes contiguos<br>" + "<br>".join(lines)


def _comparison(result, label, active):
    other = result["table"].mirror(label)
    points = result["profiles"]
    if other == label or active not in points[label] or active not in points.get(other, {}):
        return "Comparación bilateral no disponible en este corte."
    name = result["table"].name_es(other)
    area = points[other][active]["area"]
    return f'En el mismo corte · {_jump(other, active, name)} {area:.2f} cm². Compare los contornos antes de interpretar una diferencia.'


def audit(result, html):
    """Check rendered rows and their targets against the segmentation, not clinical accuracy."""
    import re
    from collections import Counter
    expected = Counter(str(f["label"]) for f in result["findings"] if not f["is_bone"])
    expected["missing"] = len(result["missing"])
    seen = Counter(re.findall(r'data-finding="([^"]+)"', html))
    targets = re.findall(r'data-label="(-?\d+)" data-slice="(\d+)"', html)
    invalid = 0
    for label, index in targets:
        label, index = int(label), int(index)
        if not 0 <= index < result["volume"].n_slices or (label != -1 and label not in result["profiles"]):
            invalid += 1
    for label, peak in re.findall(r'data-peak="(\d+),(\d+)"', html):
        if (label, peak) not in targets:
            invalid += 1
    for label, index in re.findall(r'data-peak="(\d+),(\d+)"', html):
        pts = result["profiles"].get(int(label), {})
        if int(index) not in pts or pts[int(index)]["area"] != max(p["area"] for p in pts.values()):
            invalid += 1
    return sum((expected-seen).values()), sum((seen-expected).values()), invalid, len(targets)


def report(result):
    muscles = [f for f in result["findings"] if not f["is_bone"]]
    n = result["volume"].n_slices
    flat = [k for k, image in enumerate(result["volume"].data)
            if not np.isfinite(image).all() or image.max() == image.min()]
    quality = ("Cortes sin contraste o con valores no válidos. No evaluables " +
               " ".join(_jump(-1,k,str(k)) for k in flat)) if flat else ""
    groups = {"No evaluables": [], "Revisar identificación o continuidad": [], "Superan los controles disponibles": []}
    for f in muscles:
        label, k = f["label"], f["best_slice"]
        pts = result["profiles"][label]
        weak = min(pts, key=lambda j: pts[j]["agreement"])
        gaps = [j for j in range(min(pts),max(pts)+1) if j not in pts]
        compromised = any(k in pts for k in flat)
        group = (0 if f["status"] == "no evaluable" or compromised else
                 1 if f["status"] == "dudoso" or gaps or len(pts)==1 else 2)
        links = (f'<span data-peak="{label},{k}">{_jump(label,k,f"Área máxima · {k}")}</span> '
                 f'{_jump(label, weak, f"Menor acuerdo · {weak}")}')
        if gaps:
            links += " " + _jump(label,gaps[0],f"Primera interrupción · {gaps[0]}")
        note = f' En {len(gaps)} cortes intermedios la detección es insuficiente.' if gaps else ""
        if compromised:
            note += " La detección incluye cortes no evaluables. Revise la serie."
        groups[list(groups)[group]].append(
            f'<tr data-finding="{label}"><td><b>{escape(f["name_es"])}</b><br>{len(pts)} de {n} cortes</td>'
            f'<td>{_reason(f)}{note}<br><small>Confianza {f["mean_confidence"]:.1%} · acuerdo {f["tta_agreement"]:.1%}</small>'
            f'{_fat(result,label)}</td><td>{links}</td></tr>')
    for m in result["missing"]:
        covered = [r["slice"] for r in result["regions"] if r["region"] == m["region"]]
        link = _jump(-1, covered[len(covered)//2], "Ver región") if covered else "Sin cobertura"
        groups["No evaluables"].append(f'<tr data-finding="missing"><td>{escape(m["name_es"])}</td>'
            f'<td>Sin detección suficiente en la región prevista. No implica ausencia anatómica.</td><td>{link}</td></tr>')
    body = quality
    for title, rows in groups.items():
        if rows:
            body += (f'<details><summary>{title} · {len(rows)}</summary><div style="overflow:auto"><table>'
                     '<thead><tr><th>Músculo y cobertura</th><th>Motivo</th><th>Revisar cortes</th></tr></thead>'
                     f'<tbody>{"".join(rows)}</tbody></table></div></details>')
    body += literature.panel(result, _jump, flat)
    omitted, extra, invalid, total = audit(result, body)
    gaps = sum(result["volume"].meta.get("gap_after", []))
    src = "Simulación" if result.get("demo") or result["volume"].meta.get("synthetic") else "Serie local"
    counts = " · ".join(f"{key} ({len(rows)})" for key,rows in groups.items())
    fat = "Hay anotaciones aportadas por separado." if result.get("fat") else "Infiltración grasa sin evaluar."
    estimates = [f["fat_infiltration"] for f in muscles if f.get("fat_infiltration")]
    if estimates:
        valid = [e for e in estimates if e["grade"] is not None]
        dist = " · ".join(f"G{i} ({sum(e['grade']==i for e in valid)})" for i in range(5))
        fat = (f"<br><b>Infiltración estimada en T1 · Mercuri modificado</b> · {len(valid)} de {len(estimates)} "
               f"detecciones evaluables. {sum(bool(e.get('sensitivity')) for e in valid)} requieren revisar la estabilidad. {dist}.<br>Grado global por músculo y lado. La señal brillante es una aproximación, "
               "no una fracción grasa cuantitativa. Seleccione Señal T1 para revisar el corte representativo.")
    return f"""<section class="md-evidence md-report">
    <h2>Informe de RM muscular · {src}</h2>
    <p><b>Conclusión diagnóstica pendiente.</b> El modelo localiza y delimita músculos.
    No permite identificar ni descartar una enfermedad concreta. {fat}
    Una identificación segura no demuestra que el músculo esté preservado.</p>
    <p>{n} cortes · {len(muscles)} detecciones por músculo y lado · {gaps} saltos de adquisición.</p>
    <p>{counts}</p>
    <p>Abra un grupo y seleccione un corte para contrastar la máscara con la RM original.
    Revise primero los límites dudosos y las interrupciones. Las cifras describen la segmentación, no la probabilidad de enfermedad.</p>
    {body}
    <details><summary>Control de trazabilidad</summary>
    <p>{total} enlaces · {omitted} filas omitidas · {extra} filas adicionales · {invalid} errores de destino o máximo.
    Comprobación interna frente a las mediciones. La precisión anatómica requiere revisión independiente.</p></details>
    </section>"""
