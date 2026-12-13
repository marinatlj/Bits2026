"""Fatty-infiltration grading on conventional axial T1 (estimated Mercuri grade per muscle).

Built on Marc's grading branch (marc-explainability) and re-validated (see README):
  * measured: share of the muscle's INTERIOR volume whose T1 signal looks like fat (Mercuri's
    definition: 0 normal, 1 < 30 %, 2 30-60 %, 3 > 60 %, 4 complete; 0 up to 5 %, measured
    noise floor in a healthy adult 1.9 %)
  * per slice: lean L = 20th percentile of the muscle voxels, fat F = 80th percentile of the
    subcutaneous rim; fatty if I >= L + 0.5 (F - L); range with 0.4 / 0.6
  * chosen because it is the only configuration on top of both checks: literature-pattern
    concordance on the real cases (tools/grading_patterns.py, 0.94) and Dixon-PDFF reference
    on public data (tools/grading_bench.py, +-1 grade 98 %, weighted kappa 0.84 end-to-end),
    and it does not collapse in diffuse disease as the original 35th-percentile reference did
  * 'dudoso' contours are graded but flagged as orientative; 'no evaluable' ones are not
  * the series is graded only if it is spin-echo T1 (inversion recovery is refused: magnitude IR does
    not order tissues by fat) and subcutaneous fat is clearly brighter than muscle in the image
"""
from __future__ import annotations

import re
from collections import defaultdict

import numpy as np
from scipy import ndimage

from . import fatquant as fq
from .analysis import CONF_OK, TTA_OK
from .io_dicom import Volume

SCALE = "Mercuri estimado en T1 (% del volumen muscular con señal de grasa)"
GRADE_NAMES = ("relativamente conservado", "leve", "moderado", "intenso", "casi completo")
PRESERVED_MAX_PCT = 5.0
LEAN_PERCENTILE = 20           # lean reference: darker (residual healthy) muscle tissue of the slice
CUT, CUT_RANGE = 0.5, (0.4, 0.6)
USE_INTERIOR = True
ONLY_IDENTIFIED = False        # also grade 'dudoso' contours (flagged as orientative): better pattern concordance
LOCAL_MM = 0                   # >0: lean/fat references from muscle and subcutaneous fat within this distance
                               # of the muscle (compensates coil-sensitivity / bias-field gradients)
MIN_SLICE_COVERAGE = 0.70      # graded voxels / voxels of the muscle in its slices
MIN_SLICES = 2
MIN_FAT_MUSCLE_RATIO = 1.3     # subcutaneous fat must be clearly brighter than muscle (T1 without fat-sat)


def grade_of(pct: float) -> int:
    if pct <= PRESERVED_MAX_PCT:
        return 0
    if pct < 30:
        return 1
    if pct <= 60:
        return 2
    if pct < 95:
        return 3
    return 4


def grade_label(g: int | None) -> str:
    return "no evaluable" if g is None else f"{g} · {GRADE_NAMES[g]}"


def interior(mask):
    """Muscle interior (1-pixel erosion) unless too thin; border voxels mix with fascia/perimuscular fat."""
    core = ndimage.binary_erosion(mask)
    return core if core.sum() >= max(10, 0.3 * mask.sum()) else mask


def grade_findings(vol: Volume, seg: dict, findings: list[dict], missing: list[dict], table=None) -> dict:
    """Attach finding['fat'] to every muscle (in memory) and return a series-level summary."""
    labels, conf, agree = seg["labels"], seg["confidence"], seg["tta_agree"]
    spacing_yx = (float(vol.spacing[1]), float(vol.spacing[0]))
    eligible = {}
    for f in findings:
        if f["is_bone"]:
            continue
        reason = None
        if f["status"] == "no evaluable" or (ONLY_IDENTIFIED and f["status"] != "identificado"):
            reason = "contorno muscular no fiable (" + f["status"] + ")"
        elif len(f["slices"]) < MIN_SLICE_COVERAGE * (f["slices"][-1] - f["slices"][0] + 1):
            reason = "el contorno tiene demasiados cortes intermedios sin segmentar"
        f["fat"] = _unassessable(reason)
        if reason is None:
            eligible[f["label"]] = f
    for m in missing:
        m["fat"] = _unassessable("músculo no detectado")

    # inversion recovery (TIRM/STIR...): magnitude images do not order tissues by fat content
    # (partially fatty muscle can pass through the null and look dark), so the T1 rule does not apply
    name = " ".join(str(vol.meta.get(k, "")) for k in ("series_description", "protocol_name")).lower()
    if "IR" in vol.meta.get("scanning_sequence", []) or re.search(r"\b(tirm|stir|psir)\b", name):
        why = ("secuencia de inversión-recuperación (" + (vol.meta.get("series_description") or "IR") + "): "
               "la intensidad no aumenta de forma fiable con la grasa, se necesita un T1 espín-eco sin supresión grasa")
        for f in eligible.values():
            f["fat"] = _unassessable(why)
        return {"scale": SCALE, "fat_muscle_ratio": None, "series_gradable": False, "reason": why}

    # per-slice calibration with the reliable voxels of the graded muscles
    calib, ratios, local_src = {}, [], {}
    by_slice = defaultdict(list)
    for lab_v, f in eligible.items():
        for k in f["slices"]:
            by_slice[k].append(lab_v)
    for k, vals in by_slice.items():
        pool = np.isin(labels[k], vals) & (conf[k] >= CONF_OK) & (agree[k].astype(np.float32) >= TTA_OK)
        ref = fq.references(vol.data[k], labels[k], pool, spacing_yx, lean=f"pct{LEAN_PERCENTILE}", fat_pct=80)
        if ref is not None:
            L, F, rim = ref
            calib[k] = (L, F)
            if LOCAL_MM:
                local_src[k] = (pool, rim)
            ratios.append(F / max(L, 1e-6))
    contrast = float(np.median(ratios)) if ratios else None
    if contrast is None or contrast < MIN_FAT_MUSCLE_RATIO:
        measured = "" if contrast is None else f" (cociente grasa/músculo {contrast:.2f})"
        why = ("la grasa subcutánea no es claramente más brillante que el músculo" + measured +
               ": la serie no parece un T1 sin supresión grasa, o no tiene contraste suficiente para graduar")
        for f in eligible.values():
            f["fat"] = _unassessable(why)
        return {"scale": SCALE, "fat_muscle_ratio": contrast, "series_gradable": False, "reason": why}

    for lab_v, f in eligible.items():
        rows, expected = [], 0
        for k in f["slices"]:
            mask = labels[k] == lab_v
            expected += int(mask.sum())
            if k not in calib or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
                continue  # no calibration, or the muscle is cut by the field of view
            if ONLY_IDENTIFIED and (conf[k][mask].mean() < CONF_OK or agree[k][mask].astype(np.float32).mean() < TTA_OK):
                continue  # an uncertain piece must not set the grade
            L, F = calib[k]
            if LOCAL_MM and k in local_src:
                L, F = _local_refs(vol.data[k], mask, *local_src[k], spacing_yx, L, F)
            vals = vol.data[k][interior(mask) if USE_INTERIOR else mask]
            vals = vals[np.isfinite(vals)]
            if vals.size < 10:
                continue
            cuts = (CUT_RANGE[0], CUT, CUT_RANGE[1])
            counts = {c: int((vals >= L + c * (F - L)).sum()) for c in cuts}
            rows.append({"slice": int(k), "n": int(vals.size), "fatty": counts[CUT],
                         "pct": 100.0 * counts[CUT] / vals.size, "lo": counts[CUT_RANGE[1]], "hi": counts[CUT_RANGE[0]],
                         "threshold": float(L + CUT * (F - L)), "lean": float(L), "fat_ref": float(F)})
        f["fat"] = _estimate(rows, expected)
        if f["status"] != "identificado" and f["fat"]["grade"] is not None:
            f["fat"]["flags"].insert(0, "grado orientativo: contorno dudoso (" + "; ".join(f["reasons"][:1]) + ")")
    warning = None
    if re.search(r"\b(spair|spir|fatsat|fat[ _-]?sat|dixon|t2)\b", name):
        warning = (f"el nombre de la serie ('{vol.meta.get('series_description', '')}') sugiere supresión grasa o "
                   f"no-T1; en la imagen la grasa sí es más brillante que el músculo (cociente {contrast:.2f}), "
                   "así que se gradúa, pero conviene confirmarlo con el radiólogo")
    return {"scale": SCALE, "fat_muscle_ratio": round(contrast, 2), "series_gradable": True, "reason": None,
            "warning": warning,
            "method": f"en cada corte, músculo sano = percentil {LEAN_PERCENTILE} del músculo y grasa = grasa subcutánea; "
                      f"un vóxel es graso si supera el {int(CUT * 100)} % del camino músculo→grasa; interior del músculo; "
                      f"grado 0 ≤ {PRESERVED_MAX_PCT:.0f} %, 1 < 30 %, 2 ≤ 60 %, 3 < 95 %, 4 ≥ 95 %"}


def _local_refs(image, mask, pool, rim, spacing_yx, L, F, min_px=60):
    """Lean/fat references from tissue near the muscle; fall back to the slice values if too few pixels."""
    near = ndimage.distance_transform_edt(~mask, sampling=spacing_yx) <= LOCAL_MM
    lv, fv = image[near & pool], image[near & rim]
    Ll = float(np.percentile(lv, LEAN_PERCENTILE)) if lv.size >= min_px else L
    Fl = float(np.percentile(fv, 80)) if fv.size >= min_px else F
    return (Ll, Fl) if Fl - Ll > 0.5 * (F - L) else (L, F)


def _estimate(rows, expected):
    n = sum(r["n"] for r in rows)
    if len(rows) < MIN_SLICES or n < MIN_SLICE_COVERAGE * max(1, expected) * 0.5:
        return _unassessable(f"cortes útiles insuficientes ({len(rows)} cortes, "
                             f"{100 * n / max(1, expected):.0f} % del músculo medible)")
    pct = 100.0 * sum(r["fatty"] for r in rows) / n
    lo = 100.0 * sum(r["lo"] for r in rows) / n
    hi = 100.0 * sum(r["hi"] for r in rows) / n
    g, g_lo, g_hi = grade_of(pct), grade_of(lo), grade_of(hi)
    flags = []
    if g_lo != g_hi:
        flags.append(f"el grado varía entre {g_lo} y {g_hi} según el punto de corte")
    fatty = sum(r["fatty"] for r in rows)
    influential = [r["slice"] for r in rows if n > r["n"] and grade_of(100 * (fatty - r["fatty"]) / (n - r["n"])) != g]
    if influential:
        flags.append("el grado depende de " + ("un corte" if len(influential) == 1 else f"{len(influential)} cortes")
                     + f" ({', '.join(map(str, influential[:4]))})")
    best = max(rows, key=lambda r: (-abs(r["pct"] - pct), r["n"]))
    return {"grade": g, "grade_name": grade_label(g), "pct": round(pct, 1), "pct_range": (round(lo, 1), round(hi, 1)),
            "grade_range": (g_lo, g_hi), "evidence_slice": best["slice"], "evidence": rows, "n_slices": len(rows),
            "coverage": round(n / max(1, expected), 2), "flags": flags, "influential": influential, "reason": None}


def _unassessable(reason):
    return {"grade": None, "grade_name": grade_label(None), "pct": None, "pct_range": None, "grade_range": None,
            "evidence_slice": None, "evidence": [], "n_slices": 0, "coverage": None,
            "flags": [], "reason": reason}
