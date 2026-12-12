"""Transparent post-processing: slice regions, per-muscle findings, quality checks and the
grid explanation layer. Every finding keeps a pointer to the slices that support it."""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from .io_dicom import Volume
from .labels import EXPECTED, REGION_ES, TS_TO_MM, LabelTable

# Thresholds (documented so a reviewer can see why a status was assigned)
MIN_AREA_MM2 = 20.0         # below this a label on a slice is treated as noise
REGION_MIN_MM2 = 150.0      # muscle area needed to call a slice region
CONF_OK, TTA_OK = 0.60, 0.80
BORDER_FRAC = 0.25          # fraction of a muscle's pixels on the FOV edge -> cut by FOV


def _pixel_area(vol: Volume) -> float:
    return float(vol.spacing[0] * vol.spacing[1])


def slice_regions(vol: Volume, labels: np.ndarray, table: LabelTable) -> list[dict]:
    """Region of each slice = config region with the largest muscle area (bones excluded).
    A slice with both thigh and leg muscles is reported as knee."""
    px = _pixel_area(vol)
    out = []
    body = vol.data > np.percentile(vol.data, 60)
    for k in range(labels.shape[0]):
        vals, cnt = np.unique(labels[k], return_counts=True)
        score = defaultdict(float)
        for v, c in zip(vals, cnt):
            if v == 0 or table.is_bone(int(v)):
                continue
            score[table.region(int(v))] += c * px
        reg = "unknown"
        if score:
            best = max(score, key=score.get)
            if score[best] >= REGION_MIN_MM2:
                reg = best
                if {"thigh", "leg"} <= {r for r, a in score.items() if a >= REGION_MIN_MM2 * 0.5}:
                    if min(score["thigh"], score["leg"]) > 0.25 * max(score["thigh"], score["leg"]):
                        reg = "knee"
        if reg == "unknown" and body[k].mean() > 0.02:
            reg = "uncovered"  # body present but no modelled muscle (e.g. feet)
        out.append({"slice": k, "z_mm": round(vol.slice_z_mm(k), 1), "region": reg,
                    "region_es": REGION_ES.get(reg, "sin músculos modelados (p. ej. pie)"),
                    "scores_mm2": {r: round(a) for r, a in score.items()}})
    return out


def _dice(a: np.ndarray, b: np.ndarray) -> float | None:
    s = a.sum() + b.sum()
    return None if s == 0 else float(2 * (a & b).sum() / s)


def totalseg_agreement(mm_labels, ts: dict | None, table: LabelTable) -> list[dict]:
    if ts is None:
        return []
    res = []
    inv = {name: i for i, name in ts["classes"].items()}
    for ts_base, anatomies in TS_TO_MM.items():
        for side in ("left", "right", None):
            name = f"{ts_base}_{side}" if side else ts_base
            if name not in inv:
                continue
            tsm = ts["labels"] == inv[name]
            vals = [v for a in anatomies for v in table.values_for(a, side)] if side else \
                   [v for a in anatomies for v in table.values_for(a)]
            mmm = np.isin(mm_labels, vals)
            d = _dice(tsm, mmm)
            if d is not None and (tsm.sum() + mmm.sum()) > 200:
                res.append({"structure": name, "dice": round(d, 3),
                            "voxels_totalseg": int(tsm.sum()), "voxels_musclemap": int(mmm.sum())})
    return res


def muscle_findings(vol: Volume, seg: dict, table: LabelTable, regions: list[dict],
                    ts_agree: list[dict] | None = None) -> list[dict]:
    labels, conf, agree = seg["labels"], seg["confidence"], seg["tta_agree"]
    px = _pixel_area(vol)
    dz = float(abs(vol.spacing[2]))
    Z, Y, X = labels.shape
    edge = np.zeros((Y, X), bool)
    edge[:2, :] = edge[-2:, :] = edge[:, :2] = edge[:, -2:] = True
    ts_by = defaultdict(list)
    for r in ts_agree or []:
        ts_by[r["structure"]].append(r["dice"])
    findings = {}
    present = np.unique(labels)
    for v in present:
        v = int(v)
        if v == 0:
            continue
        m = labels == v
        areas = m.reshape(Z, -1).sum(1) * px
        slices = [int(k) for k in np.nonzero(areas >= MIN_AREA_MM2)[0]]
        if not slices:
            continue
        mc = round(float(conf[m].astype(np.float32).mean()), 3) if conf is not None else None
        ta = round(float(agree[m].mean()), 3) if agree is not None else None
        edge_frac = float(m[:, edge].sum() / max(1, m.sum()))
        # continuity: gaps inside the run of slices where the muscle is present
        gaps = int(sum(1 for a, b in zip(slices, slices[1:]) if b - a > 1))
        world = vol.affine @ np.c_[np.argwhere(m)[:, ::-1], np.ones(m.sum())].T  # i,j,k -> RAS
        cx = float(world[0].mean())
        kbest = int(slices[int(np.argmax(areas[slices]))])
        ys, xs = np.nonzero(labels[kbest] == v)
        findings[v] = {
            "label": v, "anatomy": table.anatomy(v), "side": table.side(v),
            "name_es": table.name_es(v), "model_region": table.region(v),
            "is_bone": table.is_bone(v),
            "slices": slices, "n_slices": len(slices), "best_slice": kbest,
            "best_slice_z_mm": round(vol.slice_z_mm(kbest), 1),
            "bbox_best_slice": [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())],
            "max_area_cm2": round(float(areas.max()) / 100, 2),
            "volume_cm3": round(float(areas.sum()) * dz / 1000, 1),
            "mean_confidence": mc, "tta_agreement": ta,
            "fov_edge_fraction": round(edge_frac, 3), "slice_gaps": gaps,
            "centroid_ras_x_mm": round(cx, 1),
        }
    # symmetry and side sanity
    for v, f in findings.items():
        mv = table.mirror(v)
        f["contralateral_volume_ratio"] = None
        f["side_check"] = None
        if mv != v and mv in findings:
            a, b = f["volume_cm3"], findings[mv]["volume_cm3"]
            f["contralateral_volume_ratio"] = round(min(a, b) / max(a, b), 2) if max(a, b) > 0 else None
            # RAS+: x grows towards the patient's right, so left structures have smaller x
            if f["side"] == "left":
                f["side_check"] = bool(f["centroid_ras_x_mm"] < findings[mv]["centroid_ras_x_mm"])
            else:
                f["side_check"] = bool(f["centroid_ras_x_mm"] > findings[mv]["centroid_ras_x_mm"])
        # TotalSegmentator agreement for shared structures
        tsd = []
        for ts_base, anatomies in TS_TO_MM.items():
            if f["anatomy"] in anatomies:
                tsd += ts_by.get(f"{ts_base}_{f['side']}", []) + ts_by.get(ts_base, [])
        f["totalseg_dice"] = round(float(np.mean(tsd)), 3) if tsd else None
        f["status"], f["reasons"] = _status(f)
    return sorted(findings.values(), key=lambda f: (f["is_bone"], f["model_region"], f["anatomy"], f["side"]))


def _status(f: dict):
    reasons = []
    if f["mean_confidence"] is not None and f["mean_confidence"] < CONF_OK:
        reasons.append(f"confianza media {f['mean_confidence']:.2f} < {CONF_OK}")
    if f["tta_agreement"] is not None and f["tta_agreement"] < TTA_OK:
        reasons.append(f"acuerdo entre variantes del ensemble (escalas y espejo) {f['tta_agreement']:.2f} < {TTA_OK}")
    if f["side_check"] is False:
        reasons.append("lateralidad incoherente con su contralateral")
    if f["totalseg_dice"] is not None and f["totalseg_dice"] < 0.3:
        reasons.append(f"discrepancia con TotalSegmentator (Dice {f['totalseg_dice']:.2f})")
    if f["fov_edge_fraction"] > BORDER_FRAC:
        return "no evaluable", reasons + ["cortado por el borde del campo de visión"]
    if not reasons:
        if f["mean_confidence"] is None:
            return "identificado", ["contorno tomado de la máscara revisada"]
        return "identificado", ["Los controles disponibles superan los umbrales de identificación"]
    return "dudoso", reasons


def missing_expected(findings: list[dict], regions: list[dict], table: LabelTable) -> list[dict]:
    """Muscles expected in a covered region but not found -> 'unable to assess / not detected'."""
    covered = defaultdict(list)
    for r in regions:
        covered[r["region"]].append(r["slice"])
    found = {(f["anatomy"], f["side"]) for f in findings}
    out = []
    for reg, anatomies in EXPECTED.items():
        if len(covered.get(reg, [])) < 2:
            continue
        for a in anatomies:
            for side in ("left", "right"):
                if (a, side) not in found and table.values_for(a, side):
                    out.append({"anatomy": a, "side": side,
                                "name_es": table.name_es(table.values_for(a, side)[0]),
                                "region": reg, "status": "no evaluable",
                                "reasons": [f"esperado en {REGION_ES[reg]} (cortes {covered[reg][0]}–{covered[reg][-1]}) sin detección suficiente"]})
    return out


def grid_cells(labels2d: np.ndarray, conf2d: np.ndarray | None, agree2d: np.ndarray | None, n: int,
               table: LabelTable) -> list[dict]:
    """Explanation layer: for an n x n grid, the dominant label of every non-empty cell."""
    H, W = labels2d.shape
    ys = np.linspace(0, H, n + 1).astype(int)
    xs = np.linspace(0, W, n + 1).astype(int)
    cells = []
    for i in range(n):
        for j in range(n):
            sl = labels2d[ys[i]:ys[i + 1], xs[j]:xs[j + 1]]
            fg = sl > 0
            if fg.sum() == 0:
                continue
            vals, cnt = np.unique(sl[fg], return_counts=True)
            v = int(vals[cnt.argmax()])
            sel = sl == v
            cells.append({"cell": f"{chr(65 + i)}{j + 1}", "row": i, "col": j,
                          "label": v, "name_es": table.name_es(v),
                          "fraction": round(float(sel.mean()), 2),
                          "n_labels": int(len(vals)),
                          "confidence": round(float(conf2d[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][sel].astype(np.float32).mean()), 2)
                          if conf2d is not None else None,
                          "tta_agreement": round(float(agree2d[ys[i]:ys[i + 1], xs[j]:xs[j + 1]][sel].mean()), 2)
                          if agree2d is not None else None})
    return cells


def summarize(findings: list[dict], missing: list[dict], regions: list[dict], ts_agree: list[dict]) -> dict:
    muscles = [f for f in findings if not f["is_bone"]]
    st = defaultdict(int)
    for f in muscles:
        st[f["status"]] += 1
    reg_count = defaultdict(int)
    for r in regions:
        reg_count[r["region"]] += 1
    side_checks = [f["side_check"] for f in findings if f["side_check"] is not None]
    confidences = [f["mean_confidence"] for f in muscles if f["mean_confidence"] is not None]
    agreements = [f["tta_agreement"] for f in muscles if f["tta_agreement"] is not None]
    return {
        "muscles_found": len(muscles),
        "identified": st["identificado"], "doubtful": st["dudoso"], "unassessable": st["no evaluable"],
        "expected_not_found": len(missing),
        "slices_per_region": dict(reg_count),
        "side_check_pass_rate": round(float(np.mean(side_checks)), 3) if side_checks else None,
        "mean_tta_agreement": round(float(np.mean(agreements)), 3) if agreements else None,
        "mean_confidence": round(float(np.mean(confidences)), 3) if confidences else None,
        "totalseg_mean_dice": round(float(np.mean([r["dice"] for r in ts_agree])), 3) if ts_agree else None,
    }
