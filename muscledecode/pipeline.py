"""End-to-end analysis of one series, entirely in memory."""
from __future__ import annotations

import time

import numpy as np

from . import analysis, grading
from .io_dicom import Volume, read_series
from .segment import MuscleMapSegmenter, totalseg_crosscheck


def analyse_volume(vol: Volume, seg_model: MuscleMapSegmenter, use_totalseg: bool = True,
                   tta: bool = True, progress=None, ts_result=None, *, pdff: np.ndarray | None = None,
                   reference_labels: np.ndarray | None = None) -> dict:
    table = seg_model.table
    manual = reference_labels is not None
    t0 = time.perf_counter()
    if manual:
        if reference_labels.shape != vol.data.shape:
            raise ValueError("La máscara revisada debe usar la misma cuadrícula que la T1")
        if not np.issubdtype(reference_labels.dtype, np.integer):
            raise ValueError("La máscara revisada debe contener etiquetas enteras")
        present = set(np.unique(reference_labels)) - {0}
        if not present <= set(table.values) or not any(not table.is_bone(v) for v in present):
            raise ValueError("La máscara revisada debe usar etiquetas MuscleMap e incluir algún músculo")
        seg = {"labels": reference_labels, "confidence": None, "tta_agree": None}
    else:
        seg = seg_model.segment(vol, tta=tta, progress=progress)
    t1 = time.perf_counter()
    if manual:
        ts = None
    elif ts_result is not None:  # reuse an earlier TotalSegmentator run (e.g. base vs adapter)
        ts = ts_result
    else:
        ts = totalseg_crosscheck(vol, scale=float(seg['scales'][len(seg['scales']) // 2])) if use_totalseg else None
    t2 = time.perf_counter()
    regions = analysis.slice_regions(vol, seg["labels"], table)
    ts_agree = analysis.totalseg_agreement(seg["labels"], ts, table)
    findings = analysis.muscle_findings(vol, seg, table, regions, ts_agree)
    missing = [] if manual else analysis.missing_expected(findings, regions, table)
    grading.grade_findings(vol, seg, findings, missing, pdff=pdff)
    return {
        "volume": vol, "seg": seg, "totalseg": ts, "regions": regions,
        "findings": findings, "missing": missing, "totalseg_agreement": ts_agree,
        "summary": analysis.summarize(findings, missing, regions, ts_agree),
        "provenance": {
            "segmentation_model": ("máscara revisada" if manual else
                                   f"MuscleMap whole-body {seg_model.model_file} v{seg_model.version} (MIT)"),
            "cross_check": "TotalSegmentator total_mr (Apache-2.0)" if ts else "none",
            "tta": "—" if manual else "escalas " + str(seg["scales"]) + (" + espejo izquierda/derecha" if tta else ""),
            "reference_labels": manual,
            "fat_grading": grading.SCALE,
            "dixon_pdff": pdff is not None,
            "device": "CPU" if manual else str(seg_model.device),
            "seconds": {"musclemap": round(t1 - t0, 1), "totalseg": round(t2 - t1, 1)},
            "thresholds": {"min_area_mm2": analysis.MIN_AREA_MM2, "conf_ok": analysis.CONF_OK,
                           "tta_ok": analysis.TTA_OK, "fov_edge_frac": analysis.BORDER_FRAC},
        },
    }


def analyse_series(path: str, seg_model: MuscleMapSegmenter, **kw) -> dict:
    return analyse_volume(read_series(path), seg_model, **kw)
