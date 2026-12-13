"""End-to-end analysis of one series, entirely in memory."""
from __future__ import annotations

import time

from . import analysis, grading
from .cleanup import clean_labels
from .io_dicom import Volume, read_series
from .segment import MuscleMapSegmenter, totalseg_crosscheck


def analyse_volume(vol: Volume, seg_model: MuscleMapSegmenter, use_totalseg: bool = True,
                   tta: bool = True, progress=None, ts_result=None, clean: bool = True,
                   grade: bool = True) -> dict:
    t0 = time.perf_counter()
    seg = seg_model.segment(vol, tta=tta, progress=progress)
    cleanup_info = None
    if clean:  # anatomical clean-up: one continuous piece per muscle and slice
        seg["labels_raw"] = seg["labels"]
        seg["labels"], cleanup_info = clean_labels(seg["labels"])
    t1 = time.perf_counter()
    if ts_result is not None:  # reuse an earlier TotalSegmentator run (e.g. base vs adapter)
        ts = ts_result
    else:
        ts = totalseg_crosscheck(vol, scale=float(seg['scales'][len(seg['scales']) // 2])) if use_totalseg else None
    t2 = time.perf_counter()
    table = seg_model.table
    regions = analysis.slice_regions(vol, seg["labels"], table)
    ts_agree = analysis.totalseg_agreement(seg["labels"], ts, table)
    findings = analysis.muscle_findings(vol, seg, table, regions, ts_agree)
    missing = analysis.missing_expected(findings, regions, table)
    t3 = time.perf_counter()
    fat_summary = grading.grade_findings(vol, seg, findings, missing, table) if grade else None
    t4 = time.perf_counter()
    return {
        "volume": vol, "seg": seg, "totalseg": ts, "regions": regions,
        "findings": findings, "missing": missing, "totalseg_agreement": ts_agree, "fat_summary": fat_summary,
        "summary": analysis.summarize(findings, missing, regions, ts_agree),
        "provenance": {
            "segmentation_model": f"MuscleMap whole-body {seg_model.model_file} v{seg_model.version} (MIT)",
            "cross_check": "TotalSegmentator total_mr (Apache-2.0)" if ts else "none",
            "tta": "multi-scale " + str(seg.get("scales")) + (" + left/right flip" if tta else ""),
            "scale_rule": seg_model.SCALE_RULE,
            "cleanup": cleanup_info or "off",
            "device": str(seg_model.device),
            "fat_grading": grading.SCALE if grade else "off",
            "seconds": {"musclemap": round(t1 - t0, 1), "totalseg": round(t2 - t1, 1), "grading": round(t4 - t3, 1)},
            "thresholds": {"min_area_mm2": analysis.MIN_AREA_MM2, "conf_ok": analysis.CONF_OK,
                           "tta_ok": analysis.TTA_OK, "fov_edge_frac": analysis.BORDER_FRAC},
        },
    }


def analyse_series(path: str, seg_model: MuscleMapSegmenter, **kw) -> dict:
    return analyse_volume(read_series(path), seg_model, **kw)
