"""Scale-selection rules on REAL series, without a manual reference. Aggregate metrics only.

One run = one rule (so rules can run in parallel on different GPUs):
    python tools/compare_scale_rules.py CASES --rule argmax
    python tools/compare_scale_rules.py CASES --rule plateau --p 0.9

Per series it reports:
  * TotalSegmentator Dice, symmetric: TS is run at THIS rule's scale (both models see the same
    magnification), and also at a fixed common scale (the argmax scale) for reference.
  * confidence / ensemble agreement (self-consistency; tends to drop when magnifying more)
  * anatomical plausibility, independent of the model's confidence:
      fragments      mean connected components per muscle per slice (1 = coherent; higher = broken)
      outside_body   share of labelled voxels outside the body mask (spurious labels)
      symmetry       mean contralateral volume ratio (bilateral muscles; NMD patterns are mostly symmetric)
      gaps           mean slice gaps inside a muscle's extent
  * muscles found / identified / expected-not-found.
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from muscledecode.io_dicom import find_series, read_series  # noqa: E402
from muscledecode.pipeline import analyse_volume  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter, totalseg_crosscheck  # noqa: E402
from muscledecode import analysis  # noqa: E402

KEYS = ["muscles_found", "identified", "doubtful", "expected_not_found", "mean_confidence",
        "mean_tta_agreement", "side_check_pass_rate"]


def plausibility(vol, seg_res, findings):
    lab = seg_res["labels"]
    thr = 0.5 * threshold_otsu(vol.data[vol.data > 0])
    body = np.stack([ndimage.binary_fill_holes(ndimage.binary_closing(x > thr, iterations=3)) for x in vol.data])
    fg = lab > 0
    frags = []
    for f in findings:
        if f["is_bone"]:
            continue
        for k in f["slices"]:
            _, n = ndimage.label(lab[k] == f["label"])
            frags.append(n)
    sym = [f["contralateral_volume_ratio"] for f in findings if not f["is_bone"] and f["contralateral_volume_ratio"]]
    return {"fragments": round(float(np.mean(frags)), 3) if frags else None,
            "outside_body": round(float((fg & ~body).sum() / max(1, fg.sum())), 4),
            "symmetry": round(float(np.mean(sym)), 3) if sym else None,
            "gaps": round(float(np.mean([f["slice_gaps"] for f in findings if not f["is_bone"]])), 3) if findings else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--rule", default="argmax", choices=["argmax", "plateau"])
    ap.add_argument("--p", type=float, default=0.85)
    ap.add_argument("--no-totalseg", action="store_true")
    a = ap.parse_args()
    seg = MuscleMapSegmenter()
    seg.SCALE_RULE, seg.PLATEAU_P = a.rule, a.p
    tag = a.rule if a.rule == "argmax" else f"plateau_{a.p}"
    for s in find_series(a.cases):
        v = read_series(s)
        name = os.path.relpath(s, a.cases).replace("\\", "/")
        sc, _ = seg.choose_scale(v)
        ref_sc, _ = seg.choose_scale(v, rule="argmax")
        ts_own = ts_ref = None
        if not a.no_totalseg:
            ts_own = totalseg_crosscheck(v, scale=sc)
            ts_ref = ts_own if ref_sc == sc else totalseg_crosscheck(v, scale=ref_sc)
        r = analyse_volume(v, seg, use_totalseg=False, ts_result=ts_own)
        ts_ref_dice = None
        if ts_ref is not None:
            agr = analysis.totalseg_agreement(r["seg"]["labels"], ts_ref, seg.table)
            ts_ref_dice = round(float(np.mean([x["dice"] for x in agr])), 3) if agr else None
        row = {"rule": tag, "series": name, "scale": r["seg"]["scales"][1], "argmax_scale": ref_sc,
               **{k: r["summary"][k] for k in KEYS},
               "ts_dice_own_scale": r["summary"]["totalseg_mean_dice"], "ts_dice_argmax_scale": ts_ref_dice,
               **plausibility(v, r["seg"], r["findings"])}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del r, v


if __name__ == "__main__":
    main()
