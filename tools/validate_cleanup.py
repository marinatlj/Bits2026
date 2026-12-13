"""Validate the anatomical clean-up (muscledecode/cleanup.py): same segmentation, before vs after.

    python tools/validate_cleanup.py public public/*.zip     # Dice vs manual masks (adult + synthetic children)
    python tools/validate_cleanup.py cases "/path/casos"     # reference-free indicators on real series
"""
import json
import os
import sys

import numpy as np
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from compare_scale_rules import plausibility  # noqa: E402
from eval_myosegmentum import GROUPS, SIDE, dice, load_subject  # noqa: E402
from muscledecode import analysis  # noqa: E402
from muscledecode.cleanup import clean_labels  # noqa: E402
from muscledecode.io_dicom import Volume, find_series, read_series  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter, totalseg_crosscheck  # noqa: E402
from synthetic_children import childify, simulate_infiltration  # noqa: E402


def group_dice(lab, masks, t):
    return float(np.nanmean([dice(np.isin(lab, [v for an in GROUPS[g] for v in t.values_for(an, SIDE[s])]), ref)
                             for (g, s), ref in masks.items()]))


def public(zips):
    seg = MuscleMapSegmenter()
    t = seg.table
    rows = []
    conds = [("water", 0.0, 1.0), ("fat", 0.0, 1.0), ("water", 0.0, 0.5), ("water", 0.0, 0.4),
             ("inphase", 0.5, 0.5), ("inphase", 0.5, 0.4)]
    for z in zips:
        for subject, st, fat_img, images, masks in load_subject(z):
            body = images["fat"] + images["water"]
            thr = 0.5 * threshold_otsu(body[body > 0])
            dz = float(fat_img.header.get_zooms()[2])
            for contrast, inf, s in conds:
                img = simulate_infiltration(images[contrast], masks, images["fat"], inf, seed=st)
                img, msk = childify(img, masks, s, 1.0, thr, body)
                vol = Volume(img.astype(np.float32), (1.0, 1.0, dz), np.diag([-1.0, -1.0, dz, 1.0]))
                lab = seg.segment(vol, tta=True, scales="auto")["labels"]
                clean, info = clean_labels(lab)
                row = {"subject": subject, "stack": st, "contrast": contrast, "infiltration": inf, "factor": s,
                       "dice_raw": round(group_dice(lab, msk, t), 4), "dice_clean": round(group_dice(clean, msk, t), 4),
                       **info}
                rows.append(row)
                print(json.dumps(row), flush=True)
    print("\nDice medio antes -> después de la limpieza:", file=sys.stderr)
    for c in sorted({(r["contrast"], r["infiltration"], r["factor"]) for r in rows}):
        sel = [r for r in rows if (r["contrast"], r["infiltration"], r["factor"]) == c]
        print(f"  {c}: {np.mean([r['dice_raw'] for r in sel]):.4f} -> {np.mean([r['dice_clean'] for r in sel]):.4f}"
              f"  (vóxeles reasignados {np.mean([r['voxel_fraction'] for r in sel]) * 100:.2f} %)", file=sys.stderr)
    print(f"  TODO: {np.mean([r['dice_raw'] for r in rows]):.4f} -> {np.mean([r['dice_clean'] for r in rows]):.4f}"
          f"  mejor en {sum(r['dice_clean'] > r['dice_raw'] for r in rows)}, peor en "
          f"{sum(r['dice_clean'] < r['dice_raw'] for r in rows)} de {len(rows)}", file=sys.stderr)


def cases(root):
    seg = MuscleMapSegmenter()
    t = seg.table
    for s in find_series(root):
        v = read_series(s)
        r = seg.segment(v, tta=True, scales="auto")
        ts = totalseg_crosscheck(v, scale=r["scales"][1])
        out = {"series": os.path.relpath(s, root).replace("\\", "/")}
        clean, info = clean_labels(r["labels"])
        out.update(info)
        for tag, lab in (("raw", r["labels"]), ("clean", clean)):
            seg_res = {**r, "labels": lab}
            regions = analysis.slice_regions(v, lab, t)
            agr = analysis.totalseg_agreement(lab, ts, t)
            findings = analysis.muscle_findings(v, seg_res, t, regions, agr)
            summ = analysis.summarize(findings, analysis.missing_expected(findings, regions, t), regions, agr)
            out[tag] = {**plausibility(v, seg_res, findings), "ts_dice": summ["totalseg_mean_dice"],
                        "identified": summ["identified"], "expected_not_found": summ["expected_not_found"],
                        "muscles_found": summ["muscles_found"]}
        print(json.dumps(out, ensure_ascii=False), flush=True)
        del r, v


if __name__ == "__main__":
    public(sys.argv[2:]) if sys.argv[1] == "public" else cases(sys.argv[2])
