"""Calibrate the 'identificado / dudoso' thresholds (analysis.CONF_OK, TTA_OK) against manual masks.

Public data only (MyoSegmenTUM adults + 'synthetic children' made from them). For every muscle the
pipeline reports, we record its mean confidence and ensemble agreement (the two numbers the status
rule uses) and how good its contour really is:
  * precision = share of the muscle's voxels inside the manual mask of its compartment
    (QF / HS / gracilis / sartorius, same side) -> valid per muscle, also inside QF/HS groups
  * Dice of the compartment (all its muscles together) vs the manual mask
Then: does agreement 0.70-0.80 really mean a worse contour than >= 0.80?

    python tools/calibrate_status.py public/*.zip --factors 1.0,0.65,0.5,0.4 --contrasts water,inphase
"""
import argparse
import json
import os
import sys

import numpy as np
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_myosegmentum import GROUPS, SIDE, dice, load_subject  # noqa: E402
from synthetic_children import childify  # noqa: E402
from myolens.io_dicom import Volume  # noqa: E402
from myolens.pipeline import analyse_volume  # noqa: E402
from myolens.segment import MuscleMapSegmenter  # noqa: E402

GROUP_OF = {an: g for g, ans in GROUPS.items() for an in ans}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--factors", default="1.0,0.65,0.5,0.4")
    ap.add_argument("--contrasts", default="water,inphase")
    a = ap.parse_args()
    seg = MuscleMapSegmenter()
    t = seg.table
    for z in a.zips:
        for subject, st, fat_img, images, masks in load_subject(z):
            body = images["fat"] + images["water"]
            thr = 0.5 * threshold_otsu(body[body > 0])
            dz = float(fat_img.header.get_zooms()[2])
            for contrast in a.contrasts.split(","):
                if contrast not in images:
                    continue
                for s in [float(x) for x in a.factors.split(",")]:
                    img, msk = childify(images[contrast], masks, s, 1.0, thr, body)
                    vol = Volume(img.astype(np.float32), (1.0, 1.0, dz), np.diag([-1.0, -1.0, dz, 1.0]), meta={})
                    r = analyse_volume(vol, seg, use_totalseg=False, grade=False)
                    lab, agree = r["seg"]["labels"], r["seg"]["tta_agree"]
                    cond = {"subject": subject, "stack": st, "contrast": contrast, "factor": s}
                    for f in r["findings"]:
                        g = GROUP_OF.get(f["anatomy"])
                        side = {"left": "L", "right": "R"}.get(f["side"])
                        if g is None or (g, side) not in msk:
                            continue
                        m = lab == f["label"]
                        prec = float((m & msk[(g, side)]).sum() / max(1, m.sum()))
                        print(json.dumps({**cond, "kind": "muscle", "anatomy": f["anatomy"], "side": side,
                                          "conf": f["mean_confidence"], "agree": f["tta_agreement"],
                                          "status": f["status"], "precision": round(prec, 3),
                                          "vox": int(m.sum())}), flush=True)
                    for (g, side), ref in sorted(msk.items()):
                        vals = [v for an in GROUPS[g] for v in t.values_for(an, SIDE[side])]
                        m = np.isin(lab, vals)
                        print(json.dumps({**cond, "kind": "group", "group": g, "side": side,
                                          "agree": round(float(agree[m].astype(np.float32).mean()), 3) if m.any() else None,
                                          "dice": round(dice(m, ref), 3)}), flush=True)


if __name__ == "__main__":
    main()
