"""Scale-selection study.

For every volume and every candidate magnification it records the cheap, reference-free signals
that a selection rule can use (computed exactly like MuscleMapSegmenter.choose_scale: single
scale, no flip, every 3rd slice) and, when a manual reference exists (synthetic children from
MyoSegmenTUM), the Dice of the full pipeline ensemble at that scale. Any selection rule can then
be scored offline against the best achievable scale.

Signals per candidate scale:
  coverage    fraction of the body mask covered by labels
  confidence  mean max-softmax on labelled voxels
  n_labels    distinct labels found
  stability   agreement of the label map with the next (larger) candidate, on labelled voxels
              (self-consistency across scales, as in S3-TTA: the prediction stops changing once
              the anatomy is shown at the size the model expects)

    python tools/scale_study.py synth public/*.zip --factors 1.0,0.8,0.65,0.5,0.4 > study_synth.jsonl
    python tools/scale_study.py cases "/path/casos" > study_cases.jsonl     # aggregate signals only
"""
import argparse
import json
import os
import sys

import numpy as np
from scipy import ndimage
from skimage.filters import threshold_otsu

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_myosegmentum import GROUPS, SIDE, dice, load_subject  # noqa: E402
from muscledecode.io_dicom import Volume, find_series, read_series  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402
from synthetic_children import childify, simulate_infiltration  # noqa: E402

CANDIDATES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5)


def signals(seg, vol, every=3):
    sub = Volume(data=vol.data[::every], spacing=vol.spacing, affine=vol.affine)
    t = threshold_otsu(sub.data)
    body = np.stack([ndimage.binary_fill_holes(ndimage.binary_closing(x > 0.5 * t, iterations=3)) for x in sub.data])
    rows, labs = [], []
    for sc in CANDIDATES:
        r = seg.segment(sub, tta=False, scales=(sc,))
        lab = r["labels"]
        fg = lab > 0
        rows.append({"scale": sc, "coverage": float((fg & body).sum() / max(1, body.sum())),
                     "confidence": float(r["confidence"][fg].astype(np.float32).mean()) if fg.any() else 0.0,
                     "n_labels": int(len(np.unique(lab)) - 1)})
        labs.append(lab)
    for i in range(len(CANDIDATES)):
        j = min(i + 1, len(CANDIDATES) - 1) if i < len(CANDIDATES) - 1 else i - 1
        u = (labs[i] > 0) | (labs[j] > 0)
        rows[i]["stability"] = float((labs[i] == labs[j])[u].mean()) if u.any() else 0.0
    return rows


def synth(a):
    seg = MuscleMapSegmenter()
    t = seg.table
    factors = [float(x) for x in a.factors.split(",")]
    for z in a.zips:
        for subject, st, fat_img, images, masks in load_subject(z):
            body = images["fat"] + images["water"]
            thr = 0.5 * threshold_otsu(body[body > 0])
            dz = float(fat_img.header.get_zooms()[2])
            base = simulate_infiltration(images[a.contrast], masks, images["fat"], a.infiltration, seed=st)
            for s in factors:
                img, msk = childify(base, masks, s, 1.0, thr, body)
                vol = Volume(img.astype(np.float32), (1.0, 1.0, dz), np.diag([-1.0, -1.0, dz, 1.0]))
                rows = signals(seg, vol)
                for row in rows:
                    sc = row["scale"]
                    lab = seg.segment(vol, tta=True, scales=(round(0.9 * sc, 3), sc, round(1.1 * sc, 3)))["labels"]
                    ds = [dice(np.isin(lab, [v for an in GROUPS[g] for v in t.values_for(an, SIDE[sd])]), ref)
                          for (g, sd), ref in msk.items()]
                    row["dice"] = float(np.nanmean(ds))
                print(json.dumps({"kind": "synth", "subject": subject, "stack": st, "factor": s, "contrast": a.contrast,
                                  "infiltration": a.infiltration, "rows": rows}), flush=True)


def cases(a):
    seg = MuscleMapSegmenter()
    for s in find_series(a.root):
        v = read_series(s)
        case = os.path.relpath(s, a.root).replace("\\", "/")
        print(json.dumps({"kind": "case", "series": case, "rows": signals(seg, v)}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("synth")
    p.add_argument("zips", nargs="+")
    p.add_argument("--factors", default="1.0,0.8,0.65,0.5,0.4")
    p.add_argument("--contrast", default="water", help="water, fat or inphase (water+fat, closest to T1)")
    p.add_argument("--infiltration", type=float, default=0.0, help="share of voxels fat-replaced in random groups")
    c = sub.add_parser("cases")
    c.add_argument("root")
    a = ap.parse_args()
    synth(a) if a.cmd == "synth" else cases(a)


if __name__ == "__main__":
    main()
