"""Synthetic children from adult MRI with manual masks (MyoSegmenTUM) -> pediatric proxy ground truth.

Idea (mentor's suggestion): models and labelled data are adult; derive an adult->child anatomical
transformation from measurements, apply it to labelled adults and measure the pipeline there.

  measure  : thigh cross-section area per leg and subcutaneous-fat share, measured with the SAME
             procedure (our pipeline's labels + body mask) on the children cases and on the adults.
             Prints aggregate numbers only.
  eval     : shrink adult images+masks by factor s (child-sized limb, spacing kept at 1 mm) and
             optionally thin the subcutaneous fat; segment with (a) fixed scale 1.0, (b) our
             automatic scale, (c) oracle scale 1/s; Dice vs the transformed manual masks.

    python tools/synthetic_children.py measure --cases "Muscle Decode/casos" MuscleDecode-*.zip
    python tools/synthetic_children.py eval MuscleDecode-*.zip --factors 1.0,0.75,0.6,0.5 --fat-thin 0.5
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
from scipy import ndimage
from skimage.filters import threshold_otsu
from skimage.morphology import convex_hull_image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_myosegmentum import GROUPS, SIDE, dice, load_subject  # noqa: E402
from muscledecode.io_dicom import Volume, find_series, read_series  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402


# ----------------------------------------------------------------------------- measurements
def body_mask(img2d, thr):
    b = ndimage.binary_fill_holes(ndimage.binary_closing(img2d > thr, iterations=3))
    return ndimage.binary_opening(b, iterations=2)


def leg_stats(img, lab, px_mm2, table):
    """Per-leg (two largest body components) thigh area and subcutaneous-fat share, on slices
    where the femur is present but not the ilium/patella (mid-thigh)."""
    femur = set(table.values_for("femur"))
    excl = set(table.values_for("ilium")) | set(table.values_for("patella")) | set(table.values_for("tibia"))
    thr = 0.5 * threshold_otsu(img[img > 0]) if (img > 0).any() else 0
    areas, fat = [], []
    for k in range(img.shape[0]):
        vals = set(np.unique(lab[k]).tolist())
        if not (vals & femur) or (vals & excl):
            continue
        b = body_mask(img[k], thr)
        cc, n = ndimage.label(b)
        if n == 0:
            continue
        sizes = np.bincount(cc.ravel())[1:]
        for c in np.argsort(sizes)[::-1][:2] + 1:
            leg = cc == c
            mus = (lab[k] > 0) & leg
            if mus.sum() < 0.1 * leg.sum():
                continue
            hull = convex_hull_image(mus) & leg
            areas.append(leg.sum() * px_mm2 / 100.0)          # cm2
            fat.append(1 - hull.sum() / leg.sum())            # share outside the muscle hull
    return areas, fat


def measure(a):
    seg = MuscleMapSegmenter()
    t = seg.table
    out = {"children": {}, "adults": {}}
    for s in find_series(a.cases):
        v = read_series(s)
        r = seg.segment(v, tta=False, scales="auto")
        ar, ft = leg_stats(v.data, r["labels"], v.spacing[0] * v.spacing[1], t)
        if ar:
            case = os.path.relpath(s, a.cases).replace("\\", "/").split("/")[0]
            out["children"].setdefault(case, {"area": [], "fat": [], "age": v.meta.get("age")})
            out["children"][case]["area"] += ar
            out["children"][case]["fat"] += ft
    for z in a.zips:
        for subject, st, fat_img, images, masks in load_subject(z):
            v = Volume(images["water"], fat_img.header.get_zooms()[:3], fat_img.affine)
            r = seg.segment(v, tta=False, scales="auto")
            ar, ft = leg_stats(images["fat"] + images["water"], r["labels"], 1.0, t)
            out["adults"].setdefault(subject, {"area": [], "fat": []})
            out["adults"][subject]["area"] += ar
            out["adults"][subject]["fat"] += ft
    summary = {}
    for grp in ("children", "adults"):
        for name, d in out[grp].items():
            summary[f"{grp}:{name}"] = {"age": d.get("age"), "n_leg_slices": len(d["area"]),
                                        "thigh_area_cm2_median": round(float(np.median(d["area"])), 1),
                                        "subcut_fat_share_median": round(float(np.median(d["fat"])), 3)}
    adult_area = np.median([v["thigh_area_cm2_median"] for k, v in summary.items() if k.startswith("adults")])
    adult_fat = np.median([v["subcut_fat_share_median"] for k, v in summary.items() if k.startswith("adults")])
    for k, v in summary.items():
        if k.startswith("children"):
            v["linear_factor_vs_adult"] = round(float(np.sqrt(v["thigh_area_cm2_median"] / adult_area)), 3)
            v["fat_ratio_vs_adult"] = round(float(v["subcut_fat_share_median"] / adult_fat), 3)
        print(k, json.dumps(v))


# ----------------------------------------------------------------------------- transformation
def thin_fat(img, side_masks, keep, thr, body_img=None):
    """Thin subcutaneous fat to `keep` x its thickness. For each side, the fat layer is what lies
    outside the convex hull of that side's labelled muscles; its typical thickness T is taken as
    2 x the median distance to the hull. Body pixels farther than keep*T become background, so
    the skin line moves inward (children have less subcutaneous fat)."""
    out = img.copy()
    body_img = img if body_img is None else body_img  # fat is dark on water images: use fat+water
    for k in range(img.shape[0]):
        body = body_mask(body_img[k], thr)
        hulls = [convex_hull_image(m[k]) for m in side_masks if m[k].sum() >= 50]
        if not hulls:
            continue
        d = np.min([ndimage.distance_transform_edt(~h) for h in hulls], axis=0)
        outside = body & (d > 0)
        if outside.sum() < 50:
            continue
        T = 2 * float(np.median(d[outside]))
        out[k][body & (d > keep * T)] = 0
    return out


def simulate_infiltration(img, masks, fat_img, level, seed=0):
    """Fatty replacement like in the patients' diseases: in a random half of the labelled groups
    (per side) a patchy share `level` of the voxels takes the intensity that fat has in this
    contrast (bright on T1-like/fat images, dark on water images). Masks are unchanged: the
    muscle is still there and should still be found."""
    if level <= 0:
        return img
    rng = np.random.default_rng(seed)
    fat_thr = threshold_otsu(fat_img[fat_img > 0])
    fat_val = float(np.median(img[fat_img > fat_thr]))
    out = img.copy()
    keys = sorted(masks)
    chosen = [k for k in keys if rng.random() < 0.5] or keys[:1]
    for k in chosen:
        m = masks[k]
        patch = ndimage.gaussian_filter(rng.random(img.shape).astype(np.float32), sigma=(0, 2, 2))
        sel = m & (patch > np.quantile(patch[m], 1 - level)) if m.any() else m
        out[sel] = 0.3 * out[sel] + 0.7 * fat_val
    return out


def childify(img, masks, s, fat_keep, thr, body_img=None):
    """Shrink in-plane by factor s (pixel spacing stays 1 mm, so anatomy gets smaller in mm)."""
    sides = []
    for side in ("L", "R"):
        sm = np.zeros(img.shape, bool)
        for (g, sd), m in masks.items():
            if sd == side:
                sm |= m
        sides.append(sm)
    if fat_keep < 1:
        img = thin_fat(img, sides, fat_keep, thr, body_img)
    if s == 1.0:
        return img, masks
    Z, H, W = img.shape
    size = (max(16, int(round(H * s))), max(16, int(round(W * s))))
    x = torch.from_numpy(img)[:, None]
    img2 = F.interpolate(x, size=size, mode="area")[:, 0].numpy()
    m2 = {}
    for key, m in masks.items():
        mm = F.interpolate(torch.from_numpy(m.astype(np.float32))[:, None], size=size, mode="area")[:, 0]
        m2[key] = (mm > 0.5).numpy()
    return img2, m2


def evaluate(a):
    seg = MuscleMapSegmenter()
    t = seg.table
    factors = [float(x) for x in a.factors.split(",")]
    rows = []
    for z in a.zips:
        for subject, st, fat_img, images, masks in load_subject(z):
            img0 = images[a.contrast]
            body = images["fat"] + images["water"]
            thr = 0.5 * threshold_otsu(body[body > 0])
            for s in factors:
                fk = a.fat_thin if s < 1 else 1.0
                img, msk = childify(img0, masks, s, fk, thr, body)
                vol = Volume(img.astype(np.float32), (1.0, 1.0, float(fat_img.header.get_zooms()[2])),
                             np.diag([-1.0, -1.0, float(fat_img.header.get_zooms()[2]), 1.0]))
                for mode, scales in (("fixed_1.0", (1.0,)), ("auto", "auto"), ("oracle", (round(1 / s, 3),))):
                    r = seg.segment(vol, tta=True, scales=scales)
                    lab = r["labels"]
                    res = {"subject": subject, "stack": st, "factor": s, "fat_keep": fk, "mode": mode,
                           "scale": r["scales"][len(r["scales"]) // 2]}
                    ds = []
                    for (grp, side), ref in sorted(msk.items()):
                        vals = [v for an in GROUPS[grp] for v in t.values_for(an, SIDE[side])]
                        d = dice(np.isin(lab, vals), ref)
                        res[f"{grp}_{side}"] = round(d, 3)
                        ds.append(d)
                    res["mean"] = round(float(np.nanmean(ds)), 3)
                    rows.append(res)
                    print(json.dumps(res), flush=True)
                    if a.render and st == 1 and subject.startswith("P001") and mode != "oracle":
                        render(a.render, f"s{s}_{mode}", img, lab, msk, t)
    print("\nDice medio (4 grupos x 2 lados) por factor de 'niño sintético':")
    print(f"{'factor':>7} {'grasa':>6} {'fija 1.0':>9} {'auto':>9} {'oráculo':>9} {'escala auto media':>18}")
    for s in factors:
        sel = [r for r in rows if r["factor"] == s]
        m = {mode: np.mean([r["mean"] for r in sel if r["mode"] == mode]) for mode in ("fixed_1.0", "auto", "oracle")}
        sc = np.mean([r["scale"] for r in sel if r["mode"] == "auto"])
        print(f"{s:>7} {sel[0]['fat_keep']:>6} {m['fixed_1.0']:>9.3f} {m['auto']:>9.3f} {m['oracle']:>9.3f} {sc:>18.2f}"
              f"   (1/s = {1 / s:.2f})")


def render(folder, name, img, lab, masks, t):
    import base64
    from muscledecode.render import render_slice
    os.makedirs(folder, exist_ok=True)
    k = img.shape[0] // 2
    code = {"QF": "vastus lateralis", "HS": "semitendinosus", "GR": "gracilis", "SA": "sartorius"}
    ref = np.zeros(img.shape[1:], np.int32)
    grp = np.zeros_like(ref)
    for (g, s), m in masks.items():
        ref[m[k]] = t.values_for(code[g], SIDE[s])[0]
    for g, names in GROUPS.items():
        for side in ("left", "right"):
            grp[np.isin(lab[k], [v for an in names for v in t.values_for(an, side)])] = t.values_for(code[g], side)[0]
    for tag, L in (("pred", grp), ("ref", ref)):
        uri = render_slice(img[k], L, t, scale=2)
        open(os.path.join(folder, f"{name}_{tag}.png"), "wb").write(base64.b64decode(uri.split(",")[1]))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("measure")
    m.add_argument("zips", nargs="+")
    m.add_argument("--cases", required=True)
    e = sub.add_parser("eval")
    e.add_argument("zips", nargs="+")
    e.add_argument("--factors", default="1.0,0.75,0.6,0.5")
    e.add_argument("--fat-thin", type=float, default=1.0, help="keep this share of subcutaneous fat (1 = no change)")
    e.add_argument("--contrast", default="water")
    e.add_argument("--render")
    a = ap.parse_args()
    measure(a) if a.cmd == "measure" else evaluate(a)


if __name__ == "__main__":
    main()
