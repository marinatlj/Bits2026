"""Benchmark T1 fat-grading methods against Dixon PDFF (MyoSegmenTUM, public data).

T1 proxy = water + fat (in-phase-like: fat bright, muscle grey). Reference = PDFF map.
Conditions
  real   : the two adults as acquired (healthy HV015 ~2-4 %, patient P001 ~8-15 %)
  synth  : patchy fat replacement with known strength in each group (covers 0-70 %), the image
           voxel becomes (1-w)*I + w*F_subcut and its PDFF (1-w)*PDFF + w*100
  child  : synth shrunk to half size (pediatric limb), segmented with our scale adaptation
Masks: manual (MyoSegmenTUM) or auto (our pipeline). The reference PDFF is always measured
inside the manual mask; the estimate inside the mask being tested.

    python tools/grading_bench.py public/*.zip --masks manual > bench_manual.jsonl
    python tools/grading_bench.py public/*.zip --masks auto   > bench_auto.jsonl
    python tools/grading_bench.py --report bench_manual.jsonl bench_auto.jsonl
"""
import argparse
import json
import os
import re
import sys
import zipfile

import nibabel as nib
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from eval_myosegmentum import GROUPS, SIDE, load_subject  # noqa: E402
from muscledecode import fatquant as fq  # noqa: E402

# (method, lean reference, fat percentile in the subcutaneous rim)
METHODS = [("threshold", "pct35", 80), ("threshold-core", "pct20", 80), ("threshold-core-c60", "pct10", 80)]
HUYSMANS_MEANS = (8.2, 10.7, 19.8, 40.0, 69.0)        # mean PDFF per Mercuri grade 0-4 (JCSM 2025)
FF_EDGES = [(a + b) / 2 for a, b in zip(HUYSMANS_MEANS, HUYSMANS_MEANS[1:])]  # 9.45, 15.25, 29.9, 54.5


def grade_from_ff(pct):
    return int(np.searchsorted(FF_EDGES, pct, side="right"))


def grade_from_volume(pct):  # Mercuri definition on the share of affected volume (Marc's mapping)
    return 0 if pct <= 2 else 1 if pct < 30 else 2 if pct <= 60 else 3 if pct < 95 else 4


def pdff_stack(zf, names, st):
    n = [x for x in names if x.endswith(f"_FATFRACTION_stack{st}.nii")][0]
    return np.clip(np.asarray(nib.Nifti1Image.from_bytes(zf.read(n)).dataobj, np.float32).transpose(2, 1, 0), 0, 100)


def infiltrate(img, pdff, masks, rng, diffuse=False):
    """Patchy fat replacement per group/side with a random strength; returns new img, pdff, targets."""
    img, pdff = img.copy(), pdff.copy()
    targets = {}
    for key in sorted(masks):
        m = masks[key]
        target = float(rng.choice([0.35, 0.5, 0.7] if diffuse else [0.0, 0.1, 0.2, 0.35, 0.5, 0.7]))
        targets[key] = target
        if target == 0 or not m.any():
            continue
        from scipy import ndimage
        field = ndimage.gaussian_filter(rng.random(img.shape).astype(np.float32), sigma=(0, 2.5, 2.5))
        thr = np.quantile(field[m], 1 - min(0.95, target * 1.3))
        sel = m & (field >= thr)
        w = np.clip(rng.normal(0.8, 0.15, sel.sum()), 0.3, 1.0).astype(np.float32)
        for k in np.unique(np.nonzero(sel)[0]):
            ref = fq.references(img[k], np.zeros(img[k].shape, int), m[k], (1.0, 1.0))
            fat_val = ref[1] if ref else np.percentile(img[k], 97)
            s = sel[k]
            wk = w[: s.sum()]
            w = w[s.sum():]
            img[k][s] = (1 - wk) * img[k][s] + wk * fat_val
            pdff[k][s] = (1 - wk) * pdff[k][s] + wk * 100
    return img, pdff, targets


def shrink(arrs, factor):
    import torch
    import torch.nn.functional as F
    out = []
    for a, kind in arrs:
        x = torch.from_numpy(a.astype(np.float32))[:, None]
        size = (max(16, int(round(a.shape[1] * factor))), max(16, int(round(a.shape[2] * factor))))
        y = F.interpolate(x, size=size, mode="area")[:, 0].numpy()
        out.append(y > 0.5 if kind == "mask" else y)
    return out


def n4(img, dz):
    """N4 bias-field correction (SimpleITK) on the whole volume, body mask, shrink 4."""
    import SimpleITK as sitk
    im = sitk.GetImageFromArray(img.astype(np.float32))
    im.SetSpacing((1.0, 1.0, dz))
    mask = sitk.GetImageFromArray(np.stack([fq.body_mask(x) for x in img]).astype(np.uint8))
    mask.CopyInformation(im)
    small = sitk.Shrink(im, [4, 4, 1]); small_m = sitk.Shrink(mask, [4, 4, 1])
    f = sitk.N4BiasFieldCorrectionImageFilter()
    f.SetMaximumNumberOfIterations([30, 20])
    f.Execute(small, small_m)
    field = f.GetLogBiasFieldAsImage(im)
    return (img / np.exp(sitk.GetArrayFromImage(field))).astype(np.float32)


def measure(img, labels_for_pool, group_masks_est, gt_masks, pdff, spacing):
    """Return per group/side: reference PDFF and the estimate of every method."""
    rows = {}
    acc = {key: {f"{m}|{l}|{fp}": [0.0, 0] for m, l, fp in METHODS} for key in group_masks_est}
    for k in range(img.shape[0]):
        pool = labels_for_pool[k] > 0
        if pool.sum() < fq.MIN_PIXELS:
            continue
        refs = {}
        for lean, fp in {(l, fp) for _, l, fp in METHODS}:
            refs[(lean, fp)] = fq.references(img[k], labels_for_pool[k], pool, spacing, lean=lean, fat_pct=fp)
        for key, gm in group_masks_est.items():
            mask = gm[k]
            if mask.sum() < 20 or mask[[0, -1], :].any() or mask[:, [0, -1]].any():
                continue
            for method, lean, fp in METHODS:
                r = refs[(lean, fp)]
                if r is None:
                    continue
                L, F, rim = r
                gpool = np.concatenate([img[k][pool], img[k][rim]]) if method == "gmm" else None
                base = method.split("-")[0]
                cut = 0.6 if "c60" in method else 0.4 if "c40" in method else 0.5
                v = fq.voxel_fat(img[k], mask, L, F, base, gpool, cut=cut, erode=1 if "core" in method else 0)
                a = acc[key][f"{method}|{lean}|{fp}"]
                a[0] += float(v.sum()); a[1] += int(v.size)
    for key in group_masks_est:
        ref = pdff[gt_masks[key]]
        rows[key] = {"pdff": float(ref.mean()) if ref.size else None,
                     "vol50": float(100 * (ref >= 50).mean()) if ref.size else None,
                     **{name: (100 * s / n if n else None) for name, (s, n) in acc[key].items()}}
    return rows


def run(a):
    seg = None
    if a.masks == "auto":
        from muscledecode.segment import MuscleMapSegmenter
        seg = MuscleMapSegmenter()
    rng = np.random.default_rng(7)
    for z in a.zips:
        zf = zipfile.ZipFile(z)
        names = [n for n in zf.namelist() if not n.startswith("__MACOSX")]
        for subject, st, fat_img, images, masks in load_subject(z):
            pdff0 = pdff_stack(zf, names, st)
            img0 = images["fat"] + images["water"]
            dz = float(fat_img.header.get_zooms()[2])
            for cond in a.conditions.split(","):
                img, pdff, msk, targets = img0, pdff0, masks, {}
                if cond in ("synth", "child", "diffuse"):
                    img, pdff, targets = infiltrate(img0, pdff0, masks, np.random.default_rng(1000 * st + len(subject)),
                                                    diffuse=cond == "diffuse")
                if cond == "child":
                    keys = sorted(msk)
                    res = shrink([(img, "img"), (pdff, "img")] + [(msk[k], "mask") for k in keys], 0.5)
                    img, pdff = res[0], res[1]
                    msk = dict(zip(keys, res[2:]))
                if seg is None:
                    pool_labels = np.zeros(img.shape, np.int32)
                    for i, k in enumerate(sorted(msk), start=1):
                        pool_labels[msk[k]] = i
                    est_masks = msk
                else:
                    from muscledecode.io_dicom import Volume
                    from muscledecode.cleanup import clean_labels
                    vol = Volume(img.astype(np.float32), (1.0, 1.0, dz), np.diag([-1.0, -1.0, dz, 1.0]))
                    lab, _ = clean_labels(seg.segment(vol, tta=True, scales="auto")["labels"])
                    t = seg.table
                    pool_labels = np.where(np.isin(lab, [v for v in t.values if not t.is_bone(v)]), lab, 0)
                    est_masks = {(g, s): np.isin(lab, [v for an in GROUPS[g] for v in t.values_for(an, SIDE[s])])
                                 for (g, s) in msk}
                if a.n4:
                    img = n4(img, dz)
                variants = [(a.masks + ("+n4" if a.n4 else ""), est_masks)]
                for vname, vm in variants:
                    rows = measure(img, pool_labels, vm, msk, pdff, (1.0, 1.0))
                    for key, r in rows.items():
                        dice = None
                        if seg is not None:
                            inter = (vm[key] & msk[key]).sum(); dice = float(2 * inter / max(1, vm[key].sum() + msk[key].sum()))
                        print(json.dumps({"subject": subject, "stack": st, "cond": cond, "masks": vname, "dice": dice,
                                          "group": key[0], "side": key[1], "target": targets.get(key), **r}), flush=True)


def report(files):
    from scipy.stats import pearsonr, spearmanr
    rows = [json.loads(l) for f in files for l in open(f, encoding="utf8") if l.startswith("{")]
    names = [f"{m}|{l}|{fp}" for m, l, fp in METHODS]
    for masks in sorted({r["masks"] for r in rows}):
        for cond in ("real", "synth", "child", "diffuse", "ALL"):
            sel = [r for r in rows if r["masks"] == masks and (cond == "ALL" or r["cond"] == cond) and r["pdff"] is not None]
            if not sel:
                continue
            print(f"\n=== máscaras {masks} · condición {cond} · n={len(sel)} (PDFF {min(r['pdff'] for r in sel):.1f}–{max(r['pdff'] for r in sel):.1f} %)")
            print("(umbral: comparado con % de volumen con PDFF>=50 y grados por volumen; lineal/gmm: con PDFF y grados por bandas de PDFF)")
            print(f"{'método':<18}{'r':>7}{'rho':>7}{'MAE':>7}{'sesgo':>7}{'grado=':>8}{'±1':>6}{'kappa':>7}{'n':>4}")
            for nm in names:
                ok = [r for r in sel if r.get(nm) is not None]
                if len(ok) < 3:
                    continue
                x = np.array([r[nm] for r in ok])
                if nm.startswith("threshold"):  # Mercuri definition: share of the volume that looks fatty
                    y = np.array([r["vol50"] for r in ok])
                    gt = np.array([grade_from_volume(v) for v in y]); g = np.array([grade_from_volume(v) for v in x])
                else:                            # fat fraction scale, grades by PDFF bands
                    y = np.array([r["pdff"] for r in ok])
                    gt = np.array([grade_from_ff(v) for v in y]); g = np.array([grade_from_ff(v) for v in x])
                mae = np.mean(np.abs(x - y)); bias = np.mean(x - y)
                from sklearn.metrics import cohen_kappa_score
                kap = cohen_kappa_score(gt, g, weights="quadratic", labels=[0, 1, 2, 3, 4]) if len(set(gt) | set(g)) > 1 else float("nan")
                print(f"{nm:<18}{pearsonr(x, y)[0]:>7.3f}{spearmanr(x, y)[0]:>7.3f}{mae:>7.1f}{bias:>7.1f}"
                      f"{np.mean(g == gt):>8.2f}{np.mean(abs(g - gt) <= 1):>6.2f}{kap:>7.2f}{len(ok):>4}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="*")
    ap.add_argument("--masks", default="manual", choices=["manual", "auto"])
    ap.add_argument("--conditions", default="real,synth,child,diffuse")
    ap.add_argument("--report", nargs="+")
    ap.add_argument("--n4", action="store_true")
    a = ap.parse_args()
    report(a.report) if a.report else run(a)
