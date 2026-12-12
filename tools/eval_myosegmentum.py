"""Benchmark against MyoSegmenTUM manual masks (public data, human reference).

Idea taken from Marc's prototype (benchmark_sartorius.py), extended to the four labelled
groups of MyoSegmenTUM: QF quadriceps, HS hamstrings, GR gracilis, SA sartorius (L/R).
Reads the subject zips directly (e.g. MuscleDecode-HV015_1.zip, MuscleDecode-MyoSegmenTUM-P001_1.zip).

    python tools/eval_myosegmentum.py MuscleDecode-HV015_1.zip MuscleDecode-MyoSegmenTUM-P001_1.zip
    python tools/eval_myosegmentum.py *.zip --contrasts water --adapter /dev/shm/adapter.pt
    python tools/eval_myosegmentum.py *.zip --render out_dir      # PNG overlays (public data only)

Prints one JSON line per stack/contrast and a summary. Data: Schlaeger et al., PLoS ONE 2018,
https://osf.io/svwa7/
"""
import argparse
import io
import json
import os
import re
import sys
import tempfile
import zipfile

import nibabel as nib
import numpy as np
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from muscledecode.io_dicom import Volume  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402

GROUPS = {
    "QF": ["rectus femoris", "vastus lateralis", "vastus intermedius", "vastus medialis"],
    "HS": ["biceps femoris long head", "biceps femoris short head", "semitendinosus", "semimembranosus"],
    "GR": ["gracilis"],
    "SA": ["sartorius"],
}
SIDE = {"L": "left", "R": "right"}


def _members(zf):
    return [n for n in zf.namelist() if not n.startswith("__MACOSX") and ".DS_Store" not in n]


def load_subject(path):
    """Yield (subject, stack, fat_img, {contrast: array zyx}, {(grp, side): mask})."""
    zf = zipfile.ZipFile(path)
    names = _members(zf)
    subject = names[0].split("/")[0]
    stacks = sorted({int(m.group(1)) for n in names if (m := re.search(r"_stack(\d+)_[LR]_\w\w\.mha$", n))})
    for st in stacks:
        def find(suffix):
            hits = [n for n in names if n.endswith(suffix)]
            return hits[0] if hits else None
        fat_img = nib.Nifti1Image.from_bytes(zf.read(find(f"_FAT_stack{st}.nii")))
        fat = np.asarray(fat_img.dataobj, np.float32).transpose(2, 1, 0)
        wn = find(f"_WATER_stack{st}.nii")
        if wn:
            water = np.asarray(nib.Nifti1Image.from_bytes(zf.read(wn)).dataobj, np.float32).transpose(2, 1, 0)
        else:  # some subjects only ship the water image as DICOM (same grid, checked by Marc)
            import pydicom
            water = pydicom.dcmread(io.BytesIO(zf.read(find(f"_WATER_stack{st}.dcm")))).pixel_array.astype(np.float32)
        masks = {}
        with tempfile.TemporaryDirectory(prefix="myoseg_") as tmp:  # SimpleITK reads .mha from files
            for n in names:
                m = re.search(rf"_stack{st}_([LR])_(\w\w)\.mha$", n)
                if m:
                    f = os.path.join(tmp, "m.mha")
                    open(f, "wb").write(zf.read(n))
                    masks[(m.group(2), m.group(1))] = sitk.GetArrayFromImage(sitk.ReadImage(f)) > 0
        yield subject, st, fat_img, {"fat": fat, "water": water, "inphase": fat + water}, masks


def dice(a, b):
    s = a.sum() + b.sum()
    return float(2 * (a & b).sum() / s) if s else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("zips", nargs="+")
    ap.add_argument("--contrasts", default="fat,water", help="comma list of fat, water, inphase")
    ap.add_argument("--adapter", help="LoRA adapter .pt to compare against the base model")
    ap.add_argument("--render", help="folder for PNG overlays of the middle slice")
    a = ap.parse_args()
    contrasts = a.contrasts.split(",")
    models = {"base": MuscleMapSegmenter()}
    if a.adapter:
        import torch
        models["lora"] = MuscleMapSegmenter(adapter_state=torch.load(a.adapter, weights_only=False))
    t = models["base"].table
    rows = []
    for z in a.zips:
        for subject, st, fat_img, images, masks in load_subject(z):
            for c in contrasts:
                vol = Volume(images[c], fat_img.header.get_zooms()[:3], fat_img.affine, name=f"{subject}_{st}_{c}")
                for mname, seg in models.items():
                    r = seg.segment(vol, tta=True, scales="auto")
                    lab = r["labels"]
                    res = {"model": mname, "subject": subject, "stack": st, "contrast": c, "scale": r["scales"][1]}
                    for (grp, side), ref in sorted(masks.items()):
                        vals = [v for an in GROUPS[grp] for v in t.values_for(an, SIDE[side])]
                        res[f"{grp}_{side}"] = round(dice(np.isin(lab, vals), ref), 3)
                    rows.append(res)
                    print(json.dumps(res), flush=True)
                    if a.render and mname == "base":
                        render(a.render, f"{subject}_s{st}_{c}", images[c], lab, masks, t)
    keys = sorted(k for k in rows[0] if k[:2] in GROUPS)
    print("\nDice medio (referencia manual MyoSegmenTUM):")
    for mname in models:
        for c in contrasts:
            sel = [r for r in rows if r["model"] == mname and r["contrast"] == c]
            per = {k: round(float(np.nanmean([r[k] for r in sel])), 3) for k in keys}
            print(f"  {mname:5} {c:8} global {np.nanmean(list(per.values())):.3f}  {per}")
            for s in sorted({r['subject'] for r in sel}):
                print(f"        {s}: {np.nanmean([r[k] for r in sel if r['subject'] == s for k in keys]):.3f}")


def render(folder, name, arr, lab, masks, t):
    import base64
    from muscledecode.render import render_slice
    os.makedirs(folder, exist_ok=True)
    k = arr.shape[0] // 2
    code = {"QF": "vastus lateralis", "HS": "semitendinosus", "GR": "gracilis", "SA": "sartorius"}
    ref = np.zeros(arr.shape[1:], np.int32)
    grp = np.zeros_like(ref)
    for (g, s), m in masks.items():
        ref[m[k]] = t.values_for(code[g], SIDE[s])[0]
    for g, names in GROUPS.items():
        for side in ("left", "right"):
            grp[np.isin(lab[k], [v for an in names for v in t.values_for(an, side)])] = t.values_for(code[g], side)[0]
    for tag, L in (("pred", grp), ("ref", ref)):
        uri = render_slice(arr[k], L, t, scale=1)
        open(os.path.join(folder, f"{name}_{tag}.png"), "wb").write(base64.b64decode(uri.split(",")[1]))


if __name__ == "__main__":
    main()
