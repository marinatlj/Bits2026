"""Real cases, no manual reference: does the fat grading reproduce the involvement patterns
described in the literature for each disease? (tools/literature_patterns.json, extracted by Marc
from the papers in 'Muscle Decode/Información', with file/page sources). Used here ONLY as a
validation reference, not as a report.

Pattern concordance of a case = over all pairs (muscle described as MORE affected, muscle
described as relatively SPARED), the share where our % of fatty volume is higher in the first
(ties count 0.5). 0.5 = chance, 1.0 = perfect. Several grading configurations are compared on
exactly the same segmentation. Prints aggregate numbers only (no per-muscle values).

    python tools/grading_patterns.py "/path/casos"
"""
import copy
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from muscledecode import grading  # noqa: E402
from muscledecode.io_dicom import find_series, read_series  # noqa: E402
from muscledecode.pipeline import analyse_volume  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402

# name: (lean percentile, cut, interior, only identified, local refs mm, N4)
CONFIGS = {
    "marc (P35, 50 %, contorno)": (35, 0.5, False, True, 0, False),
    "ACTUAL (P20, 50 %, interior, dudosos)": (20, 0.5, True, False, 0, False),
    "actual + N4": (20, 0.5, True, False, 0, True),
    "actual + referencias locales 40 mm": (20, 0.5, True, False, 40, False),
}
PATTERNS = {p["code"].lower(): p for p in json.load(open(os.path.join(os.path.dirname(__file__), "literature_patterns.json"),
                                                         encoding="utf8"))}


def configure(lean, cut, use_interior, only_identified, local_mm=0, _n4=False):
    grading.LEAN_PERCENTILE, grading.CUT = lean, cut
    grading.CUT_RANGE = (round(cut - 0.1, 2), round(cut + 0.1, 2))
    grading.USE_INTERIOR, grading.ONLY_IDENTIFIED = use_interior, only_identified
    grading.LOCAL_MM = local_mm


def n4_volume(v):
    """Copy of the volume with N4 bias-field correction (SimpleITK, body mask, shrink 4), in memory."""
    import SimpleITK as sitk
    from muscledecode import fatquant as fq
    img = v.data.astype(np.float32)
    im = sitk.GetImageFromArray(img); im.SetSpacing((float(v.spacing[0]), float(v.spacing[1]), float(v.spacing[2])))
    mask = sitk.GetImageFromArray(np.stack([fq.body_mask(x) for x in img]).astype(np.uint8)); mask.CopyInformation(im)
    f = sitk.N4BiasFieldCorrectionImageFilter(); f.SetMaximumNumberOfIterations([30, 20])
    f.Execute(sitk.Shrink(im, [4, 4, 1]), sitk.Shrink(mask, [4, 4, 1]))
    field = sitk.GetArrayFromImage(f.GetLogBiasFieldAsImage(im))
    out = copy.copy(v); out.data = (img / np.exp(field)).astype(np.float32)
    return out


def concordance(pct_by_anatomy, pattern):
    pairs = [(pct_by_anatomy[a], pct_by_anatomy[b]) for a in pattern["higher"] for b in pattern["lower"]
             if a in pct_by_anatomy and b in pct_by_anatomy]
    if not pairs:
        return None, 0
    return float(np.mean([1.0 if x > y else 0.5 if x == y else 0.0 for x, y in pairs])), len(pairs)


def main(root):
    seg = MuscleMapSegmenter()
    per_case = defaultdict(lambda: defaultdict(lambda: defaultdict(list)))  # case -> cfg -> anatomy -> [pct]
    graded_counts = defaultdict(lambda: defaultdict(int))
    lr = defaultdict(list)  # cfg -> [(grade_l, grade_r, pct_l, pct_r)]
    for s in find_series(root):
        case = os.path.relpath(s, root).replace("\\", "/").split("/")[0].lower()
        v = read_series(s)
        base = analyse_volume(v, seg, use_totalseg=False, grade=False)
        vn4 = n4_volume(v) if any(c[5] for c in CONFIGS.values()) else None
        for name, cfg in CONFIGS.items():
            configure(*cfg)
            findings = copy.deepcopy(base["findings"])
            grading.grade_findings(vn4 if cfg[5] else v, base["seg"], findings, [], seg.table)
            graded = {f["label"]: f for f in findings if not f["is_bone"] and f["fat"]["grade"] is not None}
            for f in graded.values():
                per_case[case][name][f["anatomy"]].append(f["fat"]["pct"])
                graded_counts[case][name] += 1
                mv = seg.table.mirror(f["label"])
                if f["side"] == "left" and mv in graded:
                    o = graded[mv]["fat"]
                    lr[name].append((f["fat"]["grade"], o["grade"], f["fat"]["pct"], o["pct"]))
        print(f"# {case}: {os.path.basename(s)} procesada", file=sys.stderr, flush=True)
        del base, v, vn4
    configure(20, 0.5, True, False)
    print(f"{'configuración':<44}" + "".join(f"{c:>7}" for c in sorted(per_case)) + f"{'MEDIA':>8}{'pares':>7}")
    for name in CONFIGS:
        vals, npairs, cells = [], 0, []
        for case in sorted(per_case):
            if case not in PATTERNS:
                cells.append(f"{'—':>7}"); continue
            pct = {a: float(np.mean(x)) for a, x in per_case[case][name].items()}
            c, n = concordance(pct, PATTERNS[case])
            cells.append(f"{c:7.2f}" if c is not None else f"{'—':>7}")
            if c is not None:
                vals.append(c); npairs += n
        print(f"{name:<44}" + "".join(cells) + f"{np.mean(vals):8.3f}{npairs:7d}")
    print("\nsimetría izquierda/derecha (todas las series, incluidas SMA y TK2):")
    print(f"{'configuración':<44}{'pares':>7}{'mismo grado':>13}{'±1 grado':>10}{'|Δ%| medio':>12}")
    for name in CONFIGS:
        x = lr[name]
        if x:
            print(f"{name:<44}{len(x):>7}{np.mean([a == b for a, b, _, _ in x]):>13.2f}"
                  f"{np.mean([abs(a - b) <= 1 for a, b, _, _ in x]):>10.2f}{np.mean([abs(p - q) for _, _, p, q in x]):>12.1f}")
    print("\nmúsculos graduados por caso:")
    for name in CONFIGS:
        print(f"{name:<44}" + "".join(f"{graded_counts[c][name]:7d}" for c in sorted(per_case)))


if __name__ == "__main__":
    main(sys.argv[1])
