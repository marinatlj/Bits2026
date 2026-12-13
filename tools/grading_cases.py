"""Reference-free checks of the fat grading on the real series (aggregate numbers only).

    python tools/grading_cases.py "/path/casos" [--totalseg]

Per series: gradable?, fat/muscle contrast, graded muscles, grade distribution, left/right
agreement (most of these myopathies are bilateral and roughly symmetric), unassessable reasons.
"""
import argparse
import json
import os
import sys
from collections import Counter

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from muscledecode.io_dicom import find_series, read_series  # noqa: E402
from muscledecode.pipeline import analyse_volume  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cases")
    ap.add_argument("--totalseg", action="store_true")
    a = ap.parse_args()
    seg = MuscleMapSegmenter()
    t = seg.table
    for s in find_series(a.cases):
        v = read_series(s)
        r = analyse_volume(v, seg, use_totalseg=a.totalseg)
        fs = r["fat_summary"]
        muscles = [f for f in r["findings"] if not f["is_bone"]]
        graded = {f["label"]: f for f in muscles if f["fat"]["grade"] is not None}
        pairs = []
        for lab_v, f in graded.items():
            mv = t.mirror(lab_v)
            if f["side"] == "left" and mv in graded:
                pairs.append((f["fat"]["grade"], graded[mv]["fat"]["grade"], f["fat"]["pct"], graded[mv]["fat"]["pct"]))
        reasons = Counter((f["fat"]["reason"] or "").split(" (")[0] for f in muscles if f["fat"]["grade"] is None)
        row = {"series": os.path.relpath(s, a.cases).replace("\\", "/"), "gradable": fs["series_gradable"],
               "fat_muscle_ratio": fs["fat_muscle_ratio"], "muscles": len(muscles), "graded": len(graded),
               "grades": dict(sorted(Counter(f["fat"]["grade"] for f in graded.values()).items())),
               "lr_pairs": len(pairs),
               "lr_same_grade": round(float(np.mean([x == y for x, y, _, _ in pairs])), 2) if pairs else None,
               "lr_within1": round(float(np.mean([abs(x - y) <= 1 for x, y, _, _ in pairs])), 2) if pairs else None,
               "lr_mean_abs_pct_diff": round(float(np.mean([abs(p - q) for _, _, p, q in pairs])), 1) if pairs else None,
               "with_flags": sum(bool(f["fat"]["flags"]) for f in graded.values()),
               "unassessable_reasons": dict(reasons.most_common(4)),
               "seconds_grading": r["provenance"]["seconds"]["grading"]}
        print(json.dumps(row, ensure_ascii=False), flush=True)
        del r, v


if __name__ == "__main__":
    main()
