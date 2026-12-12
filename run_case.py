"""Command-line run: prints only aggregate, non-image metrics (safe to share).

    python run_case.py "Muscle Decode/casos/ryr1"          # all series of a case
    python run_case.py "Muscle Decode/casos" --no-totalseg   # every case
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from muscledecode.io_dicom import find_series, read_series  # noqa: E402
from muscledecode.pipeline import analyse_volume  # noqa: E402
from muscledecode.segment import MuscleMapSegmenter  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--no-totalseg", action="store_true")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--details", action="store_true", help="print per-muscle status table")
    a = ap.parse_args()
    model = MuscleMapSegmenter()
    rows = []
    for s in find_series(a.root):
        vol = read_series(s)
        r = analyse_volume(vol, model, use_totalseg=not a.no_totalseg, tta=not a.no_tta)
        rel = os.path.relpath(s, a.root)
        row = {"series": rel, "slices": vol.n_slices, **r["summary"], "sec": r["provenance"]["seconds"]}
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False))
        if a.details:
            for f in r["findings"]:
                if not f["is_bone"]:
                    print(f"   {f['status']:<13} {f['name_es']:<45} n={f['n_slices']:>2} conf={f['mean_confidence']:.2f} "
                          f"tta={f['tta_agreement']:.2f} side={f['side_check']} ts={f['totalseg_dice']}")
            for m in r["missing"]:
                print(f"   {'no detectado':<13} {m['name_es']:<45} ({m['region']})")
        del r, vol


if __name__ == "__main__":
    main()
