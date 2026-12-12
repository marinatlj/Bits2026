"""Print TotalSegmentator vs MuscleMap agreement (aggregate numbers only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

if __name__ == "__main__":
    from muscledecode.io_dicom import read_series
    from muscledecode.pipeline import analyse_volume
    from muscledecode.segment import MuscleMapSegmenter
    m = MuscleMapSegmenter()
    for s in sys.argv[1:]:
        r = analyse_volume(read_series(s), m, use_totalseg=True)
        print(os.path.basename(os.path.dirname(s)), os.path.basename(s), r["provenance"]["seconds"],
              "mean dice", r["summary"]["totalseg_mean_dice"], flush=True)
        for a in r["totalseg_agreement"]:
            print("   ", a, flush=True)
