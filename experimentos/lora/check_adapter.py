"""Compare base vs base+adapter on one series (aggregate numbers only)."""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

if __name__ == "__main__":
    import torch
    from myolens.io_dicom import read_series
    from myolens.pipeline import analyse_volume
    from myolens.segment import MuscleMapSegmenter
    adapter, series = sys.argv[1], sys.argv[2:]
    for name, m in (("base", MuscleMapSegmenter()),
                    ("lora", MuscleMapSegmenter(adapter_state=torch.load(adapter, weights_only=False)))):
        for s in series:
            r = analyse_volume(read_series(s), m, use_totalseg=False)
            print(name, os.path.basename(s), r["summary"], flush=True)
