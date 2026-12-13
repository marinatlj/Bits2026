"""Offline exploratory pattern coverage. No export of individual observations."""
from collections import Counter
from pathlib import Path
import sys
import gc
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muscledecode import literature as lib, explainability
from muscledecode.io_dicom import find_series, read_series
from muscledecode.pipeline import analyse_volume
from muscledecode.segment import MuscleMapSegmenter


def measure(volume, model):
    volume.name = ""
    result = analyse_volume(volume, model, use_totalseg=False)
    if not result["fat_summary"]["series_gradable"]:
        return None
    result["profiles"] = explainability.build_profiles(result)
    flat = [k for k, image in enumerate(volume.data)
            if not np.isfinite(image).all() or image.max() == image.min()]
    data = lib.automatic_rows(result, flat)
    scores = {}
    for p in lib.PATTERNS:
        counts = {}
        lib.paired_signal(p, data, lambda *args: "", gaps=volume.meta.get("gap_after", []), counts=counts)
        scores[p["code"]] = counts
    return scores


def main():
    root = Path("Muscle_Decode/casos")
    totals, errors = Counter(), Counter()
    model = MuscleMapSegmenter()
    for folder in sorted(root.iterdir()):
        if not folder.is_dir():
            continue
        tests = []
        for path in find_series(folder):
            totals["series"] += 1
            try:
                scores = measure(read_series(path), model)
                if scores is None:
                    totals["incompatible"] += 1
                else:
                    tests.append(scores)
                    totals["processed"] += 1
            except Exception as exc:
                errors[type(exc).__name__] += 1
            gc.collect()
            torch.cuda.empty_cache()
            print("Series examinadas", totals["series"], flush=True)
        if not tests:
            totals["empty_or_invalid"] += 1
            continue
        code = folder.name.upper()
        totals["folders"] += 1
        if code not in tests[0] or not tests[0][code]["total"]:
            totals["descriptive_only"] += 1
            continue
        totals["comparable"] += 1
        ranked = lib.rank_scores(tests)
        for k in (1,3):
            selected = lib.top_k(ranked,k)
            totals[f"top{k}_available"] += bool(selected)
            totals[f"top{k}_hit"] += code in selected
            totals[f"top{k}_full"] += len(selected)==k
        for key in ["covered","agree","opposite","uncertain"]:
            totals[key] += int(any(t[code][key] for t in tests))
        others = any(s["agree"] for t in tests for k,s in t.items() if k != code)
        totals["other_agreement"] += int(others)
        totals["exclusive_agreement"] += int(not others and any(t[code]["agree"] for t in tests))
        for t in tests:
            totals["reference_series"] += 1
            for key in ["covered","agree","opposite","uncertain"]:
                totals["series_"+key] += int(bool(t[code][key]))
        print("Progreso agregado",dict(totals),dict(errors),flush=True)
    print("Final",dict(totals),dict(errors))


if __name__ == "__main__":
    main()
