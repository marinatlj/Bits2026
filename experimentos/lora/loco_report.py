"""Aggregate LOCO results (results/loco_*.json) into a base-vs-LoRA table per configuration.

    python loco_report.py results
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

METRICS = [("totalseg_mean_dice", "Dice vs TotalSeg (independiente)", +1),
           ("identified", "identificados", +1),
           ("expected_not_found", "esperados no detectados", -1),
           ("doubtful", "dudosos", -1),
           ("mean_confidence", "confianza (autoconsistencia)", +1),
           ("mean_tta_agreement", "acuerdo ensemble (autoconsistencia)", +1)]


def main(folder):
    rows = [json.load(open(f, encoding="utf8")) for f in sorted(glob.glob(os.path.join(folder, "loco_*.json")))]
    if not rows:
        sys.exit("no results")
    by = defaultdict(list)
    for r in rows:
        by[r["config"]].append(r)
    for cfg, rs in by.items():
        print(f"\n=== {cfg}: {len(rs)} folds {'(QUICK)' if any(r['quick'] for r in rs) else ''}")
        print(f"{'métrica':<40}{'base':>9}{'LoRA':>9}{'Δ':>9}  folds mejor/peor")
        for k, name, sign in METRICS:
            b = [r["base"][k] for r in rs if r["base"][k] is not None and r["lora"][k] is not None]
            l = [r["lora"][k] for r in rs if r["base"][k] is not None and r["lora"][k] is not None]
            if not b:
                continue
            d = np.array(l) - np.array(b)
            better = int((sign * d > 1e-9).sum())
            worse = int((sign * d < -1e-9).sum())
            print(f"{name:<40}{np.mean(b):>9.3f}{np.mean(l):>9.3f}{np.mean(d):>+9.3f}  {better}/{worse}")
        print("por caso (Dice TotalSeg base→LoRA):",
              ", ".join(f"{r['fold']} {r['base']['totalseg_mean_dice']}→{r['lora']['totalseg_mean_dice']}" for r in rs))
        print("fracción media de vóxeles cambiados:", round(float(np.mean([r["voxels_changed_frac"] for r in rs])), 4))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "results")
