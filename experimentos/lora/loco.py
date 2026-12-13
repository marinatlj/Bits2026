"""Leave-one-case-out (LOCO) validation of the LoRA adapter.

For one held-out case and one configuration:
  1. evaluate the BASE model on every series of the held-out case (plus TotalSegmentator once);
  2. build pseudo-labels on the OTHER cases with the base ensemble (RAM only);
  3. train a LoRA adapter on them (in memory, never written to disk);
  4. evaluate BASE+LoRA on the held-out case with the same TotalSegmentator result;
  5. print / append ONLY aggregate metrics (no images, masks or per-voxel data).

This mimics the final demo: a new case of an already-seen disease.
Independent metric: Dice vs TotalSegmentator (never used for training). Self-consistency
metrics (confidence, ensemble agreement) can be inflated by self-training: read with care.

Examples
  python loco.py --cases "Muscle Decode/casos" --fold-case sma --config 0
  python loco.py --cases /path/casos --task-id $SLURM_ARRAY_TASK_ID      # fold x config grid
  python loco.py --cases ... --fold-case sma --quick                      # smoke test
"""
import argparse
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from myolens.io_dicom import find_series, read_series  # noqa: E402
from myolens.pipeline import analyse_volume  # noqa: E402
from myolens.segment import MuscleMapSegmenter, totalseg_crosscheck  # noqa: E402
from train_adapter import pseudo_samples, train_lora  # noqa: E402

CONFIGS = [
    {"name": "r8_e10_fat", "rank": 8, "epochs": 10, "lr": 1e-4, "fat_aug": True},
    {"name": "r8_e10_nofat", "rank": 8, "epochs": 10, "lr": 1e-4, "fat_aug": False},  # ablation
    {"name": "r16_e20_fat", "rank": 16, "epochs": 20, "lr": 1e-4, "fat_aug": True},
    {"name": "r4_e5_fat", "rank": 4, "epochs": 5, "lr": 2e-4, "fat_aug": True},
]
KEYS = ["muscles_found", "identified", "doubtful", "unassessable", "expected_not_found",
        "mean_confidence", "mean_tta_agreement", "totalseg_mean_dice", "side_check_pass_rate"]


def list_cases(root):
    cases = {}
    for s in find_series(root):
        case = os.path.relpath(s, root).replace("\\", "/").split("/")[0]
        cases.setdefault(case, []).append(s)
    return dict(sorted(cases.items()))


def evaluate(seg, paths, ts_cache, use_ts, log):
    out, labels = [], {}
    for p in paths:
        v = read_series(p)
        if use_ts and p not in ts_cache:
            # TotalSegmentator at the base model's chosen scale, computed once and reused
            sc, _ = seg.choose_scale(v)
            ts_cache[p] = totalseg_crosscheck(v, scale=sc)
        r = analyse_volume(v, seg, use_totalseg=False, ts_result=ts_cache.get(p))
        s = {k: r["summary"].get(k) for k in KEYS}
        s["series"] = os.path.basename(p)
        s["scale"] = r["seg"]["scales"][1]
        out.append(s)
        labels[p] = r["seg"]["labels"]
        log(f"  {s['series']}: {json.dumps({k: s[k] for k in KEYS})}")
        del r, v
    return out, labels


def mean_of(rows, k):
    vals = [r[k] for r in rows if r.get(k) is not None]
    return round(float(np.mean(vals)), 4) if vals else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cases", required=True)
    ap.add_argument("--fold-case", help="held-out case folder name (e.g. sma)")
    ap.add_argument("--config", type=int, default=0)
    ap.add_argument("--task-id", type=int, help="SLURM array id -> (fold, config)")
    ap.add_argument("--no-totalseg", action="store_true")
    ap.add_argument("--quick", action="store_true", help="2 training series, 1 epoch")
    ap.add_argument("--results", default="results", help="dir for aggregate-metric jsonl")
    a = ap.parse_args()

    cases = list_cases(a.cases)
    names = list(cases)
    if a.task_id is not None:
        fold, cfg_i = names[a.task_id % len(names)], a.task_id // len(names)
    else:
        fold, cfg_i = a.fold_case, a.config
    if fold not in cases:
        sys.exit(f"unknown case {fold}; available: {names}")
    if cfg_i >= len(CONFIGS):
        sys.exit(f"config {cfg_i} out of range (0..{len(CONFIGS) - 1})")
    cfg = dict(CONFIGS[cfg_i])
    train_paths = [p for c in names if c != fold for p in cases[c]]
    if a.quick:
        train_paths, cfg["epochs"] = train_paths[:2], 1
    log = lambda m: print(f"[{fold}|{cfg['name']}] {m}", flush=True)  # noqa: E731
    log(f"held-out {len(cases[fold])} series; training on {len(train_paths)} series of {len(names) - 1} cases")
    t0 = time.time()

    seg = MuscleMapSegmenter()
    ts_cache = {}
    log("BASE evaluation")
    base, base_lab = evaluate(seg, cases[fold], ts_cache, not a.no_totalseg, log)

    samples = pseudo_samples(seg, train_paths, log=log)
    train_lora(seg, samples, cfg["epochs"], cfg["lr"], 4, cfg["rank"], cfg["fat_aug"], log=log, seed=cfg_i)
    del samples

    log("LoRA evaluation")
    lora, lora_lab = evaluate(seg, cases[fold], ts_cache, not a.no_totalseg, log)
    changed = [float((base_lab[p] != lora_lab[p]).mean()) for p in cases[fold]]

    res = {"fold": fold, "config": cfg["name"], "config_id": cfg_i, "quick": a.quick,
           "n_train_series": len(train_paths), "minutes": round((time.time() - t0) / 60, 1),
           "voxels_changed_frac": round(float(np.mean(changed)), 4),
           "base": {k: mean_of(base, k) for k in KEYS}, "lora": {k: mean_of(lora, k) for k in KEYS},
           "per_series": [{"series": b["series"], "scale": b["scale"],
                           "base": {k: b[k] for k in KEYS}, "lora": {k: l[k] for k in KEYS}}
                          for b, l in zip(base, lora)]}
    os.makedirs(a.results, exist_ok=True)
    with open(os.path.join(a.results, f"loco_{cfg['name']}_{fold}.json"), "w", encoding="utf8") as f:
        json.dump(res, f, ensure_ascii=False, indent=1)
    log("RESULT " + json.dumps({"base": res["base"], "lora": res["lora"],
                                "changed": res["voxels_changed_frac"]}))
    # the adapter only ever lived in GPU/CPU memory; drop it explicitly
    del seg


if __name__ == "__main__":
    main()
