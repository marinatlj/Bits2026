"""Combine synthetic-children (with manual reference) and real-case (reference-free) evidence
for the scale-selection rules.

    python tools/robust_report.py RESULTS_DIR
expects study_synth.jsonl (water, no infiltration), v2_synth_*.jsonl, v2_cases_*.jsonl
"""
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from scale_rules import dice_at, pick_argmax, pick_plateau, score  # noqa: E402

RULES = {"argmax": lambda rows: pick_argmax(rows, score),
         "plateau_0.95": lambda rows: pick_plateau(rows, 0.95),
         "plateau_0.9": lambda rows: pick_plateau(rows, 0.90),
         "plateau_0.85": lambda rows: pick_plateau(rows, 0.85)}


def synth_part(d):
    items = []
    for f in [os.path.join(d, "study_synth.jsonl")] + sorted(glob.glob(os.path.join(d, "v2_synth_*.jsonl"))):
        if os.path.exists(f):
            for line in open(f, encoding="utf8"):
                if line.strip():
                    it = json.loads(line)
                    it.setdefault("contrast", "water")
                    it.setdefault("infiltration", 0.0)
                    items.append(it)
    by = defaultdict(list)
    for it in items:
        by[(it["contrast"], it["infiltration"])].append(it)
    print("=== NIÑOS SINTÉTICOS (referencia manual) — Dice medio")
    print(f"{'condición':<28}{'n':>4}{'fija1':>8}" + "".join(f"{k:>14}" for k in RULES) + f"{'oráculo':>9}")
    allrows = []
    for (c, inf), its in sorted(by.items()):
        fixed = np.mean([dice_at(it["rows"], 1.0) for it in its])
        res = {k: np.mean([dice_at(it["rows"], f(it["rows"])) for it in its]) for k, f in RULES.items()}
        orc = np.mean([max(r["dice"] for r in it["rows"]) for it in its])
        label = f"{c}{' + infiltración' if inf else ''}"
        print(f"{label:<28}{len(its):>4}{fixed:>8.3f}" + "".join(f"{res[k]:>14.3f}" for k in RULES) + f"{orc:>9.3f}")
        allrows += its
    res = {k: np.mean([dice_at(it["rows"], f(it["rows"])) for it in allrows]) for k, f in RULES.items()}
    print(f"{'TODO':<28}{len(allrows):>4}{np.mean([dice_at(it['rows'], 1.0) for it in allrows]):>8.3f}"
          + "".join(f"{res[k]:>14.3f}" for k in RULES)
          + f"{np.mean([max(r['dice'] for r in it['rows']) for it in allrows]):>9.3f}")
    # small children only (factor <= 0.5), the population that matters
    small = [it for it in allrows if it["factor"] <= 0.5]
    res = {k: np.mean([dice_at(it["rows"], f(it["rows"])) for it in small]) for k, f in RULES.items()}
    print(f"{'solo factor <= 0.5':<28}{len(small):>4}{'':>8}" + "".join(f"{res[k]:>14.3f}" for k in RULES))


METRICS = [("ts_dice_own_scale", "Dice TotalSeg (misma escala)", +1),
           ("ts_dice_argmax_scale", "Dice TotalSeg (escala común)", +1),
           ("fragments", "fragmentos por músculo/corte", -1),
           ("outside_body", "etiquetas fuera del cuerpo", -1),
           ("symmetry", "simetría izq/dcha", +1),
           ("gaps", "huecos entre cortes", -1),
           ("identified", "músculos identificados", +1),
           ("expected_not_found", "esperados no detectados", -1),
           ("muscles_found", "músculos encontrados", +1),
           ("mean_confidence", "confianza (autoconsistencia)", +1)]


def cases_part(d):
    data = {}
    for f in glob.glob(os.path.join(d, "v2_cases_*.jsonl")):
        rows = [json.loads(l) for l in open(f, encoding="utf8") if l.startswith("{")]
        if rows:
            data[rows[0]["rule"]] = {r["series"]: r for r in rows}
    if "argmax" not in data:
        print("\n(no hay resultados de casos reales)")
        return
    base = data["argmax"]
    order = ["argmax"] + sorted(k for k in data if k != "argmax")
    print("\n=== CASOS REALES (sin referencia) — media de las series; entre paréntesis series mejor/peor que argmax")
    print(f"{'indicador':<34}" + "".join(f"{k:>22}" for k in order))
    for key, name, sign in METRICS:
        line = f"{name:<34}"
        for k in order:
            common = [s for s in base if s in data[k] and base[s].get(key) is not None and data[k][s].get(key) is not None]
            m = np.mean([data[k][s][key] for s in common]) if common else float("nan")
            if k == "argmax":
                line += f"{m:>22.3f}"
            else:
                better = sum(sign * (data[k][s][key] - base[s][key]) > 1e-9 for s in common)
                worse = sum(sign * (data[k][s][key] - base[s][key]) < -1e-9 for s in common)
                line += f"{m:>14.3f} ({better:>2}/{worse:<2})"
        print(line)
    print("escala media elegida:   " + "   ".join(f"{k}: {np.mean([r['scale'] for r in data[k].values()]):.2f}" for k in order))


if __name__ == "__main__":
    d = sys.argv[1] if len(sys.argv) > 1 else "results_scale"
    synth_part(d)
    cases_part(d)
