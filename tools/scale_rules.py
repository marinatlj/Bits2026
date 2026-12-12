"""Score scale-selection rules offline on the scale study output.

    python tools/scale_rules.py results_scale/study_synth.jsonl [results_scale/study_cases.jsonl]

For synthetic children: Dice of the scale each rule picks vs fixed 1.0 and vs the best
achievable scale (oracle). Rules with a parameter are fitted leave-one-subject-out.
For real cases (no reference): which scale each rule picks, to see how much the choice changes.
"""
import json
import sys

import numpy as np

OLD_GRID = {1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0}


def score(r):
    return r["coverage"] * r["confidence"]


def pick_argmax(rows, key):
    return max(rows, key=key)["scale"]


def pick_plateau(rows, p, key=score):
    """Largest scale whose score is within p of the best (upper end of the plateau)."""
    best = max(key(r) for r in rows)
    return max(r["scale"] for r in rows if key(r) >= p * best)


def pick_stable(rows, tau):
    """Smallest scale whose prediction agrees >= tau with the next candidate and whose score is
    within 80% of the best (avoid stable-but-empty predictions)."""
    best = max(score(r) for r in rows)
    ok = [r for r in rows if r["stability"] >= tau and score(r) >= 0.8 * best]
    return min(r["scale"] for r in ok) if ok else pick_argmax(rows, score)


def rules(params=None):
    p = params or {}
    return {
        "R0 actual (cob×conf, rejilla antigua)": lambda rows: pick_argmax([r for r in rows if r["scale"] in OLD_GRID], score),
        "R1 cob×conf (rejilla fina)": lambda rows: pick_argmax(rows, score),
        "R2 solo confianza": lambda rows: pick_argmax(rows, lambda r: r["confidence"]),
        "R3 solo cobertura": lambda rows: pick_argmax(rows, lambda r: r["coverage"]),
        "R4 cob×conf×estabilidad": lambda rows: pick_argmax(rows, lambda r: score(r) * r["stability"]),
        f"R5 meseta superior p={p.get('plateau', 0.95)}": lambda rows: pick_plateau(rows, p.get("plateau", 0.95)),
        f"R6 estable tau={p.get('tau', 0.9)}": lambda rows: pick_stable(rows, p.get("tau", 0.9)),
        f"R7 R1 × corrección c={p.get('c', 1.3)}": lambda rows: min((r["scale"] for r in rows),
                                                                   key=lambda s: abs(s - p.get("c", 1.3) * pick_argmax(rows, score))),
    }


def dice_at(rows, s):
    return next(r["dice"] for r in rows if r["scale"] == s)


def evaluate(items, params=None):
    out = {}
    for name, f in rules(params).items():
        ds = [dice_at(it["rows"], f(it["rows"])) for it in items]
        out[name] = float(np.mean(ds))
    return out


def fit(items):
    best = {}
    for pl in (0.85, 0.9, 0.93, 0.95, 0.97):
        d = np.mean([dice_at(it["rows"], pick_plateau(it["rows"], pl)) for it in items])
        best.setdefault("plateau", (d, pl)) if "plateau" not in best else None
        if d > best["plateau"][0]:
            best["plateau"] = (d, pl)
    for tau in (0.8, 0.85, 0.9, 0.93, 0.95):
        d = np.mean([dice_at(it["rows"], pick_stable(it["rows"], tau)) for it in items])
        if "tau" not in best or d > best["tau"][0]:
            best["tau"] = (d, tau)
    for c in (1.0, 1.1, 1.2, 1.3, 1.4, 1.5):
        f = rules({"c": c})[f"R7 R1 × corrección c={c}"]
        d = np.mean([dice_at(it["rows"], f(it["rows"])) for it in items])
        if "c" not in best or d > best["c"][0]:
            best["c"] = (d, c)
    return {k: v[1] for k, v in best.items()}


def main():
    synth = [json.loads(l) for l in open(sys.argv[1], encoding="utf8") if l.strip()]
    subjects = sorted({it["subject"] for it in synth})
    factors = sorted({it["factor"] for it in synth}, reverse=True)
    print(f"{len(synth)} volúmenes sintéticos, sujetos {subjects}")
    oracle = np.mean([max(r["dice"] for r in it["rows"]) for it in synth])
    fixed = np.mean([dice_at(it["rows"], 1.0) for it in synth])
    print(f"\nReferencia: fija 1.0 = {fixed:.3f} | oráculo (mejor escala posible) = {oracle:.3f}")
    # leave-one-subject-out for parametrised rules
    loso = {}
    for s in subjects:
        train = [it for it in synth if it["subject"] != s]
        test = [it for it in synth if it["subject"] == s]
        prm = fit(train)
        res = evaluate(test, prm)
        for k, v in res.items():
            base = k.split(" p=")[0].split(" tau=")[0].split(" c=")[0]
            loso.setdefault(base, []).append((v, len(test), prm))
    print("\nDice medio por regla (parámetros ajustados dejando un sujeto fuera):")
    for k, v in loso.items():
        m = sum(a * n for a, n, _ in v) / sum(n for _, n, _ in v)
        print(f"  {k:<42} {m:.3f}   params {[p for *_, p in v][0] if 'R5' in k or 'R6' in k or 'R7' in k else ''}")
    print("\nPor factor (regla actual R0 / meseta R5 p fijado en todo / oráculo):")
    prm_all = fit(synth)
    print("  parámetros con todos los datos:", prm_all)
    for fct in factors:
        its = [it for it in synth if it["factor"] == fct]
        r = evaluate(its, prm_all)
        k5 = next(k for k in r if k.startswith("R5"))
        k0 = next(k for k in r if k.startswith("R0"))
        orc = np.mean([max(x["dice"] for x in it["rows"]) for it in its])
        best_s = np.mean([max(it["rows"], key=lambda x: x["dice"])["scale"] for it in its])
        f5 = rules(prm_all)[k5]
        f0 = rules(prm_all)[k0]
        print(f"  factor {fct:<5} R0 {r[k0]:.3f} (escala {np.mean([f0(it['rows']) for it in its]):.2f}) | "
              f"R5 {r[k5]:.3f} (escala {np.mean([f5(it['rows']) for it in its]):.2f}) | oráculo {orc:.3f} (escala {best_s:.2f})")
    if len(sys.argv) > 2:
        cases = [json.loads(l) for l in open(sys.argv[2], encoding="utf8") if l.strip()]
        print("\nCasos reales: escala elegida por la regla actual (R0) y por la meseta (R5):")
        f0 = list(rules(prm_all).values())[0]
        f5 = rules(prm_all)[next(k for k in rules(prm_all) if k.startswith("R5"))]
        for it in cases:
            print(f"  {it['series']:<40} R0 {f0(it['rows']):<5} R5 {f5(it['rows']):<5}")


if __name__ == "__main__":
    main()
