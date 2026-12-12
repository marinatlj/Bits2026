"""Audit the public two-adult archive only. Never pass challenge cases."""
import argparse
import io
from pathlib import Path
import sys
import tempfile
import zipfile


import numpy as np
import pydicom
from scipy.stats import spearmanr

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from muscledecode import grading as g
from muscledecode.analysis import MIN_AREA_MM2
from muscledecode.myosegmentum import REFERENCE_CSV, GROUP_CODES, SIDES, load_reference, load_stack


def proxy(q, prefix, stack, data):
    # Raw Dixon signals by stored frame index. Deliberately separate from the
    # T1 pipeline: neither geometric registration nor T1 contrast is guaranteed.
    def raw(kind):
        name = f"{prefix}/ImageData/{prefix}_{kind}/{prefix}_{kind}_stack{stack}.dcm"
        return pydicom.dcmread(io.BytesIO(q.read(name))).pixel_array.astype(np.float32)
    water, fat = raw("WATER"), raw("FAT")
    labels, vol = data["labels"], data["volume"]
    if water.shape != labels.shape or fat.shape != labels.shape:
        raise ValueError("Incompatible dimensions")
    signal = water + fat
    ids = sorted(int(i) for i in np.unique(labels) if i)
    masks = labels > 0
    calibration = [g._slice_threshold(x, lab, m, vol.spacing[:2][::-1])
                   for x, lab, m in zip(signal, labels, masks)]
    rows = []
    for label in ids:
        ref = next(r for r in data["rows"] if r["label"] == label)
        m = labels == label
        if m.sum() != ref["voxels"]:
            raise ValueError("Overlapping manual masks: do not use merged labels")
        area = m.sum(axis=(1,2))
        cuts = np.flatnonzero(area * np.prod(vol.spacing[:2]) >= MIN_AREA_MM2)
        evidence = []
        for k in cuts:
            mask = m[k]
            if mask[[0,-1]].any() or mask[:,[0,-1]].any():
                continue
            row = g._measure_slice(signal[k], mask, int(area[k]), k, calibration[k])
            if row:
                evidence.append(row)
        if not len(cuts) or len(cuts) < g.MIN_SLICE_COVERAGE * (cuts[-1]-cuts[0]+1):
            print("Cobertura discontinua", ref["group"], ref["side"],len(cuts))
            continue
        est = g._estimate(evidence, int(area[cuts].sum()), 2)
        if est["grade"] is None:
            print("Cobertura insuficiente",ref["group"],ref["side"],len(evidence),"/",len(cuts),"calibrados",sum(calibration[k] is not None for k in cuts))
        if est["grade"] is not None:
            rows.append((ref["group"], ref["mean"], est["grade"], est["bright_pct"],bool(est["sensitivity"]),est["core_pct"]))
    return rows


def summarize(rows):
    if not rows:
        print("Sin estimaciones")
        return
    _, ff, grades, bright, flagged, core = zip(*rows)
    print("Revisar estabilidad",sum(flagged),"/",len(rows))
    def rho(x):
        return round(float(spearmanr(ff, x).statistic), 3) if len(set(x))>1 and len(set(ff))>1 else None
    print("Evaluables",len(rows),"grados 0–4",np.bincount(grades,minlength=5),
          "Spearman grado vs FF",rho(grades),"señal vs FF",rho(bright), "interior vs FF",rho(core) if None not in core else None)
    for group in GROUP_CODES:
        subset = [r[1:4] for r in rows if r[0]==group]
        if subset:
            print(group, "FF, grado y señal medios", np.round(np.mean(subset, axis=0),2))


def main(path, experiment):
    with zipfile.ZipFile(path) as outer, tempfile.TemporaryDirectory(prefix="public_dixon_") as folder:
        root = Path(folder)
        (root/REFERENCE_CSV).write_bytes(outer.read(REFERENCE_CSV))
        refs = load_reference(root)
        if set(refs) != {(s,k) for s,n in [("HV015_1",2),("P001_1",3)] for k in range(1,n+1)}:
            raise ValueError("Se esperaba el paquete público de dos adultos y cinco bloques")
        all_rows, estimates = [], {}
        for subject, archive in [("HV015_1","MuscleDecode-HV015_1.zip"),("P001_1","MuscleDecode-MyoSegmenTUM-P001_1.zip")]:
            estimates[subject] = []
            with zipfile.ZipFile(io.BytesIO(outer.read(archive))) as q:
                for s,k in sorted(refs):
                    if s != subject:
                        continue
                    series = s+"_FATFRACTION"
                    names = [f"{s}/ImageData/{series}/{series}_stack{k}.nii"]
                    names += [f"{s}/SegmentationMasks/{s}_stack{k}_{side}_{group}.mha"
                              for side,_ in SIDES.values() for group in GROUP_CODES.values()]
                    for name in names:
                        target = root/name
                        target.parent.mkdir(parents=True, exist_ok=True)
                        target.write_bytes(q.read(name))
                    data = load_stack(root,s,k,refs[s,k])
                    rows = data["rows"]
                    print("Máximo ajustado por bloque",round(max(100*r["adjusted"]/r["voxels"] for r in rows),2))
                    all_rows.extend(rows)
                    print(s,k,"coincidencias",sum(r["matches_csv"] for r in rows),"/",len(rows))
                    if experiment:
                        estimates[s].extend(proxy(q,s,k,data))
                    del data
        matches = sum(r["matches_csv"] for r in all_rows)
        print("CSV",matches,"/ 40, error máximo (pp)",max(max(abs(r["mean_delta"]),abs(r["median_delta"])) for r in all_rows))
        print("Ajuste a 0–100 %, máximo por máscara",max(100*r["adjusted"]/r["voxels"] for r in all_rows))
        if experiment:
            print("Exploración por índice con señal Dixon sumada y máscaras manuales. No valida T1.")
            for s, rows in estimates.items():
                print(s)
                summarize(rows)
        return int(matches!=40)


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("zip",type=Path)
    parser.add_argument("--proxy",action="store_true",help="Exploración sin garantía de registro físico")
    args=parser.parse_args()
    raise SystemExit(main(args.zip,args.proxy))
