"""In-memory inference backends.

* MuscleMapSegmenter: MuscleMap whole-body 2-D UNet (MIT code), re-implemented around
  arrays so nothing touches the disk. Returns labels, per-voxel confidence and a
  left/right flip test-time-augmentation (TTA) agreement map.
* totalseg_crosscheck: TotalSegmentator `total_mr` (Apache-2.0) as an independent second
  opinion for the structures both models share.
"""
from __future__ import annotations

import gc
import json
import os
import shutil
import tempfile
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from nibabel.orientations import apply_orientation, axcodes2ornt, io_orientation, ornt_transform

from .io_dicom import Volume, to_nifti
from .labels import LabelTable

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MM_DIR = ROOT / "third_party" / "MuscleMap" / "scripts" / "models" / "wholebody"


def _latest_model_dir(base: Path) -> Path:
    cands = sorted(p for p in base.iterdir() if p.is_dir() and any(p.glob("*.pth")))
    if not cands:
        raise FileNotFoundError(f"No MuscleMap weights under {base}")
    return cands[-1]


def to_ras(vol: Volume):
    """Return (array in RAS ijk order, zooms, inverse orientation transform)."""
    arr = vol.data.transpose(2, 1, 0)
    ornt = io_orientation(vol.affine)
    ras = axcodes2ornt("RAS")
    fwd = ornt_transform(ornt, ras)
    inv = ornt_transform(ras, ornt)
    zooms = np.sqrt((vol.affine[:3, :3] ** 2).sum(0))
    zooms_ras = zooms[np.argsort(fwd[:, 0])]  # output axis k <- input axis with fwd[i,0]==k
    return apply_orientation(arr, fwd), zooms_ras, inv


def from_ras(arr_ras: np.ndarray, inv) -> np.ndarray:
    """RAS ijk array -> SimpleITK order (z, y, x)."""
    return np.ascontiguousarray(apply_orientation(arr_ras, inv).transpose(2, 1, 0))


class MuscleMapSegmenter:
    def __init__(self, model_dir: str | Path | None = None, device: str | None = None,
                 overlap: float = 0.5, adapter_state: dict | None = None,
                 scales: tuple | str = "auto"):
        from monai.networks.layers import Norm
        from monai.networks.nets import UNet

        model_dir = Path(model_dir) if model_dir else _latest_model_dir(DEFAULT_MM_DIR)
        pth = next(model_dir.glob("*.pth"))
        cfg = json.loads(next(model_dir.glob("*.json")).read_text())
        self.config = cfg
        self.version = cfg["model"].get("version")
        self.model_file = pth.name
        m = cfg["model"]
        self.roi = tuple(cfg["parameters"]["roi_size"])
        self.pixdim = tuple(cfg["parameters"]["pix_dim"][:2])
        self.table = LabelTable(cfg["labels"])
        self.channel_values = np.array([0] + self.table.values, dtype=np.int32)
        net = UNet(spatial_dims=m["spatial_dims"], in_channels=m["in_channels"],
                   out_channels=m["out_channels"], channels=m["channels"], act=m["act"],
                   strides=m["strides"], num_res_units=m["num_res_units"], norm=Norm.INSTANCE)
        net.load_state_dict(torch.load(pth, map_location="cpu", weights_only=True))
        if adapter_state is not None:  # optional LoRA adapter, see train_adapter.py
            from .lora import add_lora, load_lora
            add_lora(net, rank=adapter_state.get("rank", 8))
            load_lora(net, adapter_state)
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.net = net.to(self.device).eval()
        self.overlap = overlap
        self.scales = scales  # >1 magnifies small (paediatric) anatomy before inference
        # channel permutation that swaps left/right (for the flip TTA)
        perm = list(range(len(self.channel_values)))
        idx = {v: i for i, v in enumerate(self.channel_values)}
        for i, v in enumerate(self.channel_values[1:], start=1):
            perm[i] = idx[self.table.mirror(int(v))]
        self.mirror_perm = torch.tensor(perm, device=self.device)

    # ------------------------------------------------------------------ core
    def _predict_probs(self, x: torch.Tensor) -> torch.Tensor:
        """x: (B,1,H,W) at model spacing, normalised. Returns softmax (B,C,H,W)."""
        from monai.inferers import sliding_window_inference
        H, W = x.shape[-2:]
        ph, pw = max(0, self.roi[0] - H), max(0, self.roi[1] - W)
        xp = F.pad(x, (0, pw, 0, ph))
        amp = torch.autocast("cuda") if self.device.type == "cuda" else torch.autocast("cpu", enabled=False)
        with torch.no_grad(), amp:
            logits = sliding_window_inference(xp, self.roi, sw_batch_size=4, predictor=self.net,
                                              overlap=self.overlap, mode="gaussian")
        return torch.softmax(logits.float()[..., :H, :W], dim=1)

    # Scale-selection rule, validated on "synthetic children" (MyoSegmenTUM adults with manual
    # masks shrunk to pediatric size, tools/scale_study.py + tools/scale_rules.py):
    #   argmax  : highest score                                   -> Dice 0.759 (previous default)
    #   plateau : LARGEST scale whose score >= PLATEAU_P x best   -> Dice 0.781 (oracle 0.791)
    # The score is flat near the optimum and argmax sits on the small side of that plateau,
    # systematically under-magnifying small children. PLATEAU_P was fitted leave-one-subject-out.
    SCALE_CANDIDATES = (1.0, 1.25, 1.5, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.5)
    SCALE_RULE = "argmax"   # default kept until the plateau rule is confirmed on real cases
    PLATEAU_P = 0.85

    def choose_scale(self, vol: Volume, candidates=None, every: int = 3, rule: str | None = None,
                     plateau_p: float | None = None, progress=None) -> tuple[float, list]:
        """Pick the magnification that best fits this child's body size.

        Score = (fraction of the body mask covered by labels) x (mean confidence), computed
        on every `every`-th slice. Rule 'plateau' picks the largest scale within PLATEAU_P of the
        best score; 'argmax' the best score. The table (with the chosen row flagged) is shown to
        the user for transparency."""
        candidates = candidates or self.SCALE_CANDIDATES
        rule = rule or self.SCALE_RULE
        p = plateau_p if plateau_p is not None else self.PLATEAU_P
        from scipy import ndimage
        from skimage.filters import threshold_otsu
        sub = Volume(data=vol.data[::every], spacing=vol.spacing, affine=vol.affine, name=vol.name)
        t = threshold_otsu(sub.data)
        body = np.stack([ndimage.binary_fill_holes(ndimage.binary_closing(x > 0.5 * t, iterations=3))
                         for x in sub.data])
        rows = []
        for sc in candidates:
            r = self.segment(sub, tta=False, scales=(sc,))
            if progress:
                progress((len(rows) + 1) / len(candidates))
            lab = r["labels"] > 0
            cov = float((lab & body).sum() / max(1, body.sum()))
            cf = float(r["confidence"][lab].astype(np.float32).mean()) if lab.any() else 0.0
            rows.append({"scale": sc, "coverage": round(cov, 3), "confidence": round(cf, 3),
                         "n_labels": int(len(np.unique(r["labels"])) - 1), "score": round(cov * cf, 4)})
        top = max(r["score"] for r in rows)
        if rule == "argmax":
            best = max(rows, key=lambda r: r["score"])["scale"]
        else:
            best = max(r["scale"] for r in rows if r["score"] >= p * top)
        for r in rows:
            r["chosen"] = r["scale"] == best
            r["within_plateau"] = r["score"] >= p * top
        return best, rows

    def segment(self, vol: Volume, tta: bool = True, batch: int | None = None, progress=None,
                scales: tuple | str | None = None) -> dict:
        """Multi-scale (+ optional left/right flip) ensemble.

        The adult-trained model under-segments small children at the nominal 1 mm grid, so
        each slice is also magnified (scales > 1). Softmax maps of every variant are averaged
        at native resolution; `agreement` is the fraction of variants whose own argmax equals
        the final label (a per-voxel uncertainty measure)."""
        if batch is None:
            batch = max(1, int(os.environ.get("MD_BATCH", "4")))
        scales = scales or self.scales
        scale_table = None
        search_share = 0.4 if scales == "auto" else 0.0
        if scales == "auto":
            report_search = (lambda fraction: progress(search_share * fraction)) if progress else None
            best, scale_table = self.choose_scale(vol, progress=report_search)
            scales = (round(best * 0.9, 3), best, round(best * 1.1, 3))
        scales = tuple(scales)
        arr, zooms, inv = to_ras(vol)
        X, Y, Z = arr.shape
        nz = arr[arr > 0]
        mean, std = float(nz.mean()), float(nz.std() + 1e-8)
        lab = np.zeros((X, Y, Z), np.int32)
        conf = np.zeros((X, Y, Z), np.float16)
        agree = np.zeros((X, Y, Z), np.float16)
        n_var = len(scales) * (2 if tta else 1)
        for z0 in range(0, Z, batch):
            zs = list(range(z0, min(Z, z0 + batch)))
            sl0 = torch.from_numpy(np.stack([arr[:, :, z] for z in zs])[:, None]).float().to(self.device)
            sl0 = (sl0 - mean) / std * (sl0 > 0).float()  # MONAI NormalizeIntensity(nonzero=True)
            acc, votes = None, []
            for sc in scales:
                tx = max(8, int(round(X * zooms[0] * sc / self.pixdim[0])))
                ty = max(8, int(round(Y * zooms[1] * sc / self.pixdim[1])))
                sl = F.interpolate(sl0, size=(tx, ty), mode="bilinear", align_corners=False)
                outs = [self._predict_probs(sl)]
                if tta:  # flip left/right (RAS axis 0) and swap paired labels back
                    pf = self._predict_probs(torch.flip(sl, dims=[2]))
                    outs.append(torch.flip(pf, dims=[2])[:, self.mirror_perm])
                for p in outs:
                    p = F.interpolate(p, size=(X, Y), mode="bilinear", align_corners=False)
                    votes.append(p.argmax(1))
                    acc = p if acc is None else acc + p
                del sl, outs
            acc /= n_var
            c, i = acc.max(1)
            ag = torch.stack([(v == i).float() for v in votes]).mean(0)
            for j, z in enumerate(zs):
                lab[:, :, z] = self.channel_values[i[j].cpu().numpy()]
                conf[:, :, z] = c[j].cpu().numpy().astype(np.float16)
                agree[:, :, z] = ag[j].cpu().numpy().astype(np.float16)
            if progress:
                progress(search_share + (1 - search_share) * min(Z, z0 + batch) / Z)
            del acc, votes, sl0
        if self.device.type == "cuda":
            torch.cuda.empty_cache()
        return {"labels": from_ras(lab, inv), "confidence": from_ras(conf, inv),
                "tta_agree": from_ras(agree, inv), "scales": scales, "n_variants": n_var,
                "scale_table": scale_table}


def _disable_totalseg_stats(home: Path):
    """Offline rule: TotalSegmentator posts run metadata to its server unless disabled."""
    cfg = home / "config.json"
    try:
        data = json.loads(cfg.read_text()) if cfg.exists() else {}
        if data.get("send_usage_stats", True):
            data["send_usage_stats"] = False
            data.setdefault("statistics_disclaimer_shown", True)
            cfg.parent.mkdir(parents=True, exist_ok=True)
            cfg.write_text(json.dumps(data, indent=4))
    except Exception as e:  # never block the analysis because of this
        print("could not disable TotalSegmentator usage stats:", e)


def totalseg_crosscheck(vol: Volume, device: str = "gpu", fast: bool = True, scale: float = 1.0) -> dict | None:
    """Run TotalSegmentator total_mr in memory. TotalSegmentator uses a temp directory
    internally; we point it to a private dir under TMPDIR and remove it afterwards."""
    try:
        from totalsegmentator.map_to_binary import class_map
        from totalsegmentator.python_api import totalsegmentator
    except Exception:
        return None
    os.environ.setdefault("TOTALSEG_HOME_DIR", str(ROOT / "models" / "totalseg"))
    _disable_totalseg_stats(Path(os.environ["TOTALSEG_HOME_DIR"]))
    tmp = tempfile.mkdtemp(prefix="md_ts_")
    old = tempfile.tempdir
    tempfile.tempdir = tmp
    try:
        nimg = to_nifti(vol)
        if scale != 1.0:  # same paediatric magnification trick: declare larger in-plane voxels
            aff = nimg.affine.copy()
            aff[:3, :2] *= scale
            nimg = type(nimg)(np.asarray(nimg.dataobj), aff)
        if device == "gpu" and not torch.cuda.is_available():
            device = "cpu"
        img = totalsegmentator(nimg, None, task="total_mr", fast=fast, quiet=True,
                               device=device, ml=True, skip_saving=True)
        arr = np.asarray(img.dataobj).astype(np.int16).transpose(2, 1, 0)
    except Exception as e:  # keep the main pipeline alive
        print("TotalSegmentator cross-check failed:", type(e).__name__, e)
        return None
    finally:
        tempfile.tempdir = old
        shutil.rmtree(tmp, ignore_errors=True)
        gc.collect()
    return {"labels": np.ascontiguousarray(arr), "classes": class_map["total_mr"]}
