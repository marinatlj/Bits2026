"""Train a LoRA adapter on top of the frozen MuscleMap whole-body model.

Two data sources (can be combined):
  --pseudo DIR   Self-training / test-time adaptation on the hackathon cases. The frozen
                 multi-scale+flip ensemble is the teacher; only voxels where every variant
                 agrees and confidence >= --min-conf become targets (others ignored).
                 Data stays in RAM. RULES: the adapter is derived from case data, so it must
                 NOT be exported; by default it is written to $TMPDIR (use /dev/shm) and you
                 must delete it after the hackathon.
  --public DIR   Pairs <name>.nii.gz + <name>_dseg.nii.gz with MuscleMap label values
                 (public datasets / synthetic data). Adapters trained only on these can be kept.

Augmentations: intensity gamma/noise, left/right flip with label swap, random scale and
simulated fatty infiltration (random muscles brightened towards fat intensity, label kept),
so the adapter learns to recognise infiltrated muscles by shape and position.

Single GPU:    python train_adapter.py --pseudo "Muscle Decode/casos" --epochs 3
MareNostrum:   torchrun --nproc_per_node=4 train_adapter.py --pseudo /path/casos --epochs 20
"""
import argparse
import glob
import os
import sys
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))  # repo root
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from myolens.io_dicom import Volume, find_series, read_series  # noqa: E402
from myolens.lora import add_lora, lora_state, n_trainable  # noqa: E402
from myolens.segment import MuscleMapSegmenter, from_ras, to_ras  # noqa: E402

IGNORE = 255


def build_samples(seg: MuscleMapSegmenter, vols, labels_list, scales, conf=None, agree=None, min_conf=0.85):
    """Return list of (image2d at model grid, target2d channel-index, mirror flag ok)."""
    v2c = {int(v): i for i, v in enumerate(seg.channel_values)}
    lut = np.full(int(seg.channel_values.max()) + 1, IGNORE, np.int64)
    for v, i in v2c.items():
        lut[v] = i
    out = []
    for n, vol in enumerate(vols):
        arr, zooms, _ = to_ras(vol)
        lab, _, _ = to_ras(Volume(labels_list[n].astype(np.float32), vol.spacing, vol.affine))
        tgt = lut[lab.astype(np.int64)]
        if conf is not None:
            c, _, _ = to_ras(Volume(conf[n].astype(np.float32), vol.spacing, vol.affine))
            a, _, _ = to_ras(Volume(agree[n].astype(np.float32), vol.spacing, vol.affine))
            tgt[(c < min_conf) | (a < 0.999)] = IGNORE
        nz = arr[arr > 0]
        mean, std = float(nz.mean()), float(nz.std() + 1e-8)
        sc = scales[n]
        X, Y, Z = arr.shape
        tx = int(round(X * zooms[0] * sc / seg.pixdim[0]))
        ty = int(round(Y * zooms[1] * sc / seg.pixdim[1]))
        for z in range(Z):
            t2 = tgt[:, :, z]
            if (t2 != IGNORE).sum() < 50 or ((t2 != IGNORE) & (t2 > 0)).sum() < 20:
                continue
            im = torch.from_numpy(np.ascontiguousarray(arr[:, :, z])).float()[None, None]
            im = (im - mean) / std * (im > 0).float()
            im = F.interpolate(im, size=(tx, ty), mode="bilinear", align_corners=False)[0, 0]
            tt = F.interpolate(torch.from_numpy(np.ascontiguousarray(t2)).float()[None, None], size=(tx, ty), mode="nearest")[0, 0].long()
            out.append((im, tt))
    return out


def augment(im, tt, mirror_perm, roi=256, fat_aug=True):
    if torch.rand(1) < 0.5:  # left/right flip with label swap
        im, tt = torch.flip(im, [0]), torch.flip(tt, [0])
        valid = tt != IGNORE
        tt = tt.clone()
        tt[valid] = mirror_perm[tt[valid]]
    s = float(torch.empty(1).uniform_(0.85, 1.15))
    if abs(s - 1) > 0.01:
        size = (max(32, int(im.shape[0] * s)), max(32, int(im.shape[1] * s)))
        im = F.interpolate(im[None, None], size=size, mode="bilinear", align_corners=False)[0, 0]
        tt = F.interpolate(tt[None, None].float(), size=size, mode="nearest")[0, 0].long()
    # simulated fatty infiltration: brighten 0-3 random muscles towards the 98th percentile
    labs = [int(v) for v in torch.unique(tt) if 0 < v < IGNORE]
    if fat_aug and labs and torch.rand(1) < 0.6:
        hi = torch.quantile(im[im != 0].float(), 0.98) if (im != 0).any() else im.max()
        for v in np.random.choice(labs, size=min(len(labs), np.random.randint(1, 4)), replace=False):
            m = tt == int(v)
            grade = float(torch.empty(1).uniform_(0.3, 1.0))
            noise = torch.rand_like(im) < grade  # patchy 'moth-eaten' pattern
            im = torch.where(m & noise, im * (1 - grade) + hi * grade, im)
    im = im + 0.05 * torch.randn_like(im) * (im != 0)
    # random crop / pad to roi
    H, W = im.shape
    ph, pw = max(0, roi - H), max(0, roi - W)
    im = F.pad(im, (0, pw, 0, ph))
    tt = F.pad(tt, (0, pw, 0, ph), value=0)
    H, W = im.shape
    y0 = np.random.randint(0, H - roi + 1)
    x0 = np.random.randint(0, W - roi + 1)
    return im[y0:y0 + roi, x0:x0 + roi], tt[y0:y0 + roi, x0:x0 + roi]


def pseudo_samples(seg, paths, min_conf=0.85, log=print):
    """Teacher = frozen multi-scale+flip ensemble. Returns training slices (RAM only)."""
    vols, labs, confs, agrs, scales = [], [], [], [], []
    for p in paths:
        v = read_series(p)
        r = seg.segment(v, tta=True, scales="auto")
        vols.append(v), labs.append(r["labels"]), confs.append(r["confidence"]), agrs.append(r["tta_agree"])
        scales.append(r["scales"][1])
        log(f"pseudo-labels {os.path.relpath(p)} scale={r['scales'][1]}")
    return build_samples(seg, vols, labs, scales, confs, agrs, min_conf)


def public_samples(seg, folder):
    import nibabel as nib
    pv, pl = [], []
    for f in sorted(glob.glob(os.path.join(folder, "*_dseg.nii.gz"))):
        im = nib.load(f.replace("_dseg", ""))
        lb = nib.load(f)
        pv.append(Volume(np.asarray(im.dataobj, np.float32).transpose(2, 1, 0), im.header.get_zooms()[:3], im.affine))
        pl.append(np.asarray(lb.dataobj).astype(np.int32).transpose(2, 1, 0))
    return build_samples(seg, pv, pl, [1.0] * len(pv))


def train_lora(seg, samples, epochs=3, lr=1e-4, batch=4, rank=8, fat_aug=True, ddp=False,
               log=print, seed=0):
    """Wrap seg.net with LoRA (in place) and train it. Returns the (possibly DDP) net."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    net = seg.net
    nw = add_lora(net, rank=rank)
    net.to(seg.device).train()
    if ddp:
        net = torch.nn.parallel.DistributedDataParallel(net, device_ids=[seg.device.index])
    params = [p for p in net.parameters() if p.requires_grad]
    log(f"LoRA on {nw} convs, trainable params {n_trainable(net):,}, slices {len(samples)}")
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda", enabled=seg.device.type == "cuda")
    perm = seg.mirror_perm.cpu()
    for ep in range(epochs):
        idx = np.random.permutation(len(samples))
        tl, nb, t0 = 0.0, 0, time.time()
        for b0 in range(0, len(idx), batch):
            bt = [augment(*samples[i], perm, seg.roi[0], fat_aug) for i in idx[b0:b0 + batch]]
            x = torch.stack([b[0] for b in bt])[:, None].to(seg.device)
            y = torch.stack([b[1] for b in bt]).to(seg.device)
            with torch.autocast(seg.device.type, enabled=seg.device.type == "cuda"):
                loss = F.cross_entropy(net(x).float(), y, ignore_index=IGNORE)
            opt.zero_grad()
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            tl += float(loss)
            nb += 1
        log(f"epoch {ep + 1}/{epochs} loss {tl / max(1, nb):.4f} ({time.time() - t0:.0f}s)")
    core = net.module if ddp else net
    core.eval()
    seg.net = core
    return core


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo", help="case root for self-training (data stays in RAM)")
    ap.add_argument("--public", help="dir with *.nii.gz + *_dseg.nii.gz pairs")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--min-conf", type=float, default=0.85)
    ap.add_argument("--no-fat-aug", action="store_true")
    ap.add_argument("--max-series", type=int, default=0, help="limit for quick tests")
    ap.add_argument("--out", default=os.path.join(tempfile.gettempdir(), "md_adapter.pt"))
    a = ap.parse_args()

    ddp = "LOCAL_RANK" in os.environ
    if ddp:
        dist.init_process_group("nccl")
        rank, world = dist.get_rank(), dist.get_world_size()
        torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
        dev = f"cuda:{os.environ['LOCAL_RANK']}"
    else:
        rank, world, dev = 0, 1, None
    log = (lambda m: print(m, flush=True)) if rank == 0 else (lambda m: None)
    seg = MuscleMapSegmenter(device=dev)
    samples = []
    if a.pseudo:
        paths = find_series(a.pseudo)
        if a.max_series:
            paths = paths[:a.max_series]
        samples += pseudo_samples(seg, paths[rank::world], a.min_conf, log)  # each rank its share
    if a.public:
        samples += public_samples(seg, a.public)
    net = train_lora(seg, samples, a.epochs, a.lr, a.batch, a.rank, not a.no_fat_aug, ddp, log)
    if rank == 0:
        torch.save(lora_state(net, a.rank), a.out)
        print("adapter saved to", a.out, "(case-derived: do NOT export; delete after the hackathon)" if a.pseudo else "")
    if ddp:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
