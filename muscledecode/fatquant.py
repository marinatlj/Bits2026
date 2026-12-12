"""Per-slice fat estimation on T1-weighted images, with internal references.

T1 has no absolute fat scale, so every slice is calibrated with two references from the same
image (the idea used by Marc's grading branch):
  * fat  F : subcutaneous fat, a 1.5-8 mm rim under the skin that carries no muscle label
  * lean L : healthy muscle intensity in that slice

Methods (all return a per-voxel fat estimate in [0, 1] for a muscle mask):
  threshold : 1 if I >= (L + F) / 2 else 0          -> share of 'bright' voxels (Marc's method)
  linear    : clip((I - L) / (F - L), 0, 1)          -> soft, partial-volume aware fat fraction
  gmm       : posterior of the bright component of a 2-class Gaussian mixture fitted to the
              slice's muscle + subcutaneous-fat intensities (MuscleMap-style, soft)
Lean reference options:
  pct35 : 35th percentile of the slice's reliable muscle voxels (Marc's choice)
  mode  : histogram mode of those voxels (the most frequent muscle intensity; robust while
          less than half of the muscle tissue is fat-replaced)
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

RIM_MM = (1.5, 8.0)
MIN_PIXELS = 30


def body_mask(image: np.ndarray) -> np.ndarray:
    finite = np.isfinite(image)
    if finite.sum() < MIN_PIXELS:
        return np.zeros(image.shape, bool)
    low, high = np.percentile(image[finite], (2, 98))
    fg = finite & (image > low + 0.12 * (high - low))
    return ndimage.binary_fill_holes(fg)


def references(image, labels2d, reliable, spacing_yx, lean="mode", fat_pct=80):
    """Return (L, F) for one slice, or None when the slice cannot be calibrated."""
    body = body_mask(image)
    if body.sum() < MIN_PIXELS:
        return None
    depth = ndimage.distance_transform_edt(np.pad(body, 1), sampling=spacing_yx)[1:-1, 1:-1]
    rim = body & (depth >= RIM_MM[0]) & (depth <= RIM_MM[1]) & (labels2d == 0)
    # keep away from the field-of-view border (cut limbs have no real skin there)
    H, W = image.shape
    yy = np.minimum(np.arange(H) + 1, H - np.arange(H))[:, None] * spacing_yx[0]
    xx = np.minimum(np.arange(W) + 1, W - np.arange(W))[None, :] * spacing_yx[1]
    rim &= depth < np.minimum(yy, xx)
    fat_vals = image[rim & np.isfinite(image)]
    mus_vals = image[reliable & body & np.isfinite(image)]
    if min(fat_vals.size, mus_vals.size) < MIN_PIXELS:
        return None
    F = float(np.percentile(fat_vals, fat_pct))
    if lean == "pct35":
        L = float(np.percentile(mus_vals, 35))
    elif lean.startswith("pct"):
        L = float(np.percentile(mus_vals, int(lean[3:])))
    elif lean == "lowmode":  # most frequent intensity among the darker half of the muscle voxels
        low = mus_vals[mus_vals <= np.median(mus_vals)]
        hist, edges = np.histogram(low, bins=48)
        hist = ndimage.gaussian_filter1d(hist.astype(float), 1.5)
        i = int(np.argmax(hist))
        L = float(0.5 * (edges[i] + edges[i + 1]))
    elif lean == "least":  # the least affected muscle of the slice (lowest median), like a reader would
        meds = []
        for v in np.unique(labels2d[reliable & body]):
            if v == 0:
                continue
            x = image[(labels2d == v) & reliable & body & np.isfinite(image)]
            if x.size >= MIN_PIXELS:
                meds.append((float(np.median(x)), x))
        if not meds:
            return None
        L = float(np.percentile(min(meds, key=lambda t: t[0])[1], 35))
    else:  # histogram mode of the muscle pool (Gaussian-smoothed histogram)
        hist, edges = np.histogram(mus_vals, bins=64, range=(np.percentile(mus_vals, 1), np.percentile(mus_vals, 99)))
        hist = ndimage.gaussian_filter1d(hist.astype(float), 1.5)
        i = int(np.argmax(hist))
        L = float(0.5 * (edges[i] + edges[i + 1]))
    if F - L <= 0.15 * (np.percentile(image[body], 98) - np.percentile(image[body], 2)):
        return None  # not enough muscle/fat contrast to grade
    return L, F, rim


def voxel_fat(image, mask, L, F, method="linear", gmm_pool=None, cut=0.5, erode=0):
    if erode:  # measure the muscle interior only: border voxels mix with fascia / perimuscular fat
        core = ndimage.binary_erosion(mask, iterations=erode)
        if core.sum() >= max(10, 0.3 * mask.sum()):
            mask = core
    vals = image[mask]
    vals = vals[np.isfinite(vals)]
    if method == "threshold":
        return (vals >= L + cut * (F - L)).astype(np.float32)
    if method == "linear":
        return np.clip((vals - L) / (F - L), 0, 1).astype(np.float32)
    if method == "gmm":
        from sklearn.mixture import GaussianMixture
        pool = gmm_pool.reshape(-1, 1)
        g = GaussianMixture(2, means_init=[[L], [F]], random_state=0, max_iter=200).fit(pool)
        hi = int(np.argmax(g.means_.ravel()))
        return g.predict_proba(vals.reshape(-1, 1))[:, hi].astype(np.float32)
    raise ValueError(method)

