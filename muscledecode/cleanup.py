"""Anatomical clean-up of the label map: 'a muscle is one continuous piece in each slice'.

For every label in every slice the largest connected piece is kept, together with any other
piece at least KEEP_FRACTION of its size (some muscles legitimately appear in two pieces).
Smaller stray pieces are handed to the label that surrounds them (majority of a 1-pixel ring);
if they only touch background they are removed. Confidence/agreement maps are left untouched.
"""
from __future__ import annotations

import numpy as np
from scipy import ndimage

KEEP_FRACTION = 0.3


def clean_labels(labels: np.ndarray, keep_fraction: float = KEEP_FRACTION) -> tuple[np.ndarray, dict]:
    out = labels.copy()
    n_pieces = n_vox = 0
    struct = ndimage.generate_binary_structure(2, 1)
    for k in range(out.shape[0]):
        sl = out[k]
        for v in np.unique(sl):
            if v == 0:
                continue
            cc, n = ndimage.label(sl == v, structure=struct)
            if n <= 1:
                continue
            sizes = np.bincount(cc.ravel())[1:]
            big = sizes.max()
            for i, size in enumerate(sizes, start=1):
                if size >= keep_fraction * big:
                    continue
                piece = cc == i
                ring = ndimage.binary_dilation(piece, structure=struct) & ~piece
                neigh = sl[ring]
                neigh = neigh[(neigh != v) & (neigh != 0)]
                new = np.bincount(neigh).argmax() if neigh.size else 0
                sl[piece] = new
                n_pieces += 1
                n_vox += int(size)
    return out, {"stray_pieces_reassigned": n_pieces, "voxels_reassigned": n_vox,
                 "voxel_fraction": round(n_vox / max(1, int((labels > 0).sum())), 4)}
