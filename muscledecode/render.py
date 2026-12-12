"""Render overlays to in-memory PNG (base64) so the viewer never writes image files."""
from __future__ import annotations

import base64
import colorsys
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import find_boundaries


def label_color(v: int) -> tuple[int, int, int]:
    h = (v * 0.61803398875) % 1.0
    r, g, b = colorsys.hsv_to_rgb(h, 0.85, 1.0)
    return int(r * 255), int(g * 255), int(b * 255)


def _gray(sl: np.ndarray, lo: float, hi: float) -> np.ndarray:
    g = np.clip((sl - lo) / max(1e-6, hi - lo), 0, 1)
    return (g * 255).astype(np.uint8)


def _font(size: int):
    for f in ("arial.ttf", "DejaVuSans.ttf"):
        try:
            return ImageFont.truetype(f, size)
        except OSError:
            pass
    return ImageFont.load_default()


def render_slice(img2d, lab2d, table, *, window=None, alpha=0.35, contours=True,
                 numbers: dict | None = None, highlight: int | None = None,
                 grid_n: int = 0, grid_cells: list | None = None, scale: int = 2,
                 uncertain2d=None, mask_bones=False, fat_signal2d=None, recovered2d=None,
                 orientation: tuple[str, str] | None = None) -> str:
    """Return a data-URI PNG. `numbers` maps label -> short id drawn at its centroid."""
    finite = np.isfinite(img2d)
    lo, hi = window or (np.percentile(img2d[finite], (1, 99.5)) if finite.any() else (0, 1))
    g = _gray(np.where(finite, img2d, lo), lo, hi)
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    lab = lab2d.copy()
    if mask_bones:
        for v in np.unique(lab):
            if v and table.is_bone(int(v)):
                lab[lab == v] = 0
    vals = [int(v) for v in np.unique(lab) if v]
    for v in vals:
        m = lab == v
        c = np.array(label_color(v), np.float32)
        a = alpha * (2.0 if v == highlight else (0.4 if highlight else 1.0))
        rgb[m] = rgb[m] * (1 - a) + c * a
    if fat_signal2d is not None:
        rgb[fat_signal2d] = (255, 190, 30)
    if contours:
        b = find_boundaries(lab, mode="inner")
        for v in vals:
            mb = b & (lab == v)
            rgb[mb] = (255, 255, 255) if v == highlight else label_color(v)
    if uncertain2d is not None:
        disagreement = np.clip(uncertain2d, 0, 1)
        intensity = disagreement[..., None] * (lab > 0)[..., None]
        heat = np.stack([np.full_like(g,255), 210*(1-disagreement), 25*disagreement], -1)
        rgb = rgb*(1-intensity) + heat*intensity
    if recovered2d is not None:
        rgb[find_boundaries(recovered2d, mode="inner")] = (0, 225, 255)
    im = Image.fromarray(rgb.clip(0, 255).astype(np.uint8)).resize(
        (img2d.shape[1] * scale, img2d.shape[0] * scale), Image.NEAREST)
    d = ImageDraw.Draw(im)
    H, W = img2d.shape
    if grid_n:
        f = _font(9 * scale // 2 + 4)
        ys = np.linspace(0, H, grid_n + 1) * scale
        xs = np.linspace(0, W, grid_n + 1) * scale
        for y in ys:
            d.line([(0, y), (W * scale, y)], fill=(255, 255, 0), width=1)
        for x in xs:
            d.line([(x, 0), (x, H * scale)], fill=(255, 255, 0), width=1)
        for c in grid_cells or []:
            d.text((xs[c["col"]] + 2, ys[c["row"]] + 1), c["cell"], fill=(255, 255, 0), font=f)
    if numbers:
        f = _font(7 * scale)
        for v in vals:
            if v not in numbers:
                continue
            com = ndimage.center_of_mass(lab == v)
            y, x = com[0] * scale, com[1] * scale
            t = str(numbers[v])
            d.text((x, y), t, fill=(0, 0, 0), font=f, anchor="mm", stroke_width=3, stroke_fill=(255, 255, 255))
    if orientation is not None:
        x_axis, y_axis = orientation
        f = _font(max(7, round(min(H, W) * 0.035)) * scale)
        style = dict(fill=(255, 255, 255), font=f, stroke_width=scale, stroke_fill=(0, 0, 0))
        margin = 3 * scale
        if x_axis in ("L", "R"):
            left, right = ("I", "D") if x_axis == "R" else ("D", "I")
            d.text((margin, H * scale - margin), left, anchor="lb", **style)
            d.text((W * scale - margin, H * scale - margin), right, anchor="rb", **style)
        elif y_axis in ("L", "R"):
            top, bottom = ("I", "D") if y_axis == "R" else ("D", "I")
            d.text((margin, margin), top, anchor="lt", **style)
            d.text((margin, H * scale - margin), bottom, anchor="lb", **style)
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
