"""Render overlays to in-memory PNG (base64) so the viewer never writes image files."""
from __future__ import annotations

import base64
import colorsys
import io

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy import ndimage
from skimage.segmentation import find_boundaries


PALETTES = {
    "Estándar": ("55BFFF", "A69BFF", "36D7BB", "F58BAB", "73DBFF", "C4DC75"),
    "Protanopia": ("49AFFF", "FFE377", "8475DA", "FFFADA", "38D6FF", "CC924B"),
    "Deuteranopia": ("49C5FF", "FFD066", "8577EF", "BDEFFF", "F39450", "FCF6B1"),
    "Tritanopia": ("39DCCF", "FF878B", "9AFCED", "C96491", "49A5B6", "FFD2D0"),
}


def label_color(v: int, palette=None) -> tuple[int, int, int]:
    if palette:
        colors = PALETTES[palette]
        return tuple(bytes.fromhex(colors[(v - 1) % len(colors)]))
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
                 uncertain2d=None, mask_bones=False, fat2d=None, palette=None) -> str:
    """Return a data-URI PNG. `numbers` maps label -> short id drawn at its centroid."""
    lo, hi = window or (np.percentile(img2d, 1), np.percentile(img2d, 99.5))
    g = _gray(img2d, lo, hi)
    rgb = np.stack([g] * 3, -1).astype(np.float32)
    lab = lab2d.copy()
    if mask_bones:
        for v in np.unique(lab):
            if v and table.is_bone(int(v)):
                lab[lab == v] = 0
    vals = [int(v) for v in np.unique(lab) if v]
    colors = {v: label_color((numbers or {}).get(v, v) if palette else v, palette) for v in vals}
    for v in vals:
        m = lab == v
        c = np.array(colors[v], np.float32)
        a = alpha * (2.0 if v == highlight else (0.4 if highlight else 1.0))
        rgb[m] = rgb[m] * (1 - a) + c * a
    if contours:
        b = find_boundaries(lab, mode="inner")
        for v in vals:
            mb = b & (lab == v)
            rgb[mb] = (255, 255, 255) if v == highlight else colors[v]
    if fat2d is not None:  # voxels counted as fatty for the highlighted muscle
        rgb[fat2d] = (255, 93, 128) if palette == "Tritanopia" else (255, 190, 24)
    if uncertain2d is not None:  # hatch low-agreement voxels
        hatch = np.zeros_like(uncertain2d, bool)
        hatch[::3, :] = True
        rgb[uncertain2d & hatch & (lab > 0)] = (255, 255, 255)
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
    f = _font(8 * scale)
    d.text((6, H * scale - 8 * scale - 6), "D (paciente)", fill=(255, 255, 255), font=f)
    d.text((W * scale - 6, H * scale - 8 * scale - 6), "I", fill=(255, 255, 255), font=f, anchor="ra")
    buf = io.BytesIO()
    im.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
