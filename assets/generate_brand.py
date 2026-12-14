"""Generate the visual brand suite for hyperbox (pure-Rust GBDT engine).

Brand emblem: "3/4 Open-H Hyperbox" -- a precision-milled 3D/4D titanium box turned 20 degrees
on its vertical axis, framing a wide-open negative-space H portal punched clean through its
center with a vivid forged-vermilion upper chamber flush against the top rail and a
machined-titanium lower chamber. Both the static SVG marks and the 10-second animated loop
project the exact same 3D solid geometry and titanium + forged-vermilion palette.

Generates in assets/:
  - hyperbox-icon.{svg,png}                  (512x512 dark rounded app/crate icon)
  - hyperbox-mark-dark.svg                   (transparent standalone mark, dark bg)
  - hyperbox-mark-light.svg                  (transparent standalone mark, light bg)
  - hyperbox-mark-mono.svg                   (solid-black monochrome evenodd mark)
  - hyperbox-favicon-{16,24,32}.{svg,png}    (high-contrast optical favicon variants)
  - hyperbox-banner-dark.{svg,png}           (1280x360 GitHub dark README banner)
  - hyperbox-banner-light.{svg,png}          (1280x360 GitHub light README banner)
  - hyperbox-banner-{dark,light}-preview.png (composited on #0D1117 / #FFFFFF)
  - hyperbox-social.{svg,png}                (1280x640 GitHub / X social preview)
  - hyperbox-favicon-qa.png                  (fair 5-background QA sheet)
  - hyperbox-loop.{mp4,webp,gif}             (10.0s seamless box->square->6D->bagging->flat-H->3D loop)
  - hyperbox-loop-contact.png                (10-beat animation inspection sheet)

Run:
  uv run --no-config --with numpy --with cairosvg --with pillow --with fonttools python3 assets/generate_brand.py
"""

from __future__ import annotations

import io
import itertools
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import cairosvg
import numpy as np
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.transformPen import TransformPen
from fontTools.ttLib import TTFont
from PIL import Image, ImageDraw

OUT_DIR = Path(__file__).resolve().parent
MONTSERRAT_BOLD_PATH = Path("/usr/share/fonts/julietaula-montserrat-fonts/Montserrat-Bold.otf")

WORDMARK = "hyperbox"
BANNER_TAGLINE = "Gradient-boosted trees in pure Rust. No tuning required."
SOCIAL_LINE_1 = "Gradient-boosted trees in pure Rust."
SOCIAL_LINE_2 = "Automatic ensembling without a tuning search."
SOCIAL_META = "No C++  /  Only rayon by default"

# Shared 3D solid geometry parameters (used identically by static SVG projection and 10s loop)
CAM_DIST = 6.2
HERO_YAW = math.radians(20.0)
Z_OUT = 0.28
Z_IN_BACK = 0.00
Z_IN_FRONT = 0.28
TOP_SEAM = 0.0  # flush against top rail everywhere (dark, light, favicons, and 10s loop)
FRONT_PERSP = CAM_DIST / (CAM_DIST - Z_OUT)

# Palette: Bright Anodized Titanium + Forged Vermilion (flush top, ~2.2:1-2.9:1 dark value split)
DARK_PAL = {
    "bg": "#0D1117",
    "social_bg": "#0D1117",
    "tile_top": "#161920",
    "tile_bot": "#0B0E13",
    "tile_stroke": "#282D37",
    "side_lit": "#E4E8EE",
    "front": "#A4ACB8",
    "inner_dark": "#14171C",
    "inner_deep": "#0C0E12",
    "copper_a": "#DE380B",
    "copper_b": "#B82605",
    "copper_deep": "#6E1502",
    "seam": TOP_SEAM,
    "text": "#F2F5F9",
    "muted": "#C4CBD6",
    "muted2": "#A9B2C0",
    "meta": "#8B95A5",
}

LIGHT_PAL = {
    "bg": "#FFFFFF",
    "side_lit": "#5E6672",
    "front": "#282D35",
    "inner_dark": "#12151A",
    "inner_deep": "#0A0C0F",
    "copper_a": "#E63B00",
    "copper_b": "#BD2900",
    "copper_deep": "#751600",
    "seam": 0.0,
    "text": "#11161D",
    "muted": "#46505E",
    "meta": "#5C6675",
}

FAVICON_DARK_PAL = {
    "side_lit": "#ECF0F5",
    "front": "#B0B8C4",
    "inner_dark": "#14171C",
    "inner_deep": "#0C0E12",
    "copper_a": "#E43E10",
    "copper_b": "#C02906",
    "copper_deep": "#751702",
    "seam": 0.0,
}

# Exact RGB tuples for the rasterized 10-second loop (100% cohesive with static dark palette)
BG_LOOP = (13, 17, 23)             # #0D1117
C_TI_BRIGHT = (228, 232, 238)      # #E4E8EE (lit near left 3D wall)
C_TI_MID = (164, 172, 184)         # #A4ACB8 (front titanium frame)
C_TI_SHADOW = (20, 23, 28)         # #14171C (recessed inner tunnel wall)
C_TI_DEEP = (12, 14, 18)           # #0C0E12 (deep interior shadow)
C_TI_WIRE = (196, 203, 214)        # #C4CBD6 (crisp titanium wireframe / cool bagging box)
C_TI_WIRE_DIM = (112, 120, 134)    # #707886 (secondary structural axis)
C_VERM_TOP = (252, 108, 56)        # #FC6C38 (vermilion highlight edge)
C_VERM_MAIN = (222, 56, 11)        # #DE380B (forged vermilion front)
C_VERM_DEEP = (110, 21, 2)         # #6E1502 (receding vermilion return)
C_VERM_GLOW = (242, 78, 30)        # #F24E1E (accent wireframe / 4th dim)

# 6D hypercube topology for animation
N_DIM = 6
VERTS_6D = np.array(list(itertools.product((-1.0, 1.0), repeat=N_DIM)), dtype=float)
EDGES_BY_DIM: list[list[tuple[int, int, int]]] = []
for _n in range(1, N_DIM + 1):
    _edges_n: list[tuple[int, int, int]] = []
    for _a in range(len(VERTS_6D)):
        if any(VERTS_6D[_a, _k] > 0 for _k in range(_n, N_DIM)):
            continue
        for _k in range(_n):
            if VERTS_6D[_a, _k] < 0:
                _b = _a + (1 << (N_DIM - 1 - _k))
                _edges_n.append((_a, _b, _k))
    EDGES_BY_DIM.append(_edges_n)

# Pure titanium + forged vermilion axis palette (zero baby-blue or rainbow!)
AXIS_COLORS = [
    (216, 222, 230),  # x: bright titanium
    (164, 172, 184),  # y: mid titanium
    (112, 120, 134),  # z: dark titanium
    (235, 64, 16),    # w (4th dim): vivid forged vermilion
    (255, 126, 76),   # u (5th dim): warm forged highlight
    (184, 192, 204),  # v (6th dim): brushed silver
]

# 6 crisp overlapping 4D bagging hyperboxes strictly in titanium + forged vermilion
BAG_BOXES = [
    (np.array([-0.82,  0.10, -0.20, -0.75]), np.array([ 0.15,  0.84,  0.82,  0.45]), C_VERM_MAIN, C_VERM_TOP, 4.30),
    (np.array([-0.15, -0.84, -0.82, -0.45]), np.array([ 0.82, -0.10,  0.25,  0.75]), C_TI_MID, C_TI_BRIGHT, 4.62),
    (np.array([-0.22,  0.02, -0.78,  0.05]), np.array([ 0.76,  0.78,  0.30,  0.90]), C_VERM_GLOW, (255, 166, 128), 4.94),
    (np.array([-0.86, -0.82, -0.30, -0.85]), np.array([ 0.08, -0.06,  0.74,  0.22]), C_TI_WIRE, C_TI_BRIGHT, 5.26),
    (np.array([-0.42, -0.36, -0.42,  0.22]), np.array([ 0.42,  0.48,  0.42,  0.94]), C_VERM_MAIN, C_VERM_TOP, 5.58),
    (np.array([-0.46, -0.48, -0.46, -0.94]), np.array([ 0.46,  0.34,  0.46, -0.20]), C_TI_MID, C_TI_WIRE, 5.90),
]


def clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else x)


def smoothstep(x: float) -> float:
    x = clamp01(x)
    return x * x * (3.0 - 2.0 * x)


def ease_in_out_cubic(x: float) -> float:
    x = clamp01(x)
    return 4 * x * x * x if x < 0.5 else 1 - pow(-2 * x + 2, 3) / 2


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def rgba(rgb: tuple[int, int, int], alpha: float) -> tuple[int, int, int, int]:
    return (rgb[0], rgb[1], rgb[2], int(round(clamp01(alpha) * 255)))


def rot_y(pts: np.ndarray, yaw: float) -> np.ndarray:
    c, s = math.cos(yaw), math.sin(yaw)
    out = pts.copy()
    out[:, 0] = c * pts[:, 0] + s * pts[:, 2]
    out[:, 2] = -s * pts[:, 0] + c * pts[:, 2]
    return out


def rot_x(pts: np.ndarray, pitch: float) -> np.ndarray:
    c, s = math.cos(pitch), math.sin(pitch)
    out = pts.copy()
    out[:, 1] = c * pts[:, 1] - s * pts[:, 2]
    out[:, 2] = s * pts[:, 1] + c * pts[:, 2]
    return out


def project_3d(pts: np.ndarray, scale: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    z = pts[:, 2]
    f = CAM_DIST / (CAM_DIST - z)
    return np.stack([cx + pts[:, 0] * scale * f, cy - pts[:, 1] * scale * f], axis=1), z


def lisi_plane(m: int, turn: float = 0.0, radius: float = 1.44) -> np.ndarray:
    P = np.zeros((3, N_DIM), dtype=float)
    for k in range(N_DIM):
        a = turn + m * k * math.pi / N_DIM
        P[0, k] = math.cos(a)
        P[1, k] = math.sin(a)
    norm = np.abs(P[:2]).sum(axis=1).max()
    return P * (radius / norm)


P_VIEWS = [
    lisi_plane(1, 0.14, 1.44),
    lisi_plane(5, 0.34, 1.44),
]


def hbox_defs(pal: dict, uid: str = "hb") -> str:
    """Local 128x128 userSpaceOnUse coordinates (NOT percentages!) so gradient renders identically in any SVG size."""
    return (
        f'<linearGradient id="{uid}_copper" x1="48" y1="24" x2="86" y2="58" gradientUnits="userSpaceOnUse">'
        f'<stop offset="0%" stop-color="{pal["copper_a"]}"/>'
        f'<stop offset="100%" stop-color="{pal["copper_b"]}"/>'
        f"</linearGradient>"
    )


def hbox_svg_body(
    pal: dict,
    uid: str = "hb",
    mono: bool = False,
    small: bool = False,
) -> str:
    """Project the exact 20-degree 3D Open-H Box (K3) into clean vector SVG in 128x128 viewBox."""
    outer_x = 0.77 if small else 0.76
    inner_x = 0.33 if small else 0.36
    bar_y = 0.17 if small else 0.16
    rail_y = 0.78
    seam = 0.0 if (mono or small) else float(pal.get("seam", 0.0))
    acc_top_y = rail_y - seam

    scale = 49.0
    cx = 64.5
    cy = 64.0

    def p2s(pts3: np.ndarray) -> str:
        r = rot_y(pts3, HERO_YAW)
        p2, _ = project_3d(r, scale, cx, cy)
        return " ".join(f"{float(x):.2f},{float(y):.2f}" for x, y in p2)

    def path_loop(pts3: np.ndarray) -> str:
        r = rot_y(pts3, HERO_YAW)
        p2, _ = project_3d(r, scale, cx, cy)
        segs = [f"M{float(p2[0, 0]):.2f},{float(p2[0, 1]):.2f}"]
        for x, y in p2[1:]:
            segs.append(f"L{float(x):.2f},{float(y):.2f}")
        segs.append("Z")
        return " ".join(segs)

    outer_sil = np.array([
        [-1.0,  1.0, -Z_OUT], [-1.0,  1.0,  Z_OUT], [ 1.0,  1.0,  Z_OUT],
        [ 1.0, -1.0,  Z_OUT], [-1.0, -1.0,  Z_OUT], [-1.0, -1.0, -Z_OUT],
    ], dtype=float)

    h_window_full = np.array([
        [-outer_x,  rail_y, Z_OUT], [-inner_x,  rail_y, Z_OUT], [-inner_x,   bar_y, Z_OUT],
        [ inner_x,   bar_y, Z_OUT], [ inner_x,  rail_y, Z_OUT], [ outer_x,  rail_y, Z_OUT],
        [ outer_x, -rail_y, Z_OUT], [ inner_x, -rail_y, Z_OUT], [ inner_x,  -bar_y, Z_OUT],
        [-inner_x,  -bar_y, Z_OUT], [-inner_x, -rail_y, Z_OUT], [-outer_x, -rail_y, Z_OUT],
    ], dtype=float)

    if mono:
        return f'<path fill="#11161D" fill-rule="evenodd" d="{path_loop(outer_sil)} {path_loop(h_window_full)}"/>'

    if seam > 0.0:
        h_window = np.array([
            [-outer_x,  rail_y, Z_OUT], [ outer_x,  rail_y, Z_OUT],
            [ outer_x, -rail_y, Z_OUT], [ inner_x, -rail_y, Z_OUT],
            [ inner_x,  -bar_y, Z_OUT], [-inner_x,  -bar_y, Z_OUT],
            [-inner_x, -rail_y, Z_OUT], [-outer_x, -rail_y, Z_OUT],
        ], dtype=float)
    else:
        h_window = h_window_full

    c_copper_front = pal["copper_a"] if small else f"url(#{uid}_copper)"
    parts: list[str] = []

    right_inner = np.array([
        [outer_x, -rail_y, -Z_OUT], [outer_x, -rail_y, Z_OUT],
        [outer_x,  rail_y,  Z_OUT], [outer_x,  rail_y, -Z_OUT],
    ], dtype=float)
    parts.append(f'<polygon fill="{pal["inner_dark"]}" points="{p2s(right_inner)}"/>')

    top_under = np.array([
        [-outer_x, rail_y, -Z_OUT], [outer_x, rail_y, -Z_OUT],
        [ outer_x, rail_y,  Z_OUT], [-outer_x, rail_y, Z_OUT],
    ], dtype=float)
    bot_over = np.array([
        [-outer_x, -rail_y,  Z_OUT], [outer_x, -rail_y,  Z_OUT],
        [ outer_x, -rail_y, -Z_OUT], [-outer_x, -rail_y, -Z_OUT],
    ], dtype=float)
    parts.append(f'<polygon fill="{pal["inner_deep"]}" points="{p2s(top_under)}"/>')
    parts.append(f'<polygon fill="{pal["inner_dark"]}" points="{p2s(bot_over)}"/>')

    lower_left_ret = np.array([
        [-inner_x, -rail_y, Z_IN_BACK], [-inner_x, -rail_y, Z_IN_FRONT],
        [-inner_x,  -bar_y, Z_IN_FRONT], [-inner_x,  -bar_y, Z_IN_BACK],
    ], dtype=float)
    parts.append(f'<polygon fill="{pal["inner_dark"]}" points="{p2s(lower_left_ret)}"/>')

    if seam > 0.0:
        seam_quad = np.array([
            [-inner_x - 0.01, rail_y, Z_IN_FRONT], [inner_x + 0.01, rail_y, Z_IN_FRONT],
            [inner_x + 0.01, acc_top_y, Z_IN_FRONT], [-inner_x - 0.01, acc_top_y, Z_IN_FRONT],
        ], dtype=float)
        parts.append(f'<polygon fill="{pal["inner_dark"]}" points="{p2s(seam_quad)}"/>')

    upper_left_ret = np.array([
        [-inner_x,    bar_y, Z_IN_BACK], [-inner_x,    bar_y, Z_IN_FRONT],
        [-inner_x, acc_top_y, Z_IN_FRONT], [-inner_x, acc_top_y, Z_IN_BACK],
    ], dtype=float)
    parts.append(f'<polygon fill="{pal["copper_deep"]}" points="{p2s(upper_left_ret)}"/>')

    left_wall = np.array([
        [-1.0, -1.0, -Z_OUT], [-1.0, -1.0, Z_OUT],
        [-1.0,  1.0,  Z_OUT], [-1.0,  1.0, -Z_OUT],
    ], dtype=float)
    parts.append(f'<polygon fill="{pal["side_lit"]}" points="{p2s(left_wall)}"/>')

    front_outer = np.array([
        [-1.0,  1.0, Z_OUT], [ 1.0,  1.0, Z_OUT],
        [ 1.0, -1.0, Z_OUT], [-1.0, -1.0, Z_OUT],
    ], dtype=float)
    parts.append(
        f'<path fill="{pal["front"]}" fill-rule="evenodd" '
        f'd="{path_loop(front_outer)} {path_loop(h_window)}"/>'
    )

    copper_front = np.array([
        [-inner_x, acc_top_y, Z_IN_FRONT], [inner_x, acc_top_y, Z_IN_FRONT],
        [ inner_x,     bar_y, Z_IN_FRONT], [-inner_x,    bar_y, Z_IN_FRONT],
    ], dtype=float)
    parts.append(f'<polygon fill="{c_copper_front}" points="{p2s(copper_front)}"/>')

    return "\n  ".join(parts)


def wordmark_path_svg(
    text: str,
    x: float,
    baseline_y: float,
    font_size: float,
    letter_spacing: float,
    fill: str,
) -> str:
    """Convert Montserrat Bold wordmark to exact portable SVG <path> outlines with GPOS pair kerning."""
    font = TTFont(str(MONTSERRAT_BOLD_PATH))
    upm = float(font["head"].unitsPerEm)
    scale = font_size / upm
    cmap = font.getBestCmap()
    hmtx = font["hmtx"].metrics
    glyph_set = font.getGlyphSet()

    kern_map: dict[tuple[str, str], float] = {}
    if "GPOS" in font:
        gpos = font["GPOS"].table
        if gpos.LookupList:
            for lookup in gpos.LookupList.Lookup:
                if lookup.LookupType != 2:
                    continue
                for sub in lookup.SubTable:
                    if sub.Format == 1:
                        for g1, pair_set in zip(sub.Coverage.glyphs, sub.PairSet):
                            for pvr in pair_set.PairValueRecord:
                                if pvr.Value1 and pvr.Value1.XAdvance:
                                    kern_map[(g1, pvr.SecondGlyph)] = float(pvr.Value1.XAdvance)
                    elif sub.Format == 2:
                        c1_map = sub.ClassDef1.classDefs
                        c2_map = sub.ClassDef2.classDefs
                        cov = set(sub.Coverage.glyphs)
                        for g1 in cov:
                            i1 = c1_map.get(g1, 0)
                            if i1 >= len(sub.Class1Record):
                                continue
                            rec1 = sub.Class1Record[i1]
                            for g2 in cmap.values():
                                i2 = c2_map.get(g2, 0)
                                if i2 >= len(rec1.Class2Record):
                                    continue
                                v1 = rec1.Class2Record[i2].Value1
                                if v1 and v1.XAdvance:
                                    kern_map.setdefault((g1, g2), float(v1.XAdvance))

    gnames = [cmap[ord(ch)] for ch in text]
    cursor_x = x
    paths: list[str] = []
    for idx, gname in enumerate(gnames):
        pen = SVGPathPen(glyph_set)
        tpen = TransformPen(pen, (scale, 0.0, 0.0, -scale, cursor_x, baseline_y))
        glyph_set[gname].draw(tpen)
        d_str = pen.getCommands()
        if d_str:
            paths.append(f'<path d="{d_str}"/>')
        adv = hmtx[gname][0] * scale
        kern = kern_map.get((gname, gnames[idx + 1]), 0.0) * scale if idx + 1 < len(gnames) else 0.0
        cursor_x += adv + kern + letter_spacing
    return f'<g fill="{fill}" aria-label="{text}">' + "".join(paths) + "</g>"


def make_icon_svg(size: int = 512) -> str:
    pal = DARK_PAL
    r = round(size * 0.215)
    s = (size * 0.78) / 128.0
    off = (size - 128.0 * s) * 0.5
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {size} {size}" width="{size}" height="{size}">
  <defs>
    <linearGradient id="tileBg" x1="0%" y1="0%" x2="100%" y2="100%">
      <stop offset="0%" stop-color="{pal['tile_top']}"/>
      <stop offset="100%" stop-color="{pal['tile_bot']}"/>
    </linearGradient>
    {hbox_defs(pal, "ic")}
  </defs>
  <rect x="4" y="4" width="{size - 8}" height="{size - 8}" rx="{r}" fill="url(#tileBg)" stroke="{pal['tile_stroke']}" stroke-width="2.5"/>
  <g transform="translate({off:.2f},{off:.2f}) scale({s:.5f})">
    {hbox_svg_body(pal, "ic")}
  </g>
</svg>
'''


def make_mark_svg(dark: bool = True, mono: bool = False, size: int = 512) -> str:
    pal = DARK_PAL if dark else LIGHT_PAL
    defs = "" if mono else f"<defs>{hbox_defs(pal, 'mk')}</defs>"
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="{size}" height="{size}">
  {defs}
  {hbox_svg_body(pal, "mk", mono=mono)}
</svg>
'''


def make_optical_favicon_svg(px: int, dark: bool = True, mono: bool = False) -> str:
    pal = FAVICON_DARK_PAL if dark else LIGHT_PAL
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 128 128" width="{px}" height="{px}">\n'
        f'  {hbox_svg_body(pal, "fv", mono=mono, small=True)}\n'
        f'</svg>\n'
    )


def make_banner_svg(dark: bool, w: int = 1002, h: int = 196, solid_bg: bool = False) -> str:
    pal = DARK_PAL if dark else LIGHT_PAL
    mark_size = 196.0
    s = mark_size / 128.0
    mx = 4.0
    my = (h - mark_size) * 0.5  # 0.0 -> only the mark's own 14px optical margin!
    tx = 230.0
    wm_svg = wordmark_path_svg(WORDMARK, tx, 108.0, 102.0, -2.0, pal["text"])
    bg_rect = f'  <rect width="{w}" height="{h}" rx="10" fill="{pal["bg"]}"/>\n' if solid_bg else ""
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    {hbox_defs(pal, "bn")}
  </defs>
{bg_rect}  <g transform="translate({mx:.1f},{my:.1f}) scale({s:.5f})">
    {hbox_svg_body(pal, "bn")}
  </g>
  {wm_svg}
  <text x="{tx + 3:.1f}" y="170" font-family="Montserrat, Noto Sans, sans-serif" font-size="26" font-weight="500" letter-spacing="-0.2" fill="{pal['muted']}">{BANNER_TAGLINE}</text>
</svg>
'''


def make_social_svg(w: int = 1280, h: int = 640) -> str:
    pal = DARK_PAL
    mark_size = 336.0
    s = mark_size / 128.0
    mx = 86.0
    my = (h - mark_size) * 0.5
    tx = 464.0
    wm_svg = wordmark_path_svg(WORDMARK, tx, 264.0, 108.0, -2.2, pal["text"])
    return f'''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}">
  <defs>
    {hbox_defs(pal, "sc")}
  </defs>
  <rect width="{w}" height="{h}" fill="{pal['social_bg']}"/>
  <g transform="translate({mx:.1f},{my:.1f}) scale({s:.5f})">
    {hbox_svg_body(pal, "sc")}
  </g>
  {wm_svg}
  <text x="{tx + 3:.1f}" y="344" font-family="Montserrat, Noto Sans, sans-serif" font-size="30" font-weight="500" letter-spacing="-0.2" fill="{pal['muted']}">{SOCIAL_LINE_1}</text>
  <text x="{tx + 3:.1f}" y="388" font-family="Montserrat, Noto Sans, sans-serif" font-size="30" font-weight="500" letter-spacing="-0.2" fill="{pal['muted2']}">{SOCIAL_LINE_2}</text>
  <text x="{tx + 3:.1f}" y="458" font-family="Source Code Pro, Liberation Mono, monospace" font-size="22" font-weight="500" letter-spacing="0.2" fill="{pal['meta']}">{SOCIAL_META}</text>
</svg>
'''


# ---------------------------------------------------------------------------
# 10-second seamless 3D/4D/6D bagging -> flat-H -> 3D reveal loop
# ---------------------------------------------------------------------------


def _project_nd_point(
    v6: np.ndarray,
    ext: np.ndarray,
    xw_angle: float,
    zw_angle: float,
    yaw: float,
    pitch: float,
    blend_lisi: float,
    P_lisi: np.ndarray,
) -> np.ndarray:
    v = v6 * ext
    cw, sw = math.cos(xw_angle), math.sin(xw_angle)
    x1 = cw * v[0] - sw * v[3]
    w1 = sw * v[0] + cw * v[3]
    cz, sz = math.cos(zw_angle), math.sin(zw_angle)
    z1 = cz * v[2] - sz * w1
    w2 = sz * v[2] + cz * w1
    persp = 3.4 / (3.4 - 0.82 * w2)
    p3_4d = np.array([x1 * persp, v[1] * persp, z1 * persp], dtype=float)
    p3_4d = rot_x(rot_y(p3_4d.reshape(1, 3), yaw), pitch)[0]
    if blend_lisi <= 1e-4:
        return p3_4d
    p3_lisi = P_lisi @ v
    if blend_lisi >= 1.0 - 1e-4:
        return p3_lisi
    return (1.0 - blend_lisi) * p3_4d + blend_lisi * p3_lisi


def _render_loop_frame(t: float, size: int = 540, ss: int = 2) -> Image.Image:
    w = h = size * ss
    cx = cy = w / 2.0
    img = Image.new("RGBA", (w, h), BG_LOOP + (255,))
    draw = ImageDraw.Draw(img, "RGBA")

    hero_scale = 152.0 * ss
    flat_square_scale = hero_scale * FRONT_PERSP

    def proj_poly(verts: np.ndarray, yaw: float, scale: float) -> list[tuple[float, float]]:
        p2, _ = project_3d(rot_y(verts, yaw), scale, cx, cy)
        return [(float(p[0]), float(p[1])) for p in p2]

    def draw_solid(yaw: float, scale: float, alpha: float, wire_alpha: float = 0.0) -> None:
        if alpha <= 0.005 and wire_alpha <= 0.005:
            return
        if alpha > 0.005:
            outer_x, inner_x, bar_y, rail_y = 0.76, 0.36, 0.16, 0.78
            sfade = smoothstep(abs(yaw) / 0.08) if abs(yaw) < 0.08 else 1.0

            # 1. Recessed depth walls & outer lit left wall (visible when turned off flat)
            if sfade >= 0.02:
                side_a = alpha * sfade
                right_inner = np.array([
                    [outer_x, -rail_y, -Z_OUT], [outer_x, -rail_y, Z_OUT],
                    [outer_x,  rail_y,  Z_OUT], [outer_x,  rail_y, -Z_OUT],
                ], dtype=float)
                top_under = np.array([
                    [-outer_x, rail_y, -Z_OUT], [outer_x, rail_y, -Z_OUT],
                    [ outer_x, rail_y,  Z_OUT], [-outer_x, rail_y, Z_OUT],
                ], dtype=float)
                bot_over = np.array([
                    [-outer_x, -rail_y,  Z_OUT], [outer_x, -rail_y,  Z_OUT],
                    [ outer_x, -rail_y, -Z_OUT], [-outer_x, -rail_y, -Z_OUT],
                ], dtype=float)
                lower_left = np.array([
                    [-inner_x, -rail_y, Z_IN_BACK], [-inner_x, -rail_y, Z_IN_FRONT],
                    [-inner_x,  -bar_y, Z_IN_FRONT], [-inner_x,  -bar_y, Z_IN_BACK],
                ], dtype=float)
                upper_left = np.array([
                    [-inner_x,  bar_y, Z_IN_BACK], [-inner_x,  bar_y, Z_IN_FRONT],
                    [-inner_x, rail_y, Z_IN_FRONT], [-inner_x, rail_y, Z_IN_BACK],
                ], dtype=float)
                left_wall = np.array([
                    [-1.0, -1.0, -Z_OUT], [-1.0, -1.0, Z_OUT],
                    [-1.0,  1.0,  Z_OUT], [-1.0,  1.0, -Z_OUT],
                ], dtype=float)
                draw.polygon(proj_poly(right_inner, yaw, scale), fill=rgba(C_TI_SHADOW, side_a))
                draw.polygon(proj_poly(top_under, yaw, scale), fill=rgba(C_TI_DEEP, side_a))
                draw.polygon(proj_poly(bot_over, yaw, scale), fill=rgba(C_TI_SHADOW, side_a))
                draw.polygon(proj_poly(lower_left, yaw, scale), fill=rgba(C_TI_SHADOW, side_a))
                draw.polygon(proj_poly(upper_left, yaw, scale), fill=rgba(C_VERM_DEEP, side_a))
                draw.polygon(proj_poly(left_wall, yaw, scale), fill=rgba(C_TI_BRIGHT, side_a))

            # 2. Single unified titanium front face (outer frame + lower block fused via alpha mask -> ZERO internal seams!)
            front_outer = np.array([
                [-1.0,  1.0, Z_OUT], [ 1.0,  1.0, Z_OUT],
                [ 1.0, -1.0, Z_OUT], [-1.0, -1.0, Z_OUT],
            ], dtype=float)
            h_window = np.array([
                [-outer_x,  rail_y, Z_OUT], [-inner_x,  rail_y, Z_OUT], [-inner_x,   bar_y, Z_OUT],
                [ inner_x,   bar_y, Z_OUT], [ inner_x,  rail_y, Z_OUT], [ outer_x,  rail_y, Z_OUT],
                [ outer_x, -rail_y, Z_OUT], [ inner_x, -rail_y, Z_OUT], [ inner_x,  -bar_y, Z_OUT],
                [-inner_x,  -bar_y, Z_OUT], [-inner_x, -rail_y, Z_OUT], [-outer_x, -rail_y, Z_OUT],
            ], dtype=float)
            mask = Image.new("L", (w, h), 0)
            mdraw = ImageDraw.Draw(mask)
            mdraw.polygon(proj_poly(front_outer, yaw, scale), fill=int(round(clamp01(alpha) * 255)))
            mdraw.polygon(proj_poly(h_window, yaw, scale), fill=0)
            front_layer = Image.new("RGBA", (w, h), C_TI_MID + (255,))
            front_layer.putalpha(mask)
            img.alpha_composite(front_layer)

            # 3. Upper forged-vermilion front face (flush against top rail, zero gap!)
            verm_front = np.array([
                [-inner_x, rail_y, Z_IN_FRONT], [inner_x, rail_y, Z_IN_FRONT],
                [ inner_x,  bar_y, Z_IN_FRONT], [-inner_x,  bar_y, Z_IN_FRONT],
            ], dtype=float)
            draw.polygon(proj_poly(verm_front, yaw, scale), fill=rgba(C_VERM_MAIN, alpha))

        if wire_alpha > 0.005:
            corners = np.array(list(itertools.product((-1.0, 1.0), (-1.0, 1.0), (-Z_OUT, Z_OUT))), dtype=float)
            p_c, _ = project_3d(rot_y(corners, yaw), scale, cx, cy)
            for a, b in itertools.combinations(range(8), 2):
                if np.sum(np.abs(corners[a] - corners[b]) > 1e-3) == 1:
                    draw.line(
                        [(float(p_c[a, 0]), float(p_c[a, 1])), (float(p_c[b, 0]), float(p_c[b, 1]))],
                        fill=rgba(C_TI_BRIGHT, wire_alpha * 0.92),
                        width=max(2, int(round(2.5 * ss))),
                    )

    # 1. Start [0.00 .. 1.55]: Hold on 20-deg 3D H-Box -> turns straight-on to exact 2D square
    if t < 1.55:
        u = ease_in_out_cubic((t - 0.55) / 0.85)
        draw_solid(
            lerp(HERO_YAW, 0.0, u),
            hero_scale,
            1.0 - smoothstep((t - 0.65) / 0.68),
            wire_alpha=smoothstep((t - 0.55) / 0.40) * (1.0 - smoothstep((t - 1.32) / 0.20)),
        )

    # 2. Multi-dimensional wireframe + bagging hyperboxes [1.28 .. 8.12]
    if 1.28 < t < 8.12:
        wf_alpha = smoothstep((t - 1.30) / 0.22) * (1.0 - smoothstep((t - 7.55) / 0.48))
        ext_z = ease_in_out_cubic((t - 1.60) / 0.72) * (1.0 - ease_in_out_cubic((t - 7.15) / 0.72))
        ext_w = ease_in_out_cubic((t - 2.32) / 0.78) * (1.0 - ease_in_out_cubic((t - 6.85) / 0.78))
        ext_u = ease_in_out_cubic((t - 3.28) / 0.62) * (1.0 - ease_in_out_cubic((t - 5.05) / 0.72))
        ext_v = ease_in_out_cubic((t - 3.60) / 0.62) * (1.0 - ease_in_out_cubic((t - 4.88) / 0.70))
        ext = np.array([1.0, 1.0, ext_z, ext_w, ext_u, ext_v], dtype=float)
        n_active = 2 + int(ext_z > 0.01) + int(ext_w > 0.01) + int(ext_u > 0.01) + int(ext_v > 0.01)

        cam_env = ease_in_out_cubic((t - 1.60) / 0.80) * (1.0 - ease_in_out_cubic((t - 6.95) / 0.88))
        yaw_nd = (0.56 + 0.30 * math.sin((t - 1.8) * 0.88)) * cam_env
        pitch_nd = (0.32 + 0.12 * math.cos((t - 2.0) * 0.78)) * cam_env

        rot_env = smoothstep((t - 2.35) / 0.55) * (1.0 - ease_in_out_cubic((t - 6.72) / 0.90))
        xw_angle = (0.88 * (t - 2.35) * 0.62) * rot_env
        zw_angle = (0.48 * math.sin((t - 2.5) * 0.82)) * rot_env

        blend_lisi = smoothstep((t - 3.25) / 0.62) * (1.0 - smoothstep((t - 4.55) / 0.82))
        v_mix = smoothstep((t - 3.62) / 1.10)
        P_cur = (1.0 - v_mix) * P_VIEWS[0] + v_mix * P_VIEWS[1]

        zoom_env = smoothstep((t - 1.60) / 0.75) * (1.0 - smoothstep((t - 7.05) / 0.80))
        nd_scale = lerp(flat_square_scale, hero_scale * 0.75, zoom_env)

        if wf_alpha > 0.005:
            pts3 = np.zeros((len(VERTS_6D), 3), dtype=float)
            active_idx = np.where(np.all(VERTS_6D[:, n_active:] < 0.0, axis=1))[0]
            for idx in active_idx:
                pts3[idx] = _project_nd_point(VERTS_6D[idx], ext, xw_angle, zw_angle, yaw_nd, pitch_nd, blend_lisi, P_cur)
            pts2, zs = project_3d(pts3, nd_scale, cx, cy)
            edge_items = []
            for a, b, axis_k in EDGES_BY_DIM[n_active - 1]:
                if ext[axis_k] < 0.01:
                    continue
                if float(np.hypot(pts2[b, 0] - pts2[a, 0], pts2[b, 1] - pts2[a, 1])) < 1.5:
                    continue
                edge_items.append((0.5 * (float(zs[a]) + float(zs[b])), a, b, axis_k))
            edge_items.sort(key=lambda e: e[0])
            base_w = lerp(2.7, 1.65, blend_lisi) * ss
            for z_mid, a, b, axis_k in edge_items:
                depth_fade = clamp01(0.54 + 0.36 * (z_mid + 1.2) / 2.4)
                e_alpha = wf_alpha * depth_fade * clamp01(ext[axis_k] * 1.4)
                lw = max(1, int(round(base_w * (1.16 if axis_k == 3 else 0.92))))
                draw.line(
                    [(float(pts2[a, 0]), float(pts2[a, 1])), (float(pts2[b, 0]), float(pts2[b, 1]))],
                    fill=rgba(AXIS_COLORS[axis_k], e_alpha * 0.85),
                    width=lw,
                )
            node_alpha = wf_alpha * (0.42 + 0.58 * blend_lisi)
            seen: set[tuple[int, int]] = set()
            for idx in active_idx:
                x, y = float(pts2[idx, 0]), float(pts2[idx, 1])
                key = (int(round(x / 4.0)), int(round(y / 4.0)))
                if key in seen:
                    continue
                seen.add(key)
                is_inner = math.hypot(x - cx, y - cy) / (nd_scale * 1.50) < 0.48
                col = C_VERM_GLOW if is_inner else C_TI_BRIGHT
                r_dot = (3.2 if is_inner else 2.3) * ss
                draw.ellipse((x - r_dot, y - r_dot, x + r_dot, y + r_dot), fill=rgba(col, node_alpha * 0.88))

        if 4.28 < t < 7.92:
            bag_out = 1.0 - smoothstep((t - 7.30) / 0.54)
            unit4 = np.array(list(itertools.product((0.0, 1.0), repeat=4)), dtype=float)
            edges4 = [
                (a, b) for a, b in itertools.combinations(range(16), 2)
                if int(np.sum(np.abs(unit4[a] - unit4[b]) > 0.5)) == 1
            ]
            unit3_faces = [
                [(0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)],
                [(1, 0, 0), (0, 0, 0), (0, 1, 0), (1, 1, 0)],
                [(0, 0, 0), (0, 0, 1), (0, 1, 1), (0, 1, 0)],
                [(1, 0, 1), (1, 0, 0), (1, 1, 0), (1, 1, 1)],
                [(0, 1, 1), (1, 1, 1), (1, 1, 0), (0, 1, 0)],
                [(0, 0, 0), (1, 0, 0), (1, 0, 1), (0, 0, 1)],
            ]
            for lo4, hi4, fill_rgb, edge_rgb, t_appear in BAG_BOXES:
                vis = smoothstep((t - t_appear) / 0.42) * bag_out
                if vis <= 0.01:
                    continue
                pop = 0.65 + 0.35 * ease_in_out_cubic(clamp01((t - t_appear) / 0.48))
                mid4 = 0.5 * (lo4 + hi4)
                half4 = 0.5 * (hi4 - lo4) * pop
                lo_cur, hi_cur = mid4 - half4, mid4 + half4
                w_mid = float(mid4[3])
                quads = []
                for fverts in unit3_faces:
                    pts_q = []
                    for ux, uy, uz in fverts:
                        v6 = np.array([
                            lo_cur[0] if ux == 0 else hi_cur[0],
                            lo_cur[1] if uy == 0 else hi_cur[1],
                            lo_cur[2] if uz == 0 else hi_cur[2],
                            w_mid, 0.0, 0.0,
                        ], dtype=float)
                        pts_q.append(_project_nd_point(v6, ext, xw_angle, zw_angle, yaw_nd, pitch_nd, blend_lisi * 0.45, P_cur))
                    p2, zs = project_3d(np.stack(pts_q, axis=0), nd_scale, cx, cy)
                    quads.append((float(zs.mean()), [(float(p[0]), float(p[1])) for p in p2]))
                quads.sort(key=lambda q: q[0])
                for _, poly in quads:
                    draw.polygon(poly, fill=rgba(fill_rgb, vis * 0.13))
                v4_3d = np.zeros((16, 3), dtype=float)
                for i in range(16):
                    v6 = np.zeros(N_DIM, dtype=float)
                    for k in range(4):
                        v6[k] = lo_cur[k] if unit4[i, k] < 0.5 else hi_cur[k]
                    v4_3d[i] = _project_nd_point(v6, ext, xw_angle, zw_angle, yaw_nd, pitch_nd, blend_lisi * 0.45, P_cur)
                p4_2d, _ = project_3d(v4_3d, nd_scale, cx, cy)
                ew = max(1, int(round(1.9 * ss)))
                for a, b in edges4:
                    draw.line(
                        [(float(p4_2d[a, 0]), float(p4_2d[a, 1])), (float(p4_2d[b, 0]), float(p4_2d[b, 1]))],
                        fill=rgba(edge_rgb, vis * 0.85),
                        width=ew,
                    )

    # 3. End [7.32 .. 10.0]: Snap into crisp flat 2D negative-space H (no cheap outline) -> 20-deg 3D turn reveal!
    if t >= 7.32:
        solid_in = smoothstep((t - 7.36) / 0.58)
        turn_u = ease_in_out_cubic((t - 8.68) / 0.86)
        draw_solid(lerp(0.0, HERO_YAW, turn_u), hero_scale, solid_in, wire_alpha=0.0)

    return img.convert("RGB").resize((size, size), Image.Resampling.LANCZOS)


def write_svg_and_png(stem: str, svg_text: str, out_dir: Path) -> tuple[Path, Path]:
    svg_path = out_dir / f"{stem}.svg"
    png_path = out_dir / f"{stem}.png"
    svg_path.write_text(svg_text)
    cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), write_to=str(png_path))
    return svg_path, png_path


def rsvg(svg_text: str, px: int) -> Image.Image:
    raw = cairosvg.svg2png(bytestring=svg_text.encode("utf-8"), output_width=px, output_height=px)
    return Image.open(io.BytesIO(raw)).convert("RGBA")


def make_fair_favicon_qa_sheet(out_path: Path) -> None:
    rows = [
        ("Monochrome", (246, 248, 250, 255), (20, 25, 34, 255), False, True),
        ("GitHub Dark (#0D1117)", (13, 17, 23, 255), (165, 178, 195, 255), True, False),
        ("White (#FFFFFF)", (255, 255, 255, 255), (70, 82, 98, 255), False, False),
        ("Mid Gray (#4C566A)", (76, 86, 106, 255), (225, 232, 240, 255), True, False),
        ("Browser Tab (#2B303B)", (43, 48, 59, 255), (190, 200, 214, 255), True, False),
    ]
    sizes = [128, 64, 32, 24, 16]
    row_h = 156
    w = 640
    h = row_h * len(rows)
    sheet = Image.new("RGBA", (w, h), (13, 17, 23, 255))
    draw = ImageDraw.Draw(sheet)

    for r_idx, (label, bg, fg, is_dark, is_mono) in enumerate(rows):
        y0 = r_idx * row_h
        sheet.paste(Image.new("RGBA", (w, row_h), bg), (0, y0))
        draw.text((18, y0 + 10), label, fill=fg)
        x = 24
        for s in sizes:
            if s in (16, 24, 32):
                svg = make_optical_favicon_svg(s, dark=is_dark, mono=is_mono)
            else:
                svg = make_mark_svg(dark=is_dark, mono=is_mono, size=512)
            im = rsvg(svg, s)
            sheet.alpha_composite(im, (x, y0 + 26 + (120 - s) // 2))
            x += s + 34
    sheet.save(out_path)


def render_animated_loop(out_dir: Path, fps: int = 30, duration_s: float = 10.0, size: int = 540) -> None:
    n_frames = round(fps * duration_s)
    tmp_dir = Path(tempfile.mkdtemp(prefix="hyperbox_loop_"))
    try:
        for i in range(n_frames):
            t_sec = (i / n_frames) * duration_s
            _render_loop_frame(t_sec, size=size).save(tmp_dir / f"f_{i:04d}.png")

        im0 = np.asarray(Image.open(tmp_dir / "f_0000.png"), dtype=np.int16)
        im_last = np.asarray(Image.open(tmp_dir / f"f_{n_frames - 1:04d}.png"), dtype=np.int16)
        max_diff = int(np.max(np.abs(im0 - im_last)))
        assert max_diff == 0, f"Loop seam mismatch (max_pixel_diff={max_diff})"
        print(f"Seamless loop parity check: PASS (frame 0 vs frame {n_frames - 1} max_pixel_diff={max_diff})")

        mp4 = out_dir / "hyperbox-loop.mp4"
        webp = out_dir / "hyperbox-loop.webp"
        gif = out_dir / "hyperbox-loop.gif"

        subprocess.check_call(
            [
                "ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%04d.png"),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18", "-movflags", "+faststart",
                str(mp4),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call(
            [
                "ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%04d.png"),
                "-vf", "fps=18,scale=480:480:flags=lanczos",
                "-c:v", "libwebp_anim", "-loop", "0", "-q:v", "62", "-preset", "drawing", "-compression_level", "6",
                str(webp),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        subprocess.check_call(
            [
                "ffmpeg", "-y", "-framerate", str(fps), "-i", str(tmp_dir / "f_%04d.png"),
                "-vf", "fps=15,scale=480:480:flags=lanczos,split[s0][s1];[s0]palettegen=max_colors=96[p];[s1][p]paletteuse=dither=sierra2_4a",
                "-loop", "0",
                str(gif),
            ],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )

        # 10-beat contact sheet (5x2)
        stamps = [0.0, 1.0, 1.55, 2.5, 3.85, 4.85, 6.1, 7.25, 8.25, 9.60]
        cell = 240
        sheet = Image.new("RGB", (cell * 5, cell * 2), (10, 14, 20))
        for idx, ts in enumerate(stamps):
            fi = min(n_frames - 1, round((ts / duration_s) * n_frames))
            im = Image.open(tmp_dir / f"f_{fi:04d}.png").resize((cell, cell), Image.Resampling.LANCZOS)
            sheet.paste(im, ((idx % 5) * cell, (idx // 5) * cell))
        sheet.save(out_dir / "hyperbox-loop-contact.png")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    out_dir = Path(sys.argv[1]) if len(sys.argv) > 1 else OUT_DIR
    out_dir.mkdir(parents=True, exist_ok=True)

    write_svg_and_png("hyperbox-icon", make_icon_svg(512), out_dir)
    (out_dir / "hyperbox-mark-dark.svg").write_text(make_mark_svg(dark=True))
    (out_dir / "hyperbox-mark-light.svg").write_text(make_mark_svg(dark=False))
    (out_dir / "hyperbox-mark-mono.svg").write_text(make_mark_svg(dark=False, mono=True))

    for px in (16, 24, 32):
        write_svg_and_png(f"hyperbox-favicon-{px}", make_optical_favicon_svg(px, dark=True), out_dir)

    write_svg_and_png("hyperbox-banner-dark", make_banner_svg(dark=True, solid_bg=False), out_dir)
    # Render hyperbox-banner-dark.png on a #0D1117 rounded card so plain Markdown ![...](assets/hyperbox-banner-dark.png) works on both dark and light themes
    cairosvg.svg2png(bytestring=make_banner_svg(dark=True, solid_bg=True).encode("utf-8"), write_to=str(out_dir / "hyperbox-banner-dark.png"))
    write_svg_and_png("hyperbox-banner-light", make_banner_svg(dark=False), out_dir)
    write_svg_and_png("hyperbox-social", make_social_svg(), out_dir)

    bd_raw = Image.open(out_dir / "hyperbox-banner-dark.png").convert("RGBA")
    bd_bg = Image.new("RGBA", bd_raw.size, (13, 17, 23, 255))
    bd_bg.alpha_composite(bd_raw)
    bd_bg.save(out_dir / "hyperbox-banner-dark-preview.png")

    bl_raw = Image.open(out_dir / "hyperbox-banner-light.png").convert("RGBA")
    bl_bg = Image.new("RGBA", bl_raw.size, (255, 255, 255, 255))
    bl_bg.alpha_composite(bl_raw)
    bl_bg.save(out_dir / "hyperbox-banner-light-preview.png")

    make_fair_favicon_qa_sheet(out_dir / "hyperbox-favicon-qa.png")
    render_animated_loop(out_dir)

    for p in sorted(out_dir.iterdir()):
        if p.name.startswith("hyperbox-"):
            print(f"  {p.name:<38} {p.stat().st_size / 1024:7.1f} KiB")


if __name__ == "__main__":
    main()
