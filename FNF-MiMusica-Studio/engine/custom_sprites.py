"""
Custom Character Sprite Creator & Template Engine for FNF MiMusica Studio (v10.5).

Allows ANY player (beginner or modder) to add custom skins for:
  - Boyfriend / Player (`player`)
  - Rival / Opponent (`opponent`)
  - Girlfriend / Speakers (`girlfriend`)

Supports 3 seamless creation workflows:
  1. Downloadable PNG Grid Templates (ibisPaint X, Aseprite, Krita, Photoshop):
     - Clean transparent drawing cells with non-overlapping header/footer guides
       that are automatically cropped out on upload (zero manual cleanup!).
  2. Quick Single-Image PNG Mode:
     - Upload 1 transparent PNG (drawing, OC, meme) -> auto-generates lively
       squash/stretch/lean directional poses (Idle + L/D/U/R or GF danceLeft/Right/Cheer)!
  3. Modder Sparrow Mode:
     - Upload an existing Adobe Animate / Psych / GameBanana `.png` + `.xml` sheet
       -> auto-detects XML animation prefixes and builds V-Slice + Psych JSONs!

Outputs 100% compatible assets across:
  - FNF V-Slice PC (`mods/MiMusica/data/characters/`, `images/characters/`, `images/icons/`)
  - FNF Mobile Android ZIP (`MiMusica.zip`)
  - Psych Engine PC & Android ZIP (`MiMusica-Psych/characters/`, `images/characters/`, `images/icons/`)
"""

import io
import json
import math
import os
import re
import time
import xml.etree.ElementTree as ET
from xml.sax.saxutils import escape as xml_escape

import numpy as np
from PIL import Image, ImageDraw, ImageEnhance, ImageFont, ImageOps

from .config import MOD_DIR, slugify_song_id


# =============================================================================
# TEMPLATE SPECIFICATIONS (Header & Footer are OUTSIDE cell crop boxes!)
# =============================================================================
TEMPLATE_SPECS = {
    "player": {
        "title": "PLANTILLA BOYFRIEND (JUGADOR) — FNF MIMUSICA STUDIO",
        "filename": "Plantilla_Boyfriend_FNF.png",
        "cell_w": 420,
        "cell_h": 460,
        "header_h": 84,
        "footer_h": 28,
        "target_h": 410,
        "cols": [
            ("IDLE",      "Reposo / Normal",  (56, 189, 248)),
            ("IZQUIERDA", "Flecha ←",         (232, 68, 182)),
            ("ABAJO",     "Flecha ↓",         (0, 212, 255)),
            ("ARRIBA",    "Flecha ↑",         (22, 238, 60)),
            ("DERECHA",   "Flecha →",         (255, 68, 76)),
        ],
    },
    "opponent": {
        "title": "PLANTILLA RIVAL (OPONENTE) — FNF MIMUSICA STUDIO",
        "filename": "Plantilla_Rival_FNF.png",
        "cell_w": 460,
        "cell_h": 640,
        "header_h": 84,
        "footer_h": 28,
        "target_h": 680,
        "cols": [
            ("IDLE",      "Reposo / Normal",  (192, 132, 252)),
            ("IZQUIERDA", "Flecha ←",         (232, 68, 182)),
            ("ABAJO",     "Flecha ↓",         (0, 212, 255)),
            ("ARRIBA",    "Flecha ↑",         (22, 238, 60)),
            ("DERECHA",   "Flecha →",         (255, 68, 76)),
        ],
    },
    "girlfriend": {
        "title": "PLANTILLA BOCINA / GIRLFRIEND — FNF MIMUSICA STUDIO",
        "filename": "Plantilla_Bocina_GF_FNF.png",
        "cell_w": 620,
        "cell_h": 540,
        "header_h": 84,
        "footer_h": 28,
        "target_h": 610,
        "cols": [
            ("BAILE IZQ",  "Ritmo Izquierda", (244, 63, 94)),
            ("BAILE DER",  "Ritmo Derecha",   (251, 113, 133)),
            ("CHEER / HEY","Combo 50!",       (250, 204, 21)),
            ("ASUSTADA",   "Fallo / Alerta",  (148, 163, 184)),
        ],
    },
    "icon": {
        "title": "PLANTILLA ICONO DE VIDA (300x150)",
        "filename": "Plantilla_Icono_Vida_FNF.png",
        "cell_w": 150,
        "cell_h": 150,
        "header_h": 54,
        "footer_h": 20,
        "target_h": 150,
        "cols": [
            ("NORMAL",    "Ganando",   (34, 197, 94)),
            ("PERDIENDO", "Poca vida", (239, 68, 68)),
        ],
    },
}

_FONT_CANDS = [
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
]
_FONT_REG_CANDS = [
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def _get_font(size: int, bold: bool = True):
    cands = _FONT_CANDS if bold else _FONT_REG_CANDS
    for p in cands:
        if os.path.isfile(p):
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _registry_path() -> str:
    return os.path.join(MOD_DIR, "data", "custom_characters.json")


def load_custom_characters_registry() -> list[dict]:
    p = _registry_path()
    if not os.path.isfile(p):
        return []
    try:
        data = json.load(open(p, "r", encoding="utf-8"))
        if isinstance(data, list):
            return [x for x in data if isinstance(x, dict) and x.get("id")]
        if isinstance(data, dict) and isinstance(data.get("characters"), list):
            return [x for x in data["characters"] if isinstance(x, dict) and x.get("id")]
    except Exception:
        pass
    return []


def save_custom_characters_registry(entries: list[dict]):
    p = _registry_path()
    os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(p, "w", encoding="utf-8") as f:
        json.dump({"version": 1, "characters": entries}, f, indent=2, ensure_ascii=False)


# =============================================================================
# 1) DOWNLOADABLE PNG GRID TEMPLATES (ZERO MANUAL CLEANUP REQUIRED!)
# =============================================================================
def generate_template_png(role: str) -> tuple[bytes, str]:
    """
    Generate a crisp, transparent downloadable PNG template for `player`, `opponent`,
    `girlfriend`, or `icon`.
    The header bar, thin outer dividers, and bottom floor strip lie STRICTLY outside
    the auto-crop rectangles, so users can draw right on top of the PNG and upload it
    back without erasing any text or borders!
    """
    role_k = str(role or "player").strip().lower()
    if role_k not in TEMPLATE_SPECS:
        role_k = "player"
    spec = TEMPLATE_SPECS[role_k]
    cols = spec["cols"]
    cw, ch = spec["cell_w"], spec["cell_h"]
    hh, fh = spec["header_h"], spec["footer_h"]
    total_w = cw * len(cols)
    total_h = hh + ch + fh

    img = Image.new("RGBA", (total_w, total_h), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    # Top title + column header banner (strictly above y = hh)
    d.rectangle([0, 0, total_w, hh], fill=(13, 18, 32, 255))
    title_sz = 14 if role_k == "icon" else 22
    sub_sz = 11 if role_k == "icon" else 15
    col_sz = 13 if role_k == "icon" else 21

    d.text((14, 7 if role_k == "icon" else 10), spec["title"], font=_get_font(title_sz, True), fill=(241, 245, 249, 255))
    if role_k != "icon":
        tip = "Dibuja cada pose dentro de su cuadro transparente · Pies sobre la línea inferior · Sube esta misma imagen al Studio (no hace falta borrar las etiquetas)"
        d.text((14, 36), tip, font=_get_font(13, False), fill=(148, 163, 184, 255))

    band_y0 = 28 if role_k == "icon" else 56
    for idx, (label, sub, col_rgb) in enumerate(cols):
        x0 = idx * cw
        x1 = x0 + cw
        d.rectangle([x0 + 2, band_y0, x1 - 2, hh - 2], fill=(*col_rgb, 255))
        lbl_txt = f"{label}" if role_k == "icon" else f"{label} · {sub}"
        d.text(
            ((x0 + x1) // 2, (band_y0 + hh - 2) // 2),
            lbl_txt,
            font=_get_font(col_sz, True),
            fill=(10, 14, 24, 255),
            anchor="mm",
        )
        # Thin 2px vertical cell divider inside transparent region (skipped by 8px import inset!)
        if idx > 0:
            d.line([(x0, hh), (x0, hh + ch)], fill=(100, 116, 139, 130), width=2)

    # Outer 2px border around drawing canvas (skipped on import!)
    d.rectangle([0, hh, total_w - 1, hh + ch - 1], outline=(100, 116, 139, 150), width=2)

    # Bottom floor guide strip (strictly below y = hh + ch)
    d.rectangle([0, hh + ch, total_w, total_h], fill=(15, 23, 42, 255))
    d.line([(0, hh + ch), (total_w, hh + ch)], fill=(34, 211, 238, 255), width=2)
    foot_txt = "BORDE INFERIOR" if role_k == "icon" else "▲ LÍNEA DE SUELO (COLOCA AQUÍ LOS PIES / BASE DE LAS BOCINAS) ▲"
    d.text((total_w // 2, hh + ch + fh // 2), foot_txt, font=_get_font(sub_sz, True), fill=(125, 211, 252, 255), anchor="mm")

    buf = io.BytesIO()
    img.save(buf, format="PNG", optimize=True)
    return buf.getvalue(), spec["filename"]


# =============================================================================
# 2) IMAGE HELPERS (AUTO-TRIM, BASELINE ALIGN, AUTO-ANIMATE & AUTO-ICON)
# =============================================================================
def _has_visible_pixels(im: Image.Image, alpha_thr: int = 16) -> bool:
    arr = np.array(im.convert("RGBA"))
    return bool(np.any(arr[:, :, 3] > alpha_thr))


def _trim_rgba(im: Image.Image, pad: int = 2) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """Trim transparent margins cleanly, returning `(cropped_im, (x0, y0, orig_w, orig_h))`."""
    rgba = im.convert("RGBA")
    arr = np.array(rgba)
    mask = arr[:, :, 3] > 12
    ys, xs = np.where(mask)
    w, h = rgba.size
    if len(ys) == 0:
        return Image.new("RGBA", (8, 8), (0, 0, 0, 0)), (0, 0, w, h)
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(w, int(xs.max()) + 1 + pad)
    y1 = min(h, int(ys.max()) + 1 + pad)
    return rgba.crop((x0, y0, x1, y1)), (x0, y0, w, h)


def _normalize_pose_to_canvas(
    im: Image.Image,
    target_h: int,
    is_pixel: bool = False,
    scale_mult: float = 1.0,
) -> Image.Image:
    """Scale a trimmed character pose smoothly so its visible height matches FNF proportions."""
    trimmed, _ = _trim_rgba(im, pad=2)
    tw, th = trimmed.size
    if tw <= 8 and th <= 8:
        return trimmed
    desired_h = max(64, min(920, int(round(target_h * max(0.35, min(2.4, float(scale_mult or 1.0)))))))
    ratio = desired_h / float(max(1, th))
    new_w = max(8, int(round(tw * ratio)))
    new_h = max(8, int(round(th * ratio)))
    # Cap ultra-wide sprites safely so atlas stays GPU-friendly (<= 4096px)
    if new_w > 980:
        r2 = 980.0 / float(new_w)
        new_w = 980
        new_h = max(8, int(round(new_h * r2)))
    resamp = Image.Resampling.NEAREST if is_pixel else Image.Resampling.LANCZOS
    return trimmed.resize((new_w, new_h), resamp)


def _squash_stretch(
    im: Image.Image,
    sx: float = 1.0,
    sy: float = 1.0,
    shear_x: float = 0.0,
    shift_x: float = 0.0,
    shift_y: float = 0.0,
    is_pixel: bool = False,
    tint_rgb: tuple[int, int, int] = None,
) -> Image.Image:
    """
    Create a crisp bottom-anchored squash/stretch/lean pose from a base image.
    Feet ALWAYS stay planted cleanly on the bottom edge of the returned frame!
    """
    rgba = im.convert("RGBA")
    w, h = rgba.size
    resamp = Image.Resampling.NEAREST if is_pixel else Image.Resampling.BICUBIC
    nw = max(8, int(round(w * sx)))
    nh = max(8, int(round(h * sy)))
    scaled = rgba.resize((nw, nh), resamp)

    pad_x = int(abs(shear_x) * nh) + int(abs(shift_x)) + 24
    pad_y = int(abs(shift_y)) + 24
    cw = nw + pad_x * 2
    ch = nh + pad_y

    # Anchor bottom-center so feet stay locked while upper body leans!
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    px = (cw - nw) // 2 + int(round(shift_x))
    py = ch - nh + int(round(shift_y))
    canvas.paste(scaled, (px, min(ch - nh, max(0, py))), scaled)

    if abs(shear_x) > 1e-4:
        # Affine shear pivoted at the bottom row (y = ch): x_src = x + shear_x * (ch - y)
        # Wait: Pillow AFFINE maps dst (x, y) -> src (a*x + b*y + c, d*x + e*y + f)
        b = shear_x
        c = -shear_x * ch
        canvas = canvas.transform(
            (cw, ch),
            Image.Transform.AFFINE,
            (1.0, b, c, 0.0, 1.0, 0.0),
            resample=resamp,
        )

    if tint_rgb is not None:
        arr = np.array(canvas, dtype=np.float32)
        tr, tg, tb = tint_rgb
        arr[:, :, 0] = np.clip(arr[:, :, 0] * 0.55 + tr * 0.45, 0, 255)
        arr[:, :, 1] = np.clip(arr[:, :, 1] * 0.55 + tg * 0.45, 0, 255)
        arr[:, :, 2] = np.clip(arr[:, :, 2] * 0.55 + tb * 0.45, 0, 255)
        canvas = Image.fromarray(arr.astype(np.uint8), "RGBA")

    trimmed, _ = _trim_rgba(canvas, pad=2)
    return trimmed


def _build_auto_health_icon(idle_im: Image.Image, custom_icon_bytes: bytes = None, is_pixel: bool = False) -> Image.Image:
    """
    Build a standard 300x150 FNF Health Icon sheet (150x150 Normal | 150x150 Losing).
    - If user uploaded a custom icon PNG (either 300x150 raw OR our downloadable icon template),
      crops and fits it cleanly.
    - Otherwise auto-crops the upper head/face of `idle_im` and renders a clean losing variant!
    """
    resamp = Image.Resampling.NEAREST if is_pixel else Image.Resampling.LANCZOS
    rot_resamp = Image.Resampling.NEAREST if is_pixel else Image.Resampling.BICUBIC

    if custom_icon_bytes:
        try:
            raw = Image.open(io.BytesIO(custom_icon_bytes)).convert("RGBA")
            rw, rh = raw.size
            spec = TEMPLATE_SPECS["icon"]
            # Check if it matches our downloadable icon template (300 x 224)
            if abs(rw - spec["cell_w"] * 2) <= 6 and abs(rh - (spec["header_h"] + spec["cell_h"] + spec["footer_h"])) <= 8:
                hh = spec["header_h"]
                c0 = raw.crop((4, hh + 4, 146, hh + 146))
                c1 = raw.crop((154, hh + 4, 296, hh + 146))
                sheet = Image.new("RGBA", (300, 150), (0, 0, 0, 0))
                if _has_visible_pixels(c0):
                    t0, _ = _trim_rgba(c0, 2)
                    t0.thumbnail((138, 138), resamp)
                    sheet.paste(t0, ((150 - t0.width) // 2, (150 - t0.height) // 2), t0)
                if _has_visible_pixels(c1):
                    t1, _ = _trim_rgba(c1, 2)
                    t1.thumbnail((138, 138), resamp)
                    sheet.paste(t1, (150 + (150 - t1.width) // 2, (150 - t1.height) // 2), t1)
                elif _has_visible_pixels(c0):
                    # Duplicate normal with subtle losing tilt
                    t0_l = sheet.crop((0, 0, 150, 150)).rotate(-10, resample=rot_resamp)
                    sheet.paste(t0_l, (150, 0), t0_l)
                return sheet
            # Already a 2:1 icon strip (e.g. 300x150)
            if rw >= int(rh * 1.6):
                return raw.resize((300, 150), resamp)
            # Single square icon -> place normal on left, losing tilt on right
            trimmed, _ = _trim_rgba(raw, 2)
            trimmed.thumbnail((136, 136), resamp)
            sheet = Image.new("RGBA", (300, 150), (0, 0, 0, 0))
            sheet.paste(trimmed, ((150 - trimmed.width) // 2, (150 - trimmed.height) // 2), trimmed)
            lose = ImageEnhance.Color(trimmed).enhance(0.55).rotate(-11, expand=True, resample=rot_resamp)
            lose.thumbnail((136, 136), resamp)
            sheet.paste(lose, (150 + (150 - lose.width) // 2, (150 - lose.height) // 2), lose)
            return sheet
        except Exception:
            pass

    # Auto-crop character head (top 52% of idle sprite!)
    tr, _ = _trim_rgba(idle_im, pad=2)
    tw, th = tr.size
    head_h = max(16, int(th * 0.56))
    head = tr.crop((0, 0, tw, head_h))
    head, _ = _trim_rgba(head, pad=2)
    head.thumbnail((132, 132), resamp)

    sheet = Image.new("RGBA", (300, 150), (0, 0, 0, 0))
    sheet.paste(head, ((150 - head.width) // 2, (150 - head.height) // 2), head)

    # Losing face: slight desaturation + worried tilt + tiny blue sweat drop
    lose = ImageEnhance.Color(head).enhance(0.45)
    lose = lose.rotate(-12, expand=True, resample=rot_resamp)
    lose.thumbnail((130, 130), resamp)
    lx = 150 + (150 - lose.width) // 2
    ly = (150 - lose.height) // 2
    sheet.paste(lose, (lx, ly), lose)
    d = ImageDraw.Draw(sheet)
    d.ellipse([268, 28, 282, 48], fill=(56, 189, 248, 235), outline=(15, 23, 42, 255), width=2)
    return sheet


# =============================================================================
# 3) SPARROW ATLAS PACKER (BOTTOM-CENTER FOOT-LOCKED SO CHARACTERS NEVER JUMP!)
# =============================================================================
def _pack_sparrow_atlas(
    anim_frames: list[tuple[str, Image.Image]],
    sheet_filename: str,
) -> tuple[Image.Image, str]:
    """
    Pack `(subtexture_name, RGBA_image)` entries into a compact Sparrow Atlas PNG + XML.
    CRITICAL: Uses a shared `(frameWidth, frameHeight)` and bottom-center `(frameX, frameY)`
    across all frames so the character's feet NEVER jitter or float between poses!
    """
    pad = 4
    # Compute shared unified virtual bounding box anchored at bottom-center!
    max_w = max((im.width for _, im in anim_frames), default=64)
    max_h = max((im.height for _, im in anim_frames), default=64)

    # Shelf bin packing targeting a neat near-square power-of-friendly width (<= 4096px)
    total_area = sum((im.width + pad) * (im.height + pad) for _, im in anim_frames)
    target_row_w = max(max_w + pad * 2, min(4096, int(math.sqrt(total_area) * 1.35) + 64))

    placements = []
    cx, cy, row_h = pad, pad, 0
    used_w = pad
    for name, im in anim_frames:
        fw, fh = im.size
        if cx + fw + pad > target_row_w and cx > pad:
            cx = pad
            cy += row_h + pad
            row_h = 0
        placements.append((name, im, cx, cy))
        cx += fw + pad
        used_w = max(used_w, cx)
        row_h = max(row_h, fh)
    used_h = cy + row_h + pad

    atlas = Image.new("RGBA", (max(16, used_w), max(16, used_h)), (0, 0, 0, 0))
    xml_lines = [
        '<?xml version="1.0" encoding="utf-8"?>',
        f'<TextureAtlas imagePath="{xml_escape(sheet_filename)}">',
    ]
    for name, im, x, y in placements:
        atlas.paste(im, (x, y), im)
        w, h = im.size
        # Bottom-center anchor inside shared (max_w, max_h):
        # In Sparrow/FlxAtlasFrames, frameX = -(offset_x_in_virtual_frame), frameY = -(offset_y_in_virtual_frame)
        fx = -((max_w - w) // 2)
        fy = -(max_h - h)
        xml_lines.append(
            f'  <SubTexture name="{xml_escape(name)}" x="{x}" y="{y}" width="{w}" height="{h}" '
            f'frameX="{fx}" frameY="{fy}" frameWidth="{max_w}" frameHeight="{max_h}"/>'
        )
    xml_lines.append("</TextureAtlas>")
    return atlas, "\n".join(xml_lines) + "\n"


# =============================================================================
# 4) POSE EXTRACTION (TEMPLATE GRID vs SINGLE IMAGE vs MODDER SPARROW XML)
# =============================================================================
def _extract_grid_poses(raw_im: Image.Image, role: str) -> dict[str, Image.Image]:
    """Slice a downloaded template PNG (or custom 5-col / 4-col horizontal strip) into named poses."""
    spec = TEMPLATE_SPECS[role]
    cols = spec["cols"]
    n_cols = len(cols)
    rw, rh = raw_im.size
    exp_w = spec["cell_w"] * n_cols
    exp_h = spec["header_h"] + spec["cell_h"] + spec["footer_h"]

    # Detect whether this matches our template aspect (including resized exports like 0.5x or 2x!)
    scale_x = rw / float(exp_w)
    scale_y = rh / float(exp_h)
    is_template_ratio = abs(scale_x - scale_y) <= max(0.18, scale_x * 0.14)

    if is_template_ratio:
        hh = int(round(spec["header_h"] * scale_y))
        fh = int(round(spec["footer_h"] * scale_y))
        inset = max(4, int(round(8 * scale_x)))
        y0 = min(rh - 8, hh + inset)
        y1 = max(y0 + 8, rh - fh - inset)
    else:
        # Generic horizontal strip of N equal columns (no header/footer!)
        inset = 2
        y0, y1 = 0, rh

    cw_f = rw / float(n_cols)
    keys = (
        ["idle", "left", "down", "up", "right"]
        if role in ("player", "opponent")
        else ["danceLeft", "danceRight", "cheer", "scared"]
    )
    poses = {}
    for idx, k in enumerate(keys):
        x0 = max(0, int(round(idx * cw_f)) + inset)
        x1 = min(rw, int(round((idx + 1) * cw_f)) - inset)
        if x1 <= x0 + 4:
            continue
        cell = raw_im.crop((x0, y0, x1, y1))
        if _has_visible_pixels(cell):
            poses[k] = cell
    return poses


def _build_pose_frames_for_role(
    poses: dict[str, Image.Image],
    role: str,
    is_pixel: bool = False,
    scale_mult: float = 1.0,
) -> list[tuple[str, Image.Image]]:
    """
    Build lively multi-frame Sparrow animation sequence from 1..5 poses!
    Even if a user only drew Idle (or uploaded a single PNG!), every direction gets
    snappy squash/stretch/lean animations so it feels alive in Friday Night Funkin'!
    """
    target_h = TEMPLATE_SPECS[role]["target_h"]

    # Normalize every supplied pose to consistent height
    norm = {}
    for k, im in poses.items():
        norm[k] = _normalize_pose_to_canvas(im, target_h, is_pixel=is_pixel, scale_mult=scale_mult)

    base = norm.get("idle") or norm.get("danceLeft") or next(iter(norm.values()))

    frames: list[tuple[str, Image.Image]] = []
    if role in ("player", "opponent"):
        # Idle: smooth 4-frame rhythmic head-bob bounce!
        p_idle = norm.get("idle") or base
        frames.append(("idle0000", _squash_stretch(p_idle, 1.04, 0.96, 0.0, 0, 0, is_pixel)))
        frames.append(("idle0001", _squash_stretch(p_idle, 1.02, 0.98, 0.0, 0, 0, is_pixel)))
        frames.append(("idle0002", p_idle))
        frames.append(("idle0003", p_idle))

        # Directional poses (use user's custom pose if drawn, otherwise expressive auto-pose!)
        dir_specs = [
            ("singLEFT",  "left",  (0.98, 1.02,  0.14, -18, 0)),
            ("singDOWN",  "down",  (1.08, 0.89,  0.00,   0, 0)),
            ("singUP",    "up",    (0.93, 1.09,  0.00,   0, 0)),
            ("singRIGHT", "right", (0.98, 1.02, -0.14,  18, 0)),
        ]
        for anim_pref, pk, (sx, sy, sh, dx, dy) in dir_specs:
            if pk in norm:
                p_dir = norm[pk]
                # Punchy overshoot frame 0 -> settle frame 1
                frames.append((f"{anim_pref}0000", _squash_stretch(p_dir, 1.04, 0.97, sh * 0.25, dx * 0.25, 0, is_pixel)))
                frames.append((f"{anim_pref}0001", p_dir))
                frames.append((f"{anim_pref}0002", p_dir))
            else:
                p_main = _squash_stretch(p_idle, sx, sy, sh, dx, dy, is_pixel)
                p_punch = _squash_stretch(p_idle, sx * 1.03, sy * 0.97, sh * 1.25, dx * 1.25, dy, is_pixel)
                frames.append((f"{anim_pref}0000", p_punch))
                frames.append((f"{anim_pref}0001", p_main))
                frames.append((f"{anim_pref}0002", p_main))

        # Player Miss poses (subtle classic FNF purple/blue miss tint so misses feel authentic!)
        if role == "player":
            for anim_pref, pk, (sx, sy, sh, dx, dy) in dir_specs:
                src_p = norm.get(pk) or _squash_stretch(p_idle, sx, sy, sh, dx, dy, is_pixel)
                miss_f = _squash_stretch(src_p, 0.97, 1.02, -sh * 0.5, 0, 0, is_pixel, tint_rgb=(128, 90, 213))
                frames.append((f"{anim_pref}miss0000", miss_f))
                frames.append((f"{anim_pref}miss0001", miss_f))
    else:
        # Girlfriend / Speakers: danceLeft, danceRight, cheer, scared!
        p_dl = norm.get("danceLeft") or _squash_stretch(base, 1.02, 0.97, 0.06, -8, 0, is_pixel)
        p_dr = norm.get("danceRight") or _squash_stretch(base, 1.02, 0.97, -0.06, 8, 0, is_pixel)
        p_ch = norm.get("cheer") or _squash_stretch(base, 0.95, 1.08, 0.0, 0, 0, is_pixel)
        p_sc = norm.get("scared") or _squash_stretch(base, 1.05, 0.94, 0.04, 0, 0, is_pixel)

        frames.append(("danceLeft0000", _squash_stretch(p_dl, 1.03, 0.97, 0.03, -4, 0, is_pixel)))
        frames.append(("danceLeft0001", p_dl))
        frames.append(("danceLeft0002", p_dl))

        frames.append(("danceRight0000", _squash_stretch(p_dr, 1.03, 0.97, -0.03, 4, 0, is_pixel)))
        frames.append(("danceRight0001", p_dr))
        frames.append(("danceRight0002", p_dr))

        frames.append(("cheer0000", _squash_stretch(p_ch, 0.96, 1.05, 0.0, 0, 0, is_pixel)))
        frames.append(("cheer0001", p_ch))
        frames.append(("cheer0002", p_ch))

        frames.append(("scared0000", p_sc))
        frames.append(("scared0001", _squash_stretch(p_sc, 1.02, 0.98, -0.04, 3, 0, is_pixel)))

    return frames


# =============================================================================
# 5) MODDER SPARROW XML AUTO-INSPECTOR
# =============================================================================
def _detect_sparrow_prefixes(xml_bytes: bytes, role: str) -> dict[str, str]:
    """
    Parse any uploaded Sparrow `.xml` and auto-map its SubTexture prefixes to standard
    FNF animations (`idle`, `singLEFT`, `singDOWN`, `singUP`, `singRIGHT`, `danceLeft`, `danceRight`, etc.).
    """
    root = ET.fromstring(xml_bytes)
    names = [str(el.attrib.get("name") or "").strip() for el in root.findall("SubTexture")]
    names = [n for n in names if n]
    if not names:
        raise ValueError("El archivo XML Sparrow no contiene etiquetas <SubTexture> válidas.")

    # Group by prefix (strip trailing 4-digit frame counters like `0000`, `0012`)
    pref_order = []
    seen = set()
    for n in names:
        p = re.sub(r"\d{3,4}$", "", n)
        if not p:
            p = n
        if p not in seen:
            seen.add(p)
            pref_order.append(p)

    def _find(patterns: list[str], exclude: list[str] = None) -> str | None:
        excl = [e.lower() for e in (exclude or [])]
        for pat in patterns:
            rx = re.compile(pat, re.IGNORECASE)
            for p in pref_order:
                pl = p.lower()
                if any(e in pl for e in excl):
                    continue
                if rx.search(p):
                    return p
        return None

    fallback = pref_order[0]
    if role in ("player", "opponent"):
        idle = _find([r"\bidle\b", r"dance", r"stand", r"wait"], exclude=["miss", "dead", "death"]) or fallback
        s_left = _find([r"sing\s*left", r"\bleft\b", r"note\s*left"], exclude=["miss", "alt", "dead"]) or idle
        s_down = _find([r"sing\s*down", r"\bdown\b", r"note\s*down"], exclude=["miss", "alt", "dead"]) or idle
        s_up = _find([r"sing\s*up", r"\bup\b", r"note\s*up"], exclude=["miss", "alt", "dead"]) or idle
        s_right = _find([r"sing\s*right", r"\bright\b", r"note\s*right"], exclude=["miss", "alt", "dead"]) or idle
        out = {
            "idle": idle,
            "singLEFT": s_left,
            "singDOWN": s_down,
            "singUP": s_up,
            "singRIGHT": s_right,
        }
        if role == "player":
            out["singLEFTmiss"] = _find([r"left.*miss", r"miss.*left"]) or s_left
            out["singDOWNmiss"] = _find([r"down.*miss", r"miss.*down"]) or s_down
            out["singUPmiss"] = _find([r"up.*miss", r"miss.*up"]) or s_up
            out["singRIGHTmiss"] = _find([r"right.*miss", r"miss.*right"]) or s_right
        return out
    else:
        dl = _find([r"dance\s*left", r"gf\s*dancing", r"dancing\s*beat", r"\bidle\b"]) or fallback
        dr = _find([r"dance\s*right"]) or dl
        ch = _find([r"cheer", r"\bhey\b"]) or dl
        sc = _find([r"scared", r"fear", r"sad", r"cry"]) or dl
        return {
            "danceLeft": dl,
            "danceRight": dr,
            "cheer": ch,
            "scared": sc,
        }


# =============================================================================
# 6) V-SLICE & PSYCH CHARACTER JSON GENERATORS
# =============================================================================
def _build_vslice_character_json(
    char_id: str,
    display_name: str,
    role: str,
    prefixes: dict[str, str],
    scale: float = 1.0,
    is_pixel: bool = False,
    flip_x: bool = False,
    fps: int = 24,
) -> dict:
    """Build an official FNF V-Slice v0.8.6–0.8.9+ `"renderType": "sparrow"` character JSON."""
    anims = []
    if role in ("player", "opponent"):
        anims.append({"name": "idle", "prefix": prefixes["idle"], "frameRate": fps, "offsets": [0, 0]})
        for an in ("singLEFT", "singDOWN", "singUP", "singRIGHT"):
            anims.append({"name": an, "prefix": prefixes[an], "frameRate": fps, "offsets": [0, 0]})
        if role == "player":
            for an in ("singLEFTmiss", "singDOWNmiss", "singUPmiss", "singRIGHTmiss"):
                anims.append({"name": an, "prefix": prefixes.get(an, prefixes[an[:-4]]), "frameRate": fps, "offsets": [0, 0]})
            # Safe Game Over animations pointing to official bf-death so death NEVER crashes!
            anims.extend([
                {"assetPath": "shared:characters/bf-death", "name": "firstDeath", "prefix": "Death Intro", "offsets": [22, 15]},
                {"assetPath": "shared:characters/bf-death", "name": "deathLoop", "prefix": "Death Loop", "looped": True, "offsets": [22, 15]},
                {"assetPath": "shared:characters/bf-death", "name": "deathConfirm", "prefix": "Death Confirm", "offsets": [22, 15]},
            ])
        return {
            "version": "1.0.0",
            "name": display_name,
            "renderType": "sparrow",
            "assetPath": f"characters/{char_id}",
            "scale": round(float(scale), 3),
            "isPixel": bool(is_pixel),
            "flipX": bool(flip_x),
            "singTime": 8.0,
            "offsets": [0, 0],
            "cameraOffsets": [-18, 30] if role == "player" else [12, 8],
            "healthIcon": {
                "id": char_id,
                "isPixel": bool(is_pixel),
                "flipX": False,
                "scale": 1.0,
                "offsets": [0, 0],
            },
            "animations": anims,
        }
    else:
        dl = prefixes["danceLeft"]
        dr = prefixes["danceRight"]
        ch = prefixes.get("cheer", dl)
        sc = prefixes.get("scared", dl)
        return {
            "version": "1.0.0",
            "name": display_name,
            "renderType": "sparrow",
            "assetPath": f"characters/{char_id}",
            "startingAnimation": "danceRight",
            "scale": round(float(scale), 3),
            "isPixel": bool(is_pixel),
            "flipX": bool(flip_x),
            "offsets": [0, 0],
            "cameraOffsets": [10, 8],
            "animations": [
                {"name": "danceLeft", "prefix": dl, "frameRate": fps, "offsets": [0, 0]},
                {"name": "danceRight", "prefix": dr, "frameRate": fps, "offsets": [0, 0]},
                {"name": "idle", "prefix": dl, "frameRate": fps, "offsets": [0, 0]},
                {"name": "cheer", "prefix": ch, "frameRate": fps, "offsets": [0, 0]},
                {"name": "combo50", "prefix": ch, "frameRate": fps, "offsets": [0, 0]},
                {"name": "drop70", "prefix": sc, "frameRate": fps, "offsets": [0, 0]},
                {"name": "sad", "prefix": sc, "frameRate": fps, "offsets": [0, 0]},
                {"name": "scared", "prefix": sc, "frameRate": fps, "offsets": [0, 0]},
            ],
        }


def build_psych_character_json(vslice_data: dict, char_id: str, role: str = "opponent", icon_color=(0, 210, 255)) -> dict:
    """Convert any V-Slice Sparrow custom character JSON into native Psych Engine (0.6.3/0.7.3/1.0) format."""
    anims = []
    for a in (vslice_data.get("animations") or []):
        # Skip V-Slice animate-atlas death overrides that don't exist in Psych's Sparrow sheet
        if a.get("assetPath"):
            continue
        aname = str(a.get("name") or "").strip()
        if not aname:
            continue
        anims.append({
            "loop": bool(a.get("looped", False)),
            "offsets": list(a.get("offsets") or [0, 0]),
            "anim": aname,
            "fps": int(a.get("frameRate") or 24),
            "name": str(a.get("prefix") or aname),
            "indices": list(a.get("frameIndices") or []),
        })
    return {
        "animations": anims,
        "no_antialiasing": bool(vslice_data.get("isPixel", False)),
        "image": f"characters/{char_id}",
        "position": [0, 0],
        "healthicon": char_id,
        "flip_x": bool(vslice_data.get("flipX", role == "player")),
        "healthbar_colors": [int(icon_color[0]), int(icon_color[1]), int(icon_color[2])],
        "camera_position": [0, 0],
        "sing_duration": float(vslice_data.get("singTime") or 6.1),
        "scale": float(vslice_data.get("scale") or 1.0),
    }


def _hex_to_rgb(hex_str: str, fallback=(0, 210, 255)) -> tuple[int, int, int]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return fallback


# =============================================================================
# 7) MAIN CREATE / LIST / DELETE API
# =============================================================================
def create_custom_character(
    name: str,
    role: str,
    mode: str,
    image_bytes: bytes,
    xml_bytes: bytes = None,
    icon_bytes: bytes = None,
    scale: float = 1.0,
    is_pixel: bool = False,
    flip_x: bool = None,
    icon_color: str = "#38bdf8",
    pose_files: dict[str, bytes] = None,
) -> dict:
    """
    Create & install a complete custom FNF character into `MOD_DIR` (ready for PC V-Slice,
    Android ZIP, Psych Engine ZIP, live Skin Preview, auto-grounding, and auto TV-Head!).

    `mode`:
      - `"template"` : Uploaded downloadable grid template PNG (5 cols BF/Rival or 4 cols GF)
      - `"single"`   : Uploaded 1 transparent PNG -> auto-generates directional poses!
      - `"poses"`    : Uploaded separate PNGs per pose (`pose_files = {"idle": ..., "left": ...}`)
      - `"sparrow"`  : Uploaded existing Sparrow `.png` + `.xml` sheet (Modder mode)
    """
    role_k = str(role or "opponent").strip().lower()
    if role_k not in ("player", "opponent", "girlfriend"):
        role_k = "opponent"
    mode_k = str(mode or "template").strip().lower()

    clean_name = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑ()]", "", str(name or "").strip())[:32].strip()
    if not clean_name:
        clean_name = {"player": "Mi Boyfriend", "opponent": "Mi Rival", "girlfriend": "Mi Bocina"}[role_k]

    base_slug = slugify_song_id(clean_name)[:24] or role_k
    char_id = f"custom-{base_slug}"

    # Ensure unique ID if another custom skin exists with same slug (or overwrite if exact name match)
    existing = load_custom_characters_registry()
    used_ids = {e["id"] for e in existing}
    if char_id in used_ids:
        # Allow clean update if same role & id, otherwise suffix -2, -3...
        same = next((e for e in existing if e["id"] == char_id and e.get("role") == role_k), None)
        if not same:
            k = 2
            while f"{char_id}-{k}" in used_ids:
                k += 1
            char_id = f"{char_id}-{k}"

    if flip_x is None:
        flip_x = (role_k == "player")
    scale_val = max(0.35, min(2.5, float(scale or 1.0)))

    chars_data_dir = os.path.join(MOD_DIR, "data", "characters")
    chars_img_dir = os.path.join(MOD_DIR, "images", "characters")
    icons_dir = os.path.join(MOD_DIR, "images", "icons")
    prev_dir = os.path.join(MOD_DIR, "images", "char_previews")
    for d in (chars_data_dir, chars_img_dir, icons_dir, prev_dir):
        os.makedirs(d, exist_ok=True)

    sheet_png_path = os.path.join(chars_img_dir, f"{char_id}.png")
    sheet_xml_path = os.path.join(chars_img_dir, f"{char_id}.xml")
    char_json_path = os.path.join(chars_data_dir, f"{char_id}.json")
    icon_png_path = os.path.join(icons_dir, f"icon-{char_id}.png")
    prev_png_path = os.path.join(prev_dir, f"{char_id}.png")

    if mode_k == "sparrow":
        if not image_bytes or not xml_bytes:
            raise ValueError("En Modo Modder (Sparrow) debes subir tanto la imagen .png como el archivo .xml.")
        # Validate PNG & XML cleanly
        sheet_im = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
        prefixes = _detect_sparrow_prefixes(xml_bytes, role_k)
        # Update imagePath attribute in XML to match our saved filename
        root = ET.fromstring(xml_bytes)
        root.attrib["imagePath"] = f"{char_id}.png"
        xml_out = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode")
        sheet_im.save(sheet_png_path, format="PNG")
        with open(sheet_xml_path, "w", encoding="utf-8") as xf:
            xf.write(xml_out)

        # Grab first idle frame for preview & auto-icon
        first_pref = prefixes.get("idle") or prefixes.get("danceLeft") or ""
        idle_crop = None
        for el in root.findall("SubTexture"):
            nm = str(el.attrib.get("name") or "")
            if nm.lower().startswith(first_pref.lower()):
                x, y = int(float(el.attrib.get("x", 0))), int(float(el.attrib.get("y", 0)))
                w, h = int(float(el.attrib.get("width", 0))), int(float(el.attrib.get("height", 0)))
                if w > 0 and h > 0:
                    idle_crop = sheet_im.crop((x, y, x + w, y + h))
                    break
        if idle_crop is None:
            idle_crop = sheet_im.crop((0, 0, min(512, sheet_im.width), min(512, sheet_im.height)))
        json_scale = scale_val
        fps = 24
    else:
        poses: dict[str, Image.Image] = {}
        if mode_k == "poses" and pose_files:
            for pk, bts in pose_files.items():
                if bts:
                    im = Image.open(io.BytesIO(bts)).convert("RGBA")
                    if _has_visible_pixels(im):
                        poses[pk] = im
        else:
            if not image_bytes:
                raise ValueError("Sube una imagen PNG con tu personaje o la plantilla rellena.")
            raw_im = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
            if mode_k == "template":
                poses = _extract_grid_poses(raw_im, role_k)
                if not poses and _has_visible_pixels(raw_im):
                    poses = {"idle": raw_im}
            else:
                if _has_visible_pixels(raw_im):
                    poses = {"idle": raw_im}

        if not poses:
            raise ValueError("La imagen subida parece estar completamente vacía o transparente. Dibuja dentro de los cuadros transparentes de la plantilla.")

        frames = _build_pose_frames_for_role(poses, role_k, is_pixel=is_pixel, scale_mult=scale_val)
        atlas_im, xml_out = _pack_sparrow_atlas(frames, f"{char_id}.png")
        atlas_im.save(sheet_png_path, format="PNG", optimize=True)
        with open(sheet_xml_path, "w", encoding="utf-8") as xf:
            xf.write(xml_out)

        idle_crop = frames[0][1]
        if role_k in ("player", "opponent"):
            prefixes = {
                "idle": "idle",
                "singLEFT": "singLEFT",
                "singDOWN": "singDOWN",
                "singUP": "singUP",
                "singRIGHT": "singRIGHT",
            }
            if role_k == "player":
                prefixes.update({
                    "singLEFTmiss": "singLEFTmiss",
                    "singDOWNmiss": "singDOWNmiss",
                    "singUPmiss": "singUPmiss",
                    "singRIGHTmiss": "singRIGHTmiss",
                })
        else:
            prefixes = {
                "danceLeft": "danceLeft",
                "danceRight": "danceRight",
                "cheer": "cheer",
                "scared": "scared",
            }
        # Scale was already baked into the normalized atlas so V-Slice scale = 1.0!
        json_scale = 1.0
        fps = 14

    # Write V-Slice Character JSON
    vslice_json = _build_vslice_character_json(
        char_id=char_id,
        display_name=clean_name,
        role=role_k,
        prefixes=prefixes,
        scale=json_scale,
        is_pixel=is_pixel,
        flip_x=flip_x,
        fps=fps,
    )
    with open(char_json_path, "w", encoding="utf-8") as jf:
        json.dump(vslice_json, jf, indent=2, ensure_ascii=False)

    # Write Health Icon (300x150) for BF & Rival
    icon_im = _build_auto_health_icon(idle_crop, custom_icon_bytes=icon_bytes, is_pixel=is_pixel)
    icon_im.save(icon_png_path, format="PNG", optimize=True)

    # Write crisp 160x160 Portrait Preview so Studio & Mobile load it instantly!
    from .char_previews import _frame_portrait, clear_preview_cache
    prev_bytes = _frame_portrait(idle_crop, is_pixel=is_pixel, flip_x=False, size=160)
    with open(prev_png_path, "wb") as pf:
        pf.write(prev_bytes)

    # Update persistent custom characters registry
    rgb_col = _hex_to_rgb(icon_color)
    entry = {
        "id": char_id,
        "name": clean_name,
        "role": role_k,
        "mode": mode_k,
        "scale": round(scale_val, 2),
        "isPixel": bool(is_pixel),
        "flipX": bool(flip_x),
        "iconColor": list(rgb_col),
        "iconColorHex": f"#{rgb_col[0]:02x}{rgb_col[1]:02x}{rgb_col[2]:02x}",
        "createdAt": int(time.time()),
    }
    entries = [e for e in existing if e["id"] != char_id]
    entries.insert(0, entry)
    save_custom_characters_registry(entries)

    # Clear preview & geometry caches so new sprite & auto TV-Head take effect immediately!
    clear_preview_cache()
    return entry


# =============================================================================
# 8) PSYCH ENGINE (.JSON + .PNG + .XML) -> FNF MOBILE / V-SLICE CONVERTER!
# =============================================================================
def convert_psych_character_to_vslice(
    psych_json_bytes: bytes,
    image_bytes: bytes,
    xml_bytes: bytes,
    name: str = "",
    role: str = "opponent",
    icon_bytes: bytes = None,
    scale_override: float = None,
    flip_x_override: bool = None,
    is_pixel_override: bool = None,
) -> dict:
    """
    Convert a native Psych Engine (0.6.3 / 0.7.3 / 1.0) character package
    (`.json` + Sparrow `.png` + `.xml` + optional `icon-*.png`) directly into
    FNF V-Slice 0.8.6–0.8.9+ / FNF Mobile format and install it into `MOD_DIR`!
    """
    if not psych_json_bytes:
        raise ValueError("Sube el archivo .json del personaje de Psych Engine.")
    if not image_bytes or not xml_bytes:
        raise ValueError("Sube también la hoja Sparrow (.png) y el archivo de animaciones (.xml) del personaje.")

    try:
        pdata = json.loads(psych_json_bytes.decode("utf-8-sig", errors="replace"))
    except Exception as exc:
        raise ValueError(f"El archivo .json de Psych Engine no es JSON válido: {exc}") from exc
    if not isinstance(pdata, dict):
        raise ValueError("El archivo .json de Psych Engine debe ser un objeto JSON con 'animations'.")

    role_k = str(role or "opponent").strip().lower()
    if role_k not in ("player", "opponent", "girlfriend"):
        role_k = "opponent"

    # Derive display name from user input or Psych JSON `healthicon` / `image`
    raw_img = str(pdata.get("image") or "").replace("\\", "/").split("/")[-1]
    raw_icon = str(pdata.get("healthicon") or "").strip()
    inferred_name = str(name or "").strip() or raw_icon or raw_img or "Personaje Psych"
    clean_name = re.sub(r"[^\w\s\-áéíóúÁÉÍÓÚñÑ()]", "", inferred_name)[:32].strip() or "Personaje Psych"

    base_slug = slugify_song_id(clean_name)[:24] or "psych"
    char_id = f"custom-{base_slug}"
    existing = load_custom_characters_registry()
    used_ids = {e["id"] for e in existing}
    if char_id in used_ids:
        same = next((e for e in existing if e["id"] == char_id and e.get("role") == role_k), None)
        if not same:
            k = 2
            while f"{char_id}-{k}" in used_ids:
                k += 1
            char_id = f"{char_id}-{k}"

    # Validate & patch Sparrow PNG + XML
    sheet_im = Image.open(io.BytesIO(image_bytes)).convert("RGBA")
    try:
        xml_root = ET.fromstring(xml_bytes)
    except Exception as exc:
        raise ValueError(f"El archivo .xml Sparrow no es válido: {exc}") from exc

    # Gather real XML prefixes (for case-insensitive fuzzy validation)
    xml_sub_names = [str(el.attrib.get("name") or "") for el in xml_root.findall("SubTexture")]
    if not xml_sub_names:
        raise ValueError("El archivo .xml no contiene etiquetas <SubTexture>.")

    def _resolve_xml_prefix(want_pref: str) -> str:
        wp = str(want_pref or "").strip()
        if not wp:
            return ""
        if any(nm.startswith(wp) for nm in xml_sub_names):
            return wp
        wlow = wp.lower()
        for nm in xml_sub_names:
            if nm.lower().startswith(wlow):
                return nm[:len(wp)]
        return wp

    # Read Psych Engine properties with optional user overrides
    p_scale = float(pdata.get("scale", 1.0) or 1.0)
    scale_val = max(0.25, min(4.0, float(scale_override if scale_override is not None else p_scale)))
    p_pixel = bool(pdata.get("no_antialiasing", False))
    is_pixel = bool(is_pixel_override) if is_pixel_override is not None else p_pixel
    p_flip = bool(pdata.get("flip_x", role_k == "player"))
    flip_x = bool(flip_x_override) if flip_x_override is not None else p_flip
    sing_time = max(2.0, min(12.0, float(pdata.get("sing_duration", 6.1) or 6.1)))

    hb_cols = pdata.get("healthbar_colors")
    if isinstance(hb_cols, (list, tuple)) and len(hb_cols) >= 3:
        rgb_col = (
            max(0, min(255, int(hb_cols[0]))),
            max(0, min(255, int(hb_cols[1]))),
            max(0, min(255, int(hb_cols[2]))),
        )
    else:
        rgb_col = (56, 189, 248)

    # Convert Psych `animations[]` -> V-Slice `animations[]` (preserving exact relative offsets & indices!)
    p_anims = pdata.get("animations") or []
    base_ox, base_oy = 0, 0
    for pa in p_anims:
        if not isinstance(pa, dict):
            continue
        an = str(pa.get("anim") or "").strip()
        if an in ("idle", "danceLeft"):
            offs = pa.get("offsets") or [0, 0]
            if isinstance(offs, (list, tuple)) and len(offs) >= 2:
                base_ox, base_oy = int(round(float(offs[0]))), int(round(float(offs[1])))
            break

    vslice_anims = []
    seen_anim_names = set()
    first_idle_pref = ""
    for pa in p_anims:
        if not isinstance(pa, dict):
            continue
        an = str(pa.get("anim") or "").strip()
        pref = _resolve_xml_prefix(pa.get("name") or "")
        if not an or not pref:
            continue
        offs = pa.get("offsets") or [0, 0]
        ox = int(round(float(offs[0]))) - base_ox if (isinstance(offs, (list, tuple)) and len(offs) >= 2) else 0
        oy = int(round(float(offs[1]))) - base_oy if (isinstance(offs, (list, tuple)) and len(offs) >= 2) else 0
        fps = max(1, min(60, int(round(float(pa.get("fps", 24) or 24)))))
        looped = bool(pa.get("loop", False))
        indices = pa.get("indices") if isinstance(pa.get("indices"), list) else []
        clean_idx = [int(i) for i in indices if isinstance(i, (int, float))]

        entry_a = {
            "name": an,
            "prefix": pref,
            "frameRate": fps,
            "offsets": [ox, oy],
        }
        if looped:
            entry_a["looped"] = True
        if clean_idx:
            entry_a["frameIndices"] = clean_idx
        vslice_anims.append(entry_a)
        seen_anim_names.add(an)
        if not first_idle_pref and an in ("idle", "danceLeft"):
            first_idle_pref = pref

    # Fallback if Psych JSON had no valid animations -> auto-detect from XML
    if not vslice_anims:
        prefixes = _detect_sparrow_prefixes(xml_bytes, role_k)
        vslice_json = _build_vslice_character_json(
            char_id=char_id, display_name=clean_name, role=role_k,
            prefixes=prefixes, scale=scale_val, is_pixel=is_pixel, flip_x=flip_x, fps=24,
        )
        first_idle_pref = prefixes.get("idle") or prefixes.get("danceLeft") or ""
    else:
        # Ensure required core V-Slice animations exist so FNF Mobile NEVER throws null animation errors!
        fallback_pref = first_idle_pref or vslice_anims[0]["prefix"]
        if role_k == "girlfriend":
            if "danceLeft" not in seen_anim_names and "idle" in seen_anim_names:
                idle_a = next(a for a in vslice_anims if a["name"] == "idle")
                vslice_anims.append({**idle_a, "name": "danceLeft"})
                vslice_anims.append({**idle_a, "name": "danceRight"})
                seen_anim_names.update({"danceLeft", "danceRight"})
            if "hey" in seen_anim_names and "cheer" not in seen_anim_names:
                hey_a = next(a for a in vslice_anims if a["name"] == "hey")
                vslice_anims.append({**hey_a, "name": "cheer"})
                vslice_anims.append({**hey_a, "name": "combo50"})
            if "scared" in seen_anim_names and "drop70" not in seen_anim_names:
                sc_a = next(a for a in vslice_anims if a["name"] == "scared")
                vslice_anims.append({**sc_a, "name": "drop70"})
                vslice_anims.append({**sc_a, "name": "sad"})
        else:
            for req in ("idle", "singLEFT", "singDOWN", "singUP", "singRIGHT"):
                if req not in seen_anim_names:
                    vslice_anims.append({"name": req, "prefix": fallback_pref, "frameRate": 24, "offsets": [0, 0]})
            if role_k == "player":
                # Guarantee safe miss animations & V-Slice Game Over fallback!
                for d_nm in ("LEFT", "DOWN", "UP", "RIGHT"):
                    miss_nm = f"sing{d_nm}miss"
                    if miss_nm not in seen_anim_names:
                        base_a = next((a for a in vslice_anims if a["name"] == f"sing{d_nm}"), vslice_anims[0])
                        vslice_anims.append({**base_a, "name": miss_nm})
                if "firstDeath" not in seen_anim_names:
                    vslice_anims.extend([
                        {"name": "firstDeath", "prefix": "BF dies", "assetPath": "characters/bf-death", "renderType": "animateatlas", "frameRate": 24, "offsets": [37, 11]},
                        {"name": "deathLoop", "prefix": "BF Dead Loop", "assetPath": "characters/bf-death", "renderType": "animateatlas", "frameRate": 24, "looped": True, "offsets": [37, 5]},
                        {"name": "deathConfirm", "prefix": "BF Dead confirm", "assetPath": "characters/bf-death", "renderType": "animateatlas", "frameRate": 24, "offsets": [37, 69]},
                    ])

        cam_p = pdata.get("camera_position")
        cam_off = [int(round(float(cam_p[0]))), int(round(float(cam_p[1])))] if (isinstance(cam_p, (list, tuple)) and len(cam_p) >= 2) else [0, 0]

        vslice_json = {
            "version": "1.0.0",
            "name": clean_name,
            "renderType": "sparrow",
            "assetPath": f"characters/{char_id}",
            "scale": round(scale_val, 3),
            "healthIcon": {"id": char_id, "scale": 1.0, "flipX": False, "isPixel": bool(is_pixel), "offsets": [0, 0]},
            "startingAnimation": "danceLeft" if (role_k == "girlfriend" and "danceLeft" in seen_anim_names) else "idle",
            "flipX": bool(flip_x),
            "isPixel": bool(is_pixel),
            "singTime": round(sing_time, 2),
            "danceEvery": 1 if role_k == "girlfriend" else 2,
            "offsets": [0, 0],
            "cameraOffsets": cam_off,
            "animations": vslice_anims,
        }

    # Save assets into MOD_DIR
    chars_data_dir = os.path.join(MOD_DIR, "data", "characters")
    chars_img_dir = os.path.join(MOD_DIR, "images", "characters")
    icons_dir = os.path.join(MOD_DIR, "images", "icons")
    prev_dir = os.path.join(MOD_DIR, "images", "char_previews")
    for d in (chars_data_dir, chars_img_dir, icons_dir, prev_dir):
        os.makedirs(d, exist_ok=True)

    sheet_png_path = os.path.join(chars_img_dir, f"{char_id}.png")
    sheet_xml_path = os.path.join(chars_img_dir, f"{char_id}.xml")
    char_json_path = os.path.join(chars_data_dir, f"{char_id}.json")
    icon_png_path = os.path.join(icons_dir, f"icon-{char_id}.png")
    prev_png_path = os.path.join(prev_dir, f"{char_id}.png")

    xml_root.attrib["imagePath"] = f"{char_id}.png"
    xml_out = '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(xml_root, encoding="unicode")
    sheet_im.save(sheet_png_path, format="PNG")
    with open(sheet_xml_path, "w", encoding="utf-8") as xf:
        xf.write(xml_out)
    with open(char_json_path, "w", encoding="utf-8") as jf:
        json.dump(vslice_json, jf, indent=2, ensure_ascii=False)

    # Grab first idle frame for auto-icon & Studio portrait preview
    idle_crop = None
    for el in xml_root.findall("SubTexture"):
        nm = str(el.attrib.get("name") or "")
        if first_idle_pref and nm.lower().startswith(first_idle_pref.lower()):
            x, y = int(float(el.attrib.get("x", 0))), int(float(el.attrib.get("y", 0)))
            w, h = int(float(el.attrib.get("width", 0))), int(float(el.attrib.get("height", 0)))
            if w > 0 and h > 0:
                idle_crop = sheet_im.crop((x, y, x + w, y + h))
                break
    if idle_crop is None:
        idle_crop = sheet_im.crop((0, 0, min(512, sheet_im.width), min(512, sheet_im.height)))

    icon_im = _build_auto_health_icon(idle_crop, custom_icon_bytes=icon_bytes, is_pixel=is_pixel)
    icon_im.save(icon_png_path, format="PNG", optimize=True)

    from .char_previews import _frame_portrait, clear_preview_cache
    prev_bytes = _frame_portrait(idle_crop, is_pixel=is_pixel, flip_x=False, size=160)
    with open(prev_png_path, "wb") as pf:
        pf.write(prev_bytes)

    entry = {
        "id": char_id,
        "name": clean_name,
        "role": role_k,
        "mode": "psych_port",
        "scale": round(scale_val, 2),
        "isPixel": bool(is_pixel),
        "flipX": bool(flip_x),
        "iconColor": list(rgb_col),
        "iconColorHex": f"#{rgb_col[0]:02x}{rgb_col[1]:02x}{rgb_col[2]:02x}",
        "animsConverted": len(vslice_anims),
        "createdAt": int(time.time()),
    }
    entries = [e for e in existing if e["id"] != char_id]
    entries.insert(0, entry)
    save_custom_characters_registry(entries)
    clear_preview_cache()
    return entry


def build_custom_character_mobile_zip(char_id: str, fnf_version: str = "0.8.0") -> tuple[bytes, str]:
    """
    Package a single converted/custom character into a standalone Polymod `.zip`
    ready to drop directly into FNF Mobile (`mods/`) or FNF V-Slice PC!
    """
    import zipfile
    cid = re.sub(r"[^a-zA-Z0-9_-]", "", str(char_id or "").strip())
    cj = os.path.join(MOD_DIR, "data", "characters", f"{cid}.json")
    cp = os.path.join(MOD_DIR, "images", "characters", f"{cid}.png")
    cx = os.path.join(MOD_DIR, "images", "characters", f"{cid}.xml")
    ci = os.path.join(MOD_DIR, "images", "icons", f"icon-{cid}.png")
    if not (os.path.isfile(cj) and os.path.isfile(cp) and os.path.isfile(cx)):
        raise FileNotFoundError(f"No se encontraron los archivos del personaje '{cid}'.")

    cmeta = json.load(open(cj, "r", encoding="utf-8"))
    cname = str(cmeta.get("name") or cid)
    api_ver = str(fnf_version or "0.8.0").strip()
    if api_ver not in ("0.8.0", "0.8.6", "0.8.7", "0.8.8", "0.8.9"):
        api_ver = "0.8.0"

    polymod_meta = {
        "title": f"FNF Skin - {cname} (Psych->Mobile)",
        "description": f"Personaje '{cname}' portado a FNF Mobile / V-Slice con FNF MiMusica Studio.",
        "author": "FNF MiMusica Studio",
        "api_version": api_ver,
        "mod_version": "1.0.0",
        "license": "Apache-2.0",
    }
    readme_txt = (
        f"============================================================\n"
        f"  Personaje FNF Mobile / V-Slice: {cname} ({cid})\n"
        f"  Convertido con FNF MiMusica Studio\n"
        f"============================================================\n\n"
        f"COMO INSTALAR EN FNF MOBILE (Android 0.8.6 - 0.8.9+):\n"
        f"1. Abre Friday Night Funkin' Mobile -> Options -> Open Data Folder -> mods/\n"
        f"2. Copia ESTE archivo .zip directamente dentro de mods/ (sin descomprimir)\n"
        f"   o extraelo con ZArchiver en mods/{cid}/\n"
        f"3. Reinicia FNF Mobile. El personaje quedara disponible como '{cid}'\n"
        f"   (y tambien se incluye automaticamente si exportas tus canciones\n"
        f"   con MiMusica.zip desde el Studio).\n"
    )

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("_polymod_meta.json", json.dumps(polymod_meta, indent=2, ensure_ascii=False).encode("utf-8"))
        zf.writestr("LEEME_MOBILE.txt", readme_txt.encode("utf-8"))
        zf.write(cj, f"data/characters/{cid}.json")
        zf.write(cp, f"images/characters/{cid}.png", compress_type=zipfile.ZIP_STORED)
        zf.write(cx, f"images/characters/{cid}.xml")
        if os.path.isfile(ci):
            zf.write(ci, f"images/icons/icon-{cid}.png", compress_type=zipfile.ZIP_STORED)

    dl_name = f"Skin-{cid}-FNF-Mobile.zip"
    return buf.getvalue(), dl_name


def delete_custom_character(char_id: str) -> bool:
    cid = re.sub(r"[^a-zA-Z0-9_-]", "", str(char_id or "").strip())
    if not cid.startswith("custom-"):
        raise ValueError("Solo se pueden eliminar skins personalizadas creadas en el Studio.")
    entries = load_custom_characters_registry()
    new_entries = [e for e in entries if e.get("id") != cid]
    save_custom_characters_registry(new_entries)

    paths = [
        os.path.join(MOD_DIR, "data", "characters", f"{cid}.json"),
        os.path.join(MOD_DIR, "images", "characters", f"{cid}.png"),
        os.path.join(MOD_DIR, "images", "characters", f"{cid}.xml"),
        os.path.join(MOD_DIR, "images", "icons", f"icon-{cid}.png"),
        os.path.join(MOD_DIR, "images", "char_previews", f"{cid}.png"),
    ]
    for p in paths:
        if os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass
    from .char_previews import clear_preview_cache
    clear_preview_cache()
    return len(new_entries) != len(entries)
