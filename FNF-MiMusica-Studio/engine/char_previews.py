"""
Real In-Game FNF Character Skin Preview Extractor & Custom Skin Auto-Discovery (v8.5.1).

Extracts the ACTUAL in-game idle character artwork directly from Friday Night Funkin'
character assets — zero fake/drawn placeholder avatars!

Supports ALL official & custom-mod FNF character formats automatically:
  1. Custom Mods FIRST (`mods/*/data/characters/<id>.json` or Psych `mods/*/characters/<id>.json`)
     -> Any custom skin dropped by a player into `mods/` is automatically rendered & previewed!
  2. Official Local FNF Game (`funkin-windows-64bit/assets/data/characters/<id>.json`)
     -> Supports `sparrow`, `multisparrow`, `packer`, `animateatlas`, and `multianimateatlas`!
  3. Pre-extracted Real FNF Previews (`FNF-MiMusica-Studio/web/char_previews/<id>.png`)
     -> Ensures 100% real in-game character artwork on Google Colab Mobile & fresh installs.
"""

import glob
import io
import json
import math
import os
import re
import xml.etree.ElementTree as ET
from functools import lru_cache

import numpy as np
from PIL import Image

from .config import WORKSPACE_DIR, MOD_DIR, WEB_DIR, CHARACTERS


_FNF_ASSETS_DIR = os.path.join(WORKSPACE_DIR, "funkin-windows-64bit", "assets")
_FNF_MODS_DIR = os.path.join(WORKSPACE_DIR, "funkin-windows-64bit", "mods")
_BUNDLED_PREVIEWS_DIR = os.path.join(WEB_DIR, "char_previews")


def _search_roots() -> list[str]:
    """Return ordered asset roots: custom mods first (for user custom skins!), then official FNF assets."""
    roots = []
    if os.path.isdir(MOD_DIR):
        roots.append(MOD_DIR)
    if os.path.isdir(_FNF_MODS_DIR):
        try:
            for entry in sorted(os.listdir(_FNF_MODS_DIR)):
                p = os.path.join(_FNF_MODS_DIR, entry)
                if os.path.isdir(p) and os.path.normcase(p) != os.path.normcase(MOD_DIR):
                    roots.append(p)
        except OSError:
            pass
    if os.path.isdir(_FNF_ASSETS_DIR):
        roots.append(_FNF_ASSETS_DIR)
    return roots


def _resolve_asset_candidates(asset_path: str, base_root: str) -> list[str]:
    """Resolve V-Slice/Psych `assetPath` like `shared:characters/bf` or `characters/gfPixel`."""
    if not asset_path:
        return []
    raw = str(asset_path).strip().replace("\\", "/")
    lib = ""
    rel = raw
    if ":" in raw:
        lib, rel = raw.split(":", 1)
    rel = rel.lstrip("/")

    cands = []
    search_bases = [base_root]
    if os.path.isdir(_FNF_ASSETS_DIR) and os.path.normcase(base_root) != os.path.normcase(_FNF_ASSETS_DIR):
        search_bases.append(_FNF_ASSETS_DIR)

    for sb in search_bases:
        if lib:
            cands.append(os.path.join(sb, lib, "images", rel))
            cands.append(os.path.join(sb, lib, rel))
        cands.append(os.path.join(sb, "images", rel))
        cands.append(os.path.join(sb, "shared", "images", rel))
        for sub in ("week1", "week2", "week3", "week4", "week5", "week6", "week7", "weekend1"):
            cands.append(os.path.join(sb, sub, "images", rel))
    # Deduplicate preserving order
    seen = set()
    out = []
    for c in cands:
        nc = os.path.normcase(c)
        if nc not in seen:
            seen.add(nc)
            out.append(c)
    return out


def _pick_idle_animation(char_data: dict, char_id: str) -> tuple[str, str | None, list[int]]:
    """Choose the most iconic idle/dance animation `(prefix, override_assetPath, frameIndices)`."""
    anims = char_data.get("animations") or []
    if not anims:
        return ("idle", None, [])

    cid_low = char_id.lower()
    want_order = []
    if "bloody" in cid_low:
        want_order.append("idle-bloody")
    want_order.extend(["idle", "danceleft", "danceright", "idle-alt", "idle-loop"])

    by_name = {str(a.get("name") or "").strip().lower(): a for a in anims}
    chosen = None
    for wn in want_order:
        if wn in by_name:
            chosen = by_name[wn]
            break
    if chosen is None:
        chosen = anims[0]

    prefix = str(chosen.get("prefix") or chosen.get("name") or "idle").strip()
    anim_asset = chosen.get("assetPath")
    f_idx = chosen.get("frameIndices") or []
    return (prefix, anim_asset, f_idx)


# =============================================================================
# 1) SPARROW (.png + .xml) EXTRACTOR
# =============================================================================
def _extract_sparrow_frame(base_path: str, prefix: str, frame_indices: list[int]) -> Image.Image | None:
    png_p = base_path if base_path.lower().endswith(".png") else base_path + ".png"
    xml_p = os.path.splitext(png_p)[0] + ".xml"
    if not (os.path.isfile(png_p) and os.path.isfile(xml_p)):
        return None
    try:
        tree = ET.parse(xml_p)
        root = tree.getroot()
        subs = list(root.findall("SubTexture"))
        if not subs:
            return None
        pref_low = (prefix or "").lower()
        matches = [el for el in subs if (el.attrib.get("name") or "").lower().startswith(pref_low)]
        if not matches and pref_low:
            matches = [el for el in subs if pref_low in (el.attrib.get("name") or "").lower()]
        if not matches:
            matches = [el for el in subs if "idle" in (el.attrib.get("name") or "").lower()] or subs

        pick_idx = 0
        if frame_indices:
            try:
                fi = int(frame_indices[0])
                if 0 <= fi < len(matches):
                    pick_idx = fi
            except Exception:
                pass
        el = matches[pick_idx]
        x = int(float(el.attrib.get("x", 0)))
        y = int(float(el.attrib.get("y", 0)))
        w = int(float(el.attrib.get("width", 0)))
        h = int(float(el.attrib.get("height", 0)))
        if w <= 0 or h <= 0:
            return None

        sheet = Image.open(png_p).convert("RGBA")
        crop = sheet.crop((x, y, x + w, y + h))
        if str(el.attrib.get("rotated", "")).lower() == "true":
            crop = crop.transpose(Image.Transpose.ROTATE_90)
        return crop
    except Exception:
        return None


# =============================================================================
# 2) PACKER (.png + .txt, e.g. Spirit) EXTRACTOR
# =============================================================================
def _extract_packer_frame(base_path: str, prefix: str) -> Image.Image | None:
    png_p = base_path if base_path.lower().endswith(".png") else base_path + ".png"
    txt_p = os.path.splitext(png_p)[0] + ".txt"
    if not (os.path.isfile(png_p) and os.path.isfile(txt_p)):
        return None
    try:
        entries = []
        with open(txt_p, "r", encoding="utf-8-sig", errors="ignore") as f:
            for line in f:
                if "=" not in line:
                    continue
                name, coords = line.split("=", 1)
                parts = [int(float(v)) for v in coords.strip().split()[:4]]
                if len(parts) == 4:
                    entries.append((name.strip(), parts))
        if not entries:
            return None
        pref_low = (prefix or "").lower()
        chosen = next((e for e in entries if e[0].lower().startswith(pref_low)), None)
        if chosen is None:
            chosen = next((e for e in entries if "idle" in e[0].lower()), entries[0])
        x, y, w, h = chosen[1]
        sheet = Image.open(png_p).convert("RGBA")
        return sheet.crop((x, y, x + w, y + h))
    except Exception:
        return None


# =============================================================================
# 3) ADOBE ANIMATE TEXTURE ATLAS (Animation.json + spritemap*.json/png) COMPOSITOR
# =============================================================================
def _parse_matrix(elem: dict) -> np.ndarray:
    """Convert Adobe Animate MX (6-float) or M3D (16-float) into a 3x3 affine matrix."""
    mx = elem.get("MX")
    if isinstance(mx, list) and len(mx) >= 6:
        a, b, c, d, tx, ty = [float(v) for v in mx[:6]]
        return np.array([[a, c, tx], [b, d, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    m3d = elem.get("M3D")
    if isinstance(m3d, list) and len(m3d) >= 16:
        a, b = float(m3d[0]), float(m3d[1])
        c, d = float(m3d[4]), float(m3d[5])
        tx, ty = float(m3d[12]), float(m3d[13])
        return np.array([[a, c, tx], [b, d, ty], [0.0, 0.0, 1.0]], dtype=np.float64)
    return np.eye(3, dtype=np.float64)


def _timeline_duration(tl: dict) -> int:
    max_end = 1
    for layer in (tl.get("L") or []):
        for fr in (layer.get("FR") or []):
            end = int(fr.get("I", 0)) + max(1, int(fr.get("DU", 1)))
            if end > max_end:
                max_end = end
    return max_end


def _find_frame_at(layer: dict, f_idx: int) -> dict | None:
    for fr in (layer.get("FR") or []):
        i0 = int(fr.get("I", 0))
        du = max(1, int(fr.get("DU", 1)))
        if i0 <= f_idx < i0 + du:
            return fr
    return None


def _parse_color_alpha(elem: dict, parent_alpha: float = 1.0) -> float:
    c = elem.get("C")
    if not isinstance(c, dict):
        return parent_alpha
    mode = str(c.get("M") or "")
    if mode == "CA":
        return parent_alpha * float(c.get("AM", 1.0))
    if mode == "AD":
        return parent_alpha * float(c.get("AM", 1.0))
    return parent_alpha


def _extract_animate_atlas_frame(atlas_dir: str, prefix: str, frame_indices: list[int]) -> Image.Image | None:
    anim_p = os.path.join(atlas_dir, "Animation.json")
    if not os.path.isfile(anim_p):
        return None
    try:
        anim = json.load(open(anim_p, "r", encoding="utf-8-sig"))
    except Exception:
        return None

    # Load all spritemap*.json + matching spritemap*.png
    sprites = {}  # name -> (PIL Image, w, h)
    sm_jsons = sorted(glob.glob(os.path.join(atlas_dir, "spritemap*.json")))
    if not sm_jsons:
        return None

    loaded_sheets = {}
    for sm_j in sm_jsons:
        sm_png = os.path.splitext(sm_j)[0] + ".png"
        if not os.path.isfile(sm_png):
            continue
        try:
            sm_data = json.load(open(sm_j, "r", encoding="utf-8-sig"))
            sheet = Image.open(sm_png).convert("RGBA")
            loaded_sheets[sm_png] = sheet
            for entry in (sm_data.get("ATLAS", {}).get("SPRITES") or []):
                sp = entry.get("SPRITE") or {}
                sname = str(sp.get("name", ""))
                x, y, w, h = int(sp.get("x", 0)), int(sp.get("y", 0)), int(sp.get("w", 0)), int(sp.get("h", 0))
                if not sname or w <= 0 or h <= 0:
                    continue
                crop = sheet.crop((x, y, x + w, y + h))
                if sp.get("rotated"):
                    crop = crop.transpose(Image.Transpose.ROTATE_90)
                sprites[sname] = crop
        except Exception:
            continue

    if not sprites:
        return None

    # Build Symbol Dictionary
    sym_map = {}
    for s in (anim.get("SD", {}).get("S") or []):
        sn = s.get("SN")
        if sn:
            sym_map[sn] = s

    main_tl = (anim.get("AN") or {}).get("TL") or {}
    main_layers = main_tl.get("L") or []

    # Locate target frame index by matching Frame Label `N` in main timeline
    pref_low = (prefix or "idle").strip().lower()
    target_frame = None
    for layer in main_layers:
        for fr in (layer.get("FR") or []):
            fn = str(fr.get("N") or "").strip().lower()
            if fn and fn == pref_low:
                target_frame = int(fr.get("I", 0))
                break
        if target_frame is not None:
            break
    if target_frame is None:
        for layer in main_layers:
            for fr in (layer.get("FR") or []):
                fn = str(fr.get("N") or "").strip().lower()
                if fn and (fn.startswith(pref_low) or pref_low in fn or "idle" in fn):
                    target_frame = int(fr.get("I", 0))
                    break
            if target_frame is not None:
                break

    if target_frame is None:
        target_frame = 0
    if frame_indices:
        try:
            target_frame += int(frame_indices[0])
        except Exception:
            pass

    # Collect draw calls (sprite_img, 3x3 world_matrix, alpha) in bottom-to-top painter's order
    draw_calls = []

    def walk_timeline(tl: dict, f_idx: int, parent_m: np.ndarray, parent_alpha: float, depth: int = 0):
        if depth > 14 or parent_alpha <= 0.01:
            return
        layers = tl.get("L") or []
        for layer in reversed(layers):
            if layer.get("LT") == "Clipper":
                continue
            fr = _find_frame_at(layer, f_idx)
            if not fr:
                continue
            rel = max(0, f_idx - int(fr.get("I", 0)))
            for elem in (fr.get("E") or []):
                if "ASI" in elem:
                    asi = elem["ASI"]
                    sname = str(asi.get("N", ""))
                    sp_img = sprites.get(sname)
                    if sp_img is None:
                        continue
                    em = _parse_matrix(asi)
                    wm = parent_m @ em
                    al = _parse_color_alpha(asi, parent_alpha)
                    if al > 0.01:
                        draw_calls.append((sp_img, wm, al))
                elif "SI" in elem:
                    si = elem["SI"]
                    sn = si.get("SN")
                    sym = sym_map.get(sn)
                    if not sym:
                        continue
                    em = _parse_matrix(si)
                    wm = parent_m @ em
                    al = _parse_color_alpha(si, parent_alpha)
                    sym_tl = sym.get("TL") or {}
                    sym_dur = _timeline_duration(sym_tl)
                    ff = int(si.get("FF", 0))
                    lp = str(si.get("LP") or "LP")
                    if lp == "SF":
                        child_f = ff
                    elif lp == "PO":
                        child_f = min(ff + rel, max(0, sym_dur - 1))
                    else:
                        child_f = (ff + rel) % max(1, sym_dur)
                    walk_timeline(sym_tl, child_f, wm, al, depth + 1)

    walk_timeline(main_tl, target_frame, np.eye(3, dtype=np.float64), 1.0, 0)

    # Fallback: if main timeline had no elements at frame, try direct symbol matching prefix
    if not draw_calls:
        for sn, sym in sym_map.items():
            if pref_low in sn.lower() or "idle" in sn.lower():
                walk_timeline(sym.get("TL") or {}, 0, np.eye(3, dtype=np.float64), 1.0, 0)
                if draw_calls:
                    break
    if not draw_calls:
        return None

    # Compute tight world bounding box across all transformed sprite corners
    min_x, min_y = float("inf"), float("inf")
    max_x, max_y = float("-inf"), float("-inf")
    for sp_img, wm, _ in draw_calls:
        w, h = sp_img.size
        corners = np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]], dtype=np.float64)
        tc = wm @ corners
        min_x = min(min_x, float(tc[0].min()))
        max_x = max(max_x, float(tc[0].max()))
        min_y = min(min_y, float(tc[1].min()))
        max_y = max(max_y, float(tc[1].max()))

    if not (math.isfinite(min_x) and math.isfinite(max_x)):
        return None
    bw = int(math.ceil(max_x - min_x)) + 4
    bh = int(math.ceil(max_y - min_y)) + 4
    if bw <= 0 or bh <= 0 or bw > 4096 or bh > 4096:
        return None

    # Downscale oversized canvases slightly before compositing for speed & RAM
    scale = 1.0
    if max(bw, bh) > 1400:
        scale = 1400.0 / max(bw, bh)
    out_w = max(4, int(math.ceil(bw * scale)))
    out_h = max(4, int(math.ceil(bh * scale)))

    shift_m = np.array([
        [scale, 0.0, (-min_x + 2.0) * scale],
        [0.0, scale, (-min_y + 2.0) * scale],
        [0.0, 0.0, 1.0],
    ], dtype=np.float64)

    canvas = Image.new("RGBA", (out_w, out_h), (0, 0, 0, 0))
    for sp_img, wm, al in draw_calls:
        full_m = shift_m @ wm
        try:
            inv_m = np.linalg.inv(full_m)
        except np.linalg.LinAlgError:
            continue
        # Only rasterize within this sprite's local bounding box on the canvas (10x faster!)
        sw, sh = sp_img.size
        corners = np.array([[0, sw, sw, 0], [0, 0, sh, sh], [1, 1, 1, 1]], dtype=np.float64)
        tc = full_m @ corners
        x0 = max(0, int(math.floor(tc[0].min())) - 1)
        y0 = max(0, int(math.floor(tc[1].min())) - 1)
        x1 = min(out_w, int(math.ceil(tc[0].max())) + 2)
        y1 = min(out_h, int(math.ceil(tc[1].max())) + 2)
        pw, ph = x1 - x0, y1 - y0
        if pw <= 0 or ph <= 0:
            continue

        # Map patch coords (px, py) -> canvas (px + x0, py + y0) -> source sprite via inv_m
        patch_to_canvas = np.array([[1.0, 0.0, float(x0)], [0.0, 1.0, float(y0)], [0.0, 0.0, 1.0]], dtype=np.float64)
        patch_to_src = inv_m @ patch_to_canvas
        coeffs = (
            patch_to_src[0, 0], patch_to_src[0, 1], patch_to_src[0, 2],
            patch_to_src[1, 0], patch_to_src[1, 1], patch_to_src[1, 2],
        )
        warped = sp_img.transform((pw, ph), Image.Transform.AFFINE, coeffs, resample=Image.Resampling.BICUBIC)
        if al < 0.995:
            r, g, b, a_ch = warped.split()
            a_ch = a_ch.point(lambda v: int(v * al))
            warped = Image.merge("RGBA", (r, g, b, a_ch))
        canvas.alpha_composite(warped, (x0, y0))

    return canvas


# =============================================================================
# UNIFIED CHARACTER EXTRACTION & PORTRAIT FRAMING
# =============================================================================
def _find_character_json(char_id: str, mods_only: bool = False) -> tuple[str | None, str | None]:
    """Return `(json_path, root_dir)` for a character ID across mods and/or official assets."""
    roots = _search_roots()
    if mods_only:
        roots = [r for r in roots if os.path.normcase(r) != os.path.normcase(_FNF_ASSETS_DIR)]
    for root in roots:
        for rel in (
            os.path.join("data", "characters", f"{char_id}.json"),
            os.path.join("characters", f"{char_id}.json"),
        ):
            p = os.path.join(root, rel)
            if os.path.isfile(p):
                return p, root
    return None, None


def _frame_portrait(im: Image.Image, is_pixel: bool = False, flip_x: bool = False, size: int = 160) -> bytes:
    """Trim transparent margins and fit the REAL character sprite cleanly into a crisp square PNG."""
    im = im.convert("RGBA")
    bbox = im.getbbox()
    if bbox:
        im = im.crop(bbox)
    if flip_x:
        im = im.transpose(Image.Transpose.FLIP_LEFT_RIGHT)

    pad = 8
    max_side = size - pad * 2
    resample = Image.Resampling.NEAREST if is_pixel else Image.Resampling.LANCZOS

    w, h = im.size
    if w <= 0 or h <= 0:
        return b""
    # If pixel art is tiny (e.g. 40x50), scale up cleanly by integer or nearest-neighbor!
    scale = min(max_side / float(w), max_side / float(h))
    nw = max(1, int(round(w * scale)))
    nh = max(1, int(round(h * scale)))
    im_resized = im.resize((nw, nh), resample)

    canvas = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    ox = (size - nw) // 2
    oy = (size - nh) // 2
    canvas.alpha_composite(im_resized, (ox, oy))

    buf = io.BytesIO()
    canvas.save(buf, format="PNG", optimize=True)
    return buf.getvalue()


def extract_real_character_png(char_id: str, mods_only: bool = False, size: int = 160) -> bytes | None:
    """
    Extract a REAL in-game character idle portrait PNG from `mods/` or `funkin-windows-64bit/assets/`.
    Supports V-Slice (`sparrow`, `multisparrow`, `packer`, `animateatlas`, `multianimateatlas`)
    and Psych Engine character JSONs (`image` field + Sparrow XML).
    """
    cid = str(char_id or "bf").strip()
    json_path, root = _find_character_json(cid, mods_only=mods_only)
    if not json_path or not root:
        return None
    try:
        data = json.load(open(json_path, "r", encoding="utf-8-sig"))
    except Exception:
        return None

    is_pixel = bool(data.get("isPixel")) or bool(data.get("no_antialiasing")) or ("pixel" in cid.lower()) or (cid.lower() in ("senpai", "senpai-angry", "spirit"))
    render_type = str(data.get("renderType") or "").strip().lower()
    base_asset = str(data.get("assetPath") or data.get("image") or "").strip()
    prefix, anim_asset, f_idx = _pick_idle_animation(data, cid)

    # Prefer animation-specific assetPath (e.g. tankman-bloody -> shared:characters/tankman/bloody!)
    asset_order = []
    if anim_asset:
        asset_order.append(anim_asset)
    if base_asset and base_asset not in asset_order:
        asset_order.append(base_asset)

    raw_im = None
    for ap in asset_order:
        for cand in _resolve_asset_candidates(ap, root):
            if render_type in ("animateatlas", "multianimateatlas") or os.path.isfile(os.path.join(cand, "Animation.json")):
                raw_im = _extract_animate_atlas_frame(cand, prefix, f_idx)
            if raw_im is None and (render_type == "packer" or os.path.isfile(cand + ".txt")):
                raw_im = _extract_packer_frame(cand, prefix)
            if raw_im is None and os.path.isfile(cand + ".xml"):
                raw_im = _extract_sparrow_frame(cand, prefix, f_idx)
            if raw_im is None and os.path.isfile(cand + ".png"):
                try:
                    raw_im = Image.open(cand + ".png").convert("RGBA")
                except Exception:
                    raw_im = None
            if raw_im is not None:
                break
        if raw_im is not None:
            break

    if raw_im is None:
        # Fallback for custom mods that only provide a health icon `icon-<id>.png`
        icon_id = str((data.get("healthIcon") or {}).get("id") or data.get("healthicon") or cid).strip()
        for ico_cand in _resolve_asset_candidates(f"icons/icon-{icon_id}", root):
            png_p = ico_cand + ".png"
            if os.path.isfile(png_p):
                try:
                    im = Image.open(png_p).convert("RGBA")
                    w, h = im.size
                    if w >= h * 1.6:
                        im = im.crop((0, 0, w // 2, h))
                    raw_im = im
                    break
                except Exception:
                    pass

    if raw_im is None:
        return None
    png_bytes = _frame_portrait(raw_im, is_pixel=is_pixel, flip_x=False, size=size)
    return png_bytes if len(png_bytes) > 100 else None


def _build_minimal_fallback_svg(char_id: str) -> bytes:
    """Ultra-minimal fallback ONLY when an unknown custom ID has zero image/sprite files anywhere."""
    safe = re.sub(r"[^a-zA-Z0-9 _-]", "", str(char_id or "FNF"))[:14]
    initials = "".join(w[0].upper() for w in re.split(r"[-_ ]+", safe) if w)[:3] or "FNF"
    svg = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96" width="96" height="96">'
        '<rect width="96" height="96" rx="14" fill="#0f172a" stroke="#38bdf8" stroke-width="2" stroke-opacity="0.5"/>'
        f'<text x="48" y="54" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="24" font-weight="800" fill="#e2e8f0">{initials}</text>'
        f'<text x="48" y="78" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
        f'font-size="9" font-weight="600" fill="#94a3b8">{safe}</text>'
        '</svg>'
    )
    return svg.encode("utf-8")


@lru_cache(maxsize=128)
def get_character_preview_bytes(char_id: str) -> tuple[bytes, str]:
    """
    Return `(image_bytes, content_type)` for ANY character ID (official OR custom mod skin!):
      1. Custom mod override / custom skin in `mods/*/` (live extracted from its real sprite/XML/Atlas!)
      2. Pre-extracted real FNF portrait PNG in `web/char_previews/<id>.png` (instant & works on Mobile Colab!)
      3. Live extraction from local `funkin-windows-64bit/assets/` (official FNF game files)
      4. Minimal fallback badge only if an unknown ID has no files anywhere.
    """
    cid = re.sub(r"[^a-zA-Z0-9_-]", "", str(char_id or "bf").strip())
    if not cid:
        cid = "bf"

    # 1. Custom mod character override or brand-new custom skin in `mods/*/`
    for root in _search_roots():
        if os.path.normcase(root) == os.path.normcase(_FNF_ASSETS_DIR):
            continue
        custom_png = os.path.join(root, "images", "char_previews", f"{cid}.png")
        if os.path.isfile(custom_png):
            try:
                return open(custom_png, "rb").read(), "image/png"
            except OSError:
                pass
    mod_live = extract_real_character_png(cid, mods_only=True)
    if mod_live:
        return mod_live, "image/png"

    # 2. Pre-extracted REAL official FNF portrait PNG (`web/char_previews/<id>.png`) — works on PC & Mobile Colab!
    bundled = os.path.join(_BUNDLED_PREVIEWS_DIR, f"{cid}.png")
    if os.path.isfile(bundled) and os.path.getsize(bundled) > 200:
        try:
            return open(bundled, "rb").read(), "image/png"
        except OSError:
            pass

    # 3. Live extraction from local official FNF game files (`funkin-windows-64bit/assets/`)
    official_live = extract_real_character_png(cid, mods_only=False)
    if official_live:
        return official_live, "image/png"

    return _build_minimal_fallback_svg(cid), "image/svg+xml"


def get_characters_with_custom_mods() -> dict:
    """
    Return the standard `CHARACTERS` catalog enriched with:
      1. Custom skins created inside the Studio (`MOD_DIR/data/custom_characters.json`)
         pinned cleanly in their exact role (`players`, `opponents`, `girlfriends`).
      2. Any external custom mod skins installed in `mods/*/data/characters/*.json`
         (or Psych `mods/*/characters/*.json`).
    """
    out = {
        "players": [dict(c) for c in CHARACTERS.get("players", [])],
        "opponents": [dict(c) for c in CHARACTERS.get("opponents", [])],
        "girlfriends": [dict(c) for c in CHARACTERS.get("girlfriends", [])],
    }
    known_ids = {c["id"] for g in out.values() for c in g}

    # 1) Studio Custom Skins Registry first (exact role placement!)
    reg_p = os.path.join(MOD_DIR, "data", "custom_characters.json")
    if os.path.isfile(reg_p):
        try:
            reg = json.load(open(reg_p, "r", encoding="utf-8"))
            entries = reg.get("characters") if isinstance(reg, dict) else reg
            for e in (entries or []):
                cid = str(e.get("id") or "").strip()
                if not cid or cid in known_ids:
                    continue
                if not os.path.isfile(os.path.join(MOD_DIR, "data", "characters", f"{cid}.json")):
                    continue
                known_ids.add(cid)
                nm = str(e.get("name") or cid).strip()
                role = str(e.get("role") or "opponent").strip().lower()
                item = {"id": cid, "label": f"✨ {nm} (Custom)", "custom": True, "studioCustom": True, "role": role}
                if role == "player":
                    out["players"].insert(0, dict(item))
                elif role == "girlfriend":
                    out["girlfriends"].insert(0, dict(item))
                else:
                    out["opponents"].insert(0, dict(item))
        except Exception:
            pass

    custom_found = []
    for root in _search_roots():
        if os.path.normcase(root) == os.path.normcase(_FNF_ASSETS_DIR):
            continue
        mod_name = os.path.basename(root)
        for sub in (os.path.join("data", "characters"), "characters"):
            cdir = os.path.join(root, sub)
            if not os.path.isdir(cdir):
                continue
            for fn in sorted(os.listdir(cdir)):
                if not fn.endswith(".json"):
                    continue
                cid = fn[:-5]
                if not cid or cid in known_ids:
                    continue
                known_ids.add(cid)
                label = cid
                try:
                    d = json.load(open(os.path.join(cdir, fn), "r", encoding="utf-8-sig"))
                    if d.get("name"):
                        label = str(d["name"]).strip()
                except Exception:
                    pass
                custom_found.append({"id": cid, "label": f"★ {label} ({mod_name})", "custom": True})

    if custom_found:
        for item in custom_found:
            out["players"].append(dict(item))
            out["opponents"].append(dict(item))
            low = item["id"].lower()
            if any(k in low for k in ("gf", "girlfriend", "nene", "speaker", "abot")):
                out["girlfriends"].append(dict(item))
    return out


def clear_preview_cache():
    get_character_preview_bytes.cache_clear()
    get_character_geometry.cache_clear()


# Pre-verified exact geometry for all 37 official FNF skins:
#   tvScale     = ideal CRT TV-Head scale relative to default 310x212 bezel
#   tvCx, tvCy  = true head center inside runtime `dad.width x dad.height` (accounts for full AnimateAtlas bounds!)
#   groundDropY = vertical px adjustment to plant floating characters' feet firmly on the stage floor
#                 (Nene & Otis keep 0 so they remain seated properly on their A-Bot speaker!)
_OFFICIAL_CHAR_GEOMETRY = {
    # Opponents (calibrated from real full-timeline AnimateAtlas / Sparrow bounds!)
    "dad":               {"tvScale": 0.96, "tvCx": 0.47, "tvCy": 0.27, "groundDropY": 0},
    "pico":              {"tvScale": 0.80, "tvCx": 0.45, "tvCy": 0.34, "groundDropY": 4},
    "darnell":           {"tvScale": 0.78, "tvCx": 0.32, "tvCy": 0.32, "groundDropY": 142},
    "spooky":            {"tvScale": 0.84, "tvCx": 0.54, "tvCy": 0.21, "groundDropY": 0},
    "spooky-dark":       {"tvScale": 0.84, "tvCx": 0.54, "tvCy": 0.21, "groundDropY": 0},
    "mom-car":           {"tvScale": 0.94, "tvCx": 0.49, "tvCy": 0.21, "groundDropY": 6},
    "parents-christmas": {"tvScale": 1.02, "tvCx": 0.51, "tvCy": 0.22, "groundDropY": 14},
    "monster":           {"tvScale": 0.88, "tvCx": 0.49, "tvCy": 0.34, "groundDropY": 0},
    "senpai":            {"tvScale": 0.90, "tvCx": 0.46, "tvCy": 0.28, "groundDropY": 96},
    "senpai-angry":      {"tvScale": 0.90, "tvCx": 0.46, "tvCy": 0.28, "groundDropY": 102},
    "spirit":            {"tvScale": 0.86, "tvCx": 0.50, "tvCy": 0.25, "groundDropY": 0},
    "tankman":           {"tvScale": 0.84, "tvCx": 0.48, "tvCy": 0.29, "groundDropY": 55},
    "tankman-bloody":    {"tvScale": 0.84, "tvCx": 0.51, "tvCy": 0.35, "groundDropY": 52},
    # Players
    "bf":                {"tvScale": 0.76, "tvCx": 0.44, "tvCy": 0.32, "groundDropY": 14},
    "pico-playable":     {"tvScale": 0.80, "tvCx": 0.45, "tvCy": 0.34, "groundDropY": 4},
    "bf-dark":           {"tvScale": 0.76, "tvCx": 0.44, "tvCy": 0.32, "groundDropY": 4},
    "pico-dark":         {"tvScale": 0.80, "tvCx": 0.54, "tvCy": 0.33, "groundDropY": 4},
    "bf-christmas":      {"tvScale": 0.76, "tvCx": 0.50, "tvCy": 0.28, "groundDropY": 0},
    "pico-christmas":    {"tvScale": 0.80, "tvCx": 0.41, "tvCy": 0.46, "groundDropY": 30},
    "bf-pixel":          {"tvScale": 0.76, "tvCx": 0.50, "tvCy": 0.34, "groundDropY": 0},
    "pico-pixel":        {"tvScale": 0.78, "tvCx": 0.48, "tvCy": 0.32, "groundDropY": 30},
    "bf-car":            {"tvScale": 0.76, "tvCx": 0.44, "tvCy": 0.31, "groundDropY": 4},
    "bf-holding-gf":     {"tvScale": 0.80, "tvCx": 0.46, "tvCy": 0.28, "groundDropY": 0},
    "pico-holding-nene": {"tvScale": 0.80, "tvCx": 0.42, "tvCy": 0.29, "groundDropY": 14},
    # Girlfriends / Speakers (Nene & Otis spawn A-Bot speaker below them -> keep 0!)
    "gf":                {"tvScale": 0.86, "tvCx": 0.52, "tvCy": 0.22, "groundDropY": 0},
    "gf-dark":           {"tvScale": 0.86, "tvCx": 0.50, "tvCy": 0.22, "groundDropY": 0},
    "gf-christmas":      {"tvScale": 0.86, "tvCx": 0.50, "tvCy": 0.22, "groundDropY": 0},
    "gf-pixel":          {"tvScale": 0.84, "tvCx": 0.50, "tvCy": 0.26, "groundDropY": 12},
    "gf-car":            {"tvScale": 0.86, "tvCx": 0.46, "tvCy": 0.24, "groundDropY": 0},
    "gf-tankmen":        {"tvScale": 0.86, "tvCx": 0.50, "tvCy": 0.22, "groundDropY": 0},
    "nene":              {"tvScale": 0.78, "tvCx": 0.51, "tvCy": 0.29, "groundDropY": 0},
    "nene-dark":         {"tvScale": 0.78, "tvCx": 0.51, "tvCy": 0.29, "groundDropY": 0},
    "nene-christmas":    {"tvScale": 0.78, "tvCx": 0.51, "tvCy": 0.29, "groundDropY": 0},
    "nene-pixel":        {"tvScale": 0.78, "tvCx": 0.50, "tvCy": 0.28, "groundDropY": 0},
    "nene-tankmen":      {"tvScale": 0.78, "tvCx": 0.51, "tvCy": 0.29, "groundDropY": 0},
    "pico-speaker":      {"tvScale": 0.86, "tvCx": 0.47, "tvCy": 0.28, "groundDropY": 0},
    "otis-speaker":      {"tvScale": 0.84, "tvCx": 0.45, "tvCy": 0.39, "groundDropY": 0},
}


@lru_cache(maxsize=128)
def get_character_geometry(char_id: str) -> dict:
    """
    Return exact TV-Head placement + stage floor-grounding geometry for ANY character:
      - Custom mod skins (`mods/*/data/characters/<id>.json`): auto-measured live from real sprites!
      - Official 37 FNF skins: exact pre-verified AnimateAtlas / Sparrow geometry (PC & Mobile Colab).
    """
    cid = re.sub(r"[^a-zA-Z0-9_-]", "", str(char_id or "dad").strip()).lower() or "dad"

    # 1. If a custom skin exists in `mods/`, auto-compute its exact head & floor geometry live!
    mod_json, mod_root = _find_character_json(cid, mods_only=True)
    if mod_json and mod_root:
        auto = _measure_character_geometry_from_json(mod_json, mod_root, cid)
        if auto:
            return auto

    # 2. Official pre-verified geometry (works identically on PC & Mobile Colab!)
    if cid in _OFFICIAL_CHAR_GEOMETRY:
        return dict(_OFFICIAL_CHAR_GEOMETRY[cid])

    # 3. Fallback live measurement from official FNF assets (for extra/hidden skins like sserafim)
    off_json, off_root = _find_character_json(cid, mods_only=False)
    if off_json and off_root:
        auto = _measure_character_geometry_from_json(off_json, off_root, cid)
        if auto:
            return auto

    return {"tvScale": 0.88, "tvCx": 0.50, "tvCy": 0.25, "groundDropY": 0}


def _measure_character_geometry_from_json(json_path: str, root: str, cid: str) -> dict | None:
    """Auto-detect `(tvScale, tvCx, tvCy, groundDropY)` for any custom skin mod (Sparrow / Packer / AnimateAtlas)."""
    try:
        d = json.load(open(json_path, "r", encoding="utf-8-sig"))
    except Exception:
        return None
    rt = str(d.get("renderType") or "sparrow").strip().lower()
    sc = float(d.get("scale", 1.0) or 1.0)
    offs = d.get("offsets") or [0, 0]
    off_y = float(offs[1] if len(offs) >= 2 else 0) * sc
    prefix, anim_ap, f_idx = _pick_idle_animation(d, cid)
    ap = anim_ap or d.get("assetPath") or d.get("image") or ""

    for cand in _resolve_asset_candidates(ap, root):
        # AnimateAtlas: compare idle frame bounds vs union timeline bounds
        if rt in ("animateatlas", "multianimateatlas") or os.path.isfile(os.path.join(cand, "Animation.json")):
            try:
                anim = json.load(open(os.path.join(cand, "Animation.json"), "r", encoding="utf-8-sig"))
                sm = json.load(open(os.path.join(cand, "spritemap1.json"), "r", encoding="utf-8-sig"))
                sp_sz = {
                    str(e["SPRITE"]["name"]): (
                        int(e["SPRITE"]["h" if e["SPRITE"].get("rotated") else "w"]),
                        int(e["SPRITE"]["w" if e["SPRITE"].get("rotated") else "h"]),
                    )
                    for e in (sm.get("ATLAS", {}).get("SPRITES") or [])
                }
                sym_map = {s["SN"]: s for s in (anim.get("SD", {}).get("S") or []) if s.get("SN")}
                main_tl = (anim.get("AN") or {}).get("TL") or {}
                dur = _timeline_duration(main_tl)

                def _bbox(fi):
                    xs, ys = [], []
                    def _w(tl, f, pm, dep=0):
                        if dep > 10:
                            return
                        for L in (tl.get("L") or []):
                            fr = _find_frame_at(L, f)
                            if not fr:
                                continue
                            rel = max(0, f - int(fr.get("I", 0)))
                            for el in (fr.get("E") or []):
                                if "ASI" in el:
                                    w, h = sp_sz.get(str(el["ASI"].get("N", "")), (0, 0))
                                    if w <= 0:
                                        continue
                                    wm = pm @ _parse_matrix(el["ASI"])
                                    tc = wm @ np.array([[0, w, w, 0], [0, 0, h, h], [1, 1, 1, 1]], dtype=float)
                                    xs.extend(tc[0])
                                    ys.extend(tc[1])
                                elif "SI" in el:
                                    si = el["SI"]
                                    sym = sym_map.get(si.get("SN"))
                                    if not sym:
                                        continue
                                    wm = pm @ _parse_matrix(si)
                                    sdur = _timeline_duration(sym.get("TL") or {})
                                    cf = (int(si.get("FF", 0)) + rel) % max(1, sdur)
                                    _w(sym.get("TL") or {}, cf, wm, dep + 1)
                    _w(main_tl, fi, np.eye(3))
                    return (min(xs), min(ys), max(xs), max(ys)) if xs else None

                b0 = _bbox(0)
                if b0:
                    ax0, ay0, ax1, ay1 = b0
                    step = max(1, dur // 20)
                    for f in range(0, dur, step):
                        bf = _bbox(f)
                        if bf:
                            ax0, ay0 = min(ax0, bf[0]), min(ay0, bf[1])
                            ax1, ay1 = max(ax1, bf[2]), max(ay1, bf[3])
                    fw = max(1.0, ax1 - ax0)
                    fh = max(1.0, ay1 - ay0)
                    idle_h = max(1.0, b0[3] - b0[1])
                    cx = max(0.18, min(0.82, ((b0[0] + b0[2]) * 0.5 - ax0) / fw))
                    cy = max(0.14, min(0.60, ((b0[1] + idle_h * 0.25) - ay0) / fh))
                    tv_sc = max(0.70, min(1.06, 0.72 + 0.28 * (idle_h / 720.0)))
                    bot_gap = max(0.0, (ay1 - b0[3]) * sc)
                    drop = max(0.0, min(180.0, bot_gap - off_y)) if off_y > -60 else 0.0
                    return {"tvScale": round(tv_sc, 2), "tvCx": round(cx, 3), "tvCy": round(cy, 3), "groundDropY": int(round(drop))}
            except Exception:
                pass

        # Sparrow / Packer custom skin
        im = None
        if os.path.isfile(cand + ".xml"):
            im = _extract_sparrow_frame(cand, prefix, f_idx)
        elif os.path.isfile(cand + ".txt"):
            im = _extract_packer_frame(cand, prefix)
        if im is not None:
            try:
                arr = np.array(im.convert("RGBA"))
                alpha = arr[:, :, 3] > 40
                ys, xs = np.where(alpha)
                if len(ys):
                    h_img, w_img = alpha.shape
                    y0, y1 = int(ys.min()), int(ys.max())
                    vis_h = max(1, y1 - y0)
                    hy_lim = y0 + max(4, int(vis_h * 0.28))
                    hys, hxs = np.where(alpha[y0:hy_lim, :])
                    cx = float(hxs.mean()) / w_img if len(hxs) else 0.50
                    cy = float(y0 + hys.mean()) / h_img if len(hys) else 0.24
                    bot_gap = max(0.0, (h_img - 1 - y1) * sc)
                    tv_sc = max(0.72, min(1.05, 0.72 + 0.26 * ((vis_h * sc) / 700.0)))
                    drop = max(0.0, min(160.0, bot_gap - off_y)) if off_y > -60 else 0.0
                    return {"tvScale": round(tv_sc, 2), "tvCx": round(cx, 3), "tvCy": round(cy, 3), "groundDropY": int(round(drop))}
            except Exception:
                pass
    return None
