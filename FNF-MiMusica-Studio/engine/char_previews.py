"""
Visual Character Skin Preview Service for FNF MiMusica Studio v8.5.

- On PC where local `funkin-windows-64bit/assets/images/icons/icon-*.png` exists, dynamically
  crops the neutral portrait frame from the player's own FNF game folder (0 copyrighted sprites
  stored in Git!) and adds a clean theme badge for variants (Dark, Navidad, Pixel, Limo, etc.).
- On Google Colab Mobile or when local FNF assets aren't present, generates crisp, unmistakable
  custom SVG portraits for all 37 selectable characters (11 players, 13 opponents, 13 GFs).
"""

import io
import os
from functools import lru_cache
from PIL import Image

from .config import WORKSPACE_DIR


_LOCAL_ICONS_DIR = os.path.join(WORKSPACE_DIR, "funkin-windows-64bit", "assets", "images", "icons")

# Map character IDs to official icon filename stem (used ONLY if installed locally on user's PC)
_CHAR_TO_ICON = {
    "bf": "bf", "bf-dark": "bf", "bf-christmas": "bf", "bf-car": "bf", "bf-holding-gf": "bf",
    "bf-pixel": "bf-pixel",
    "pico-playable": "pico", "pico-dark": "pico", "pico-christmas": "pico",
    "pico-holding-nene": "pico", "pico-pixel": "pico-pixel", "pico": "pico", "pico-speaker": "pico",
    "dad": "dad",
    "darnell": "darnell",
    "spooky": "spooky", "spooky-dark": "spooky",
    "mom-car": "mom",
    "parents-christmas": "parents",
    "monster": "monster",
    "senpai": "senpai", "senpai-angry": "senpai-angry",
    "spirit": "spirit",
    "tankman": "tankman", "tankman-bloody": "tankman-bloody",
    "gf": "gf", "gf-dark": "gf", "gf-christmas": "gf", "gf-car": "gf",
    "gf-pixel": "gf", "gf-tankmen": "gf",
    "nene": "gf", "nene-dark": "gf", "nene-christmas": "gf", "nene-pixel": "gf", "nene-tankmen": "gf",
    "otis-speaker": "pico",
}

# Stylized SVG avatar visual traits for ALL 37 characters (works 100% offline & on Mobile Colab!)
_CHAR_VISUALS = {
    # Players
    "bf":                dict(bg="#0c2646", accent="#00e5ff", hair="#00b4ff", skin="#ffe0c2", hat="#ef4444", shirt="#f8fafc", badge=""),
    "pico-playable":     dict(bg="#2b1e0a", accent="#4ade80", hair="#f97316", skin="#f8d8b8", hat="",        shirt="#22c55e", badge="UZI"),
    "bf-dark":           dict(bg="#090c1c", accent="#818cf8", hair="#1d4ed8", skin="#cbd5e1", hat="#991b1b", shirt="#334155", badge="DARK"),
    "pico-dark":         dict(bg="#11101d", accent="#22c55e", hair="#c2410c", skin="#cbd5e1", hat="",        shirt="#15803d", badge="DARK"),
    "bf-christmas":      dict(bg="#2d0f18", accent="#4ade80", hair="#00b4ff", skin="#ffe0c2", hat="#dc2626", shirt="#16a34a", badge="XMAS"),
    "pico-christmas":    dict(bg="#2d130e", accent="#fbbf24", hair="#f97316", skin="#f8d8b8", hat="#dc2626", shirt="#15803d", badge="XMAS"),
    "bf-pixel":          dict(bg="#18223d", accent="#38bdf8", hair="#38bdf8", skin="#fde68a", hat="#ef4444", shirt="#e2e8f0", badge="8-BIT", pixel=True),
    "pico-pixel":        dict(bg="#231c10", accent="#4ade80", hair="#fb923c", skin="#fde68a", hat="",        shirt="#22c55e", badge="8-BIT", pixel=True),
    "bf-car":            dict(bg="#2b0f35", accent="#f472b6", hair="#00b4ff", skin="#ffe0c2", hat="#ef4444", shirt="#f8fafc", badge="LIMO"),
    "bf-holding-gf":     dict(bg="#2e1026", accent="#fb7185", hair="#00b4ff", skin="#ffe0c2", hat="#ef4444", shirt="#f8fafc", badge="+GF"),
    "pico-holding-nene": dict(bg="#2b1724", accent="#f472b6", hair="#f97316", skin="#f8d8b8", hat="",        shirt="#22c55e", badge="+NENE"),
    # Opponents
    "dad":               dict(bg="#231033", accent="#c084fc", hair="#3b0764", skin="#c4b5fd", hat="",        shirt="#1e1b4b", badge="W1", eyes="#ef4444"),
    "pico":              dict(bg="#2a1d0c", accent="#fb923c", hair="#f97316", skin="#f8d8b8", hat="",        shirt="#22c55e", badge="W3"),
    "darnell":           dict(bg="#251038", accent="#a855f7", hair="#18181b", skin="#8d5524", hat="",        shirt="#7c3aed", badge="WK1"),
    "spooky":            dict(bg="#1f1530", accent="#f97316", hair="#f97316", skin="#f8fafc", hat="",        shirt="#111827", badge="DUO", kind="spooky"),
    "spooky-dark":       dict(bg="#0c0a18", accent="#fb923c", hair="#ea580c", skin="#cbd5e1", hat="",        shirt="#0f172a", badge="DARK", kind="spooky"),
    "mom-car":           dict(bg="#380d2c", accent="#f472b6", hair="#701a75", skin="#d8b4fe", hat="",        shirt="#dc2626", badge="W4", eyes="#ef4444"),
    "parents-christmas": dict(bg="#2d0f22", accent="#f43f5e", hair="#581c87", skin="#d8b4fe", hat="#dc2626", shirt="#991b1b", badge="DUO"),
    "monster":           dict(bg="#292407", accent="#facc15", hair="#facc15", skin="#fde047", hat="",        shirt="#18181b", badge="LEMON", kind="monster"),
    "senpai":            dict(bg="#2a192e", accent="#f472b6", hair="#f59e0b", skin="#fde68a", hat="",        shirt="#60a5fa", badge="8-BIT", pixel=True),
    "senpai-angry":      dict(bg="#360e19", accent="#f43f5e", hair="#d97706", skin="#fca5a5", hat="",        shirt="#3b82f6", badge="MAD", pixel=True),
    "spirit":            dict(bg="#38071f", accent="#fb7185", hair="#ff2e93", skin="#fda4af", hat="",        shirt="#be123c", badge="GHOST", pixel=True, kind="spirit"),
    "tankman":           dict(bg="#1a1d24", accent="#e2e8f0", hair="#0f172a", skin="#f8fafc", hat="#111827", shirt="#18181b", badge="W7", kind="tankman"),
    "tankman-bloody":    dict(bg="#2b0c12", accent="#ef4444", hair="#0f172a", skin="#fecaca", hat="#111827", shirt="#450a0a", badge="BLOOD", kind="tankman"),
    # Girlfriends / Speakers
    "gf":                dict(bg="#360c18", accent="#fb7185", hair="#7c2d12", skin="#ffe0c2", hat="",        shirt="#dc2626", badge="GF"),
    "nene":              dict(bg="#300f28", accent="#ec4899", hair="#18181b", skin="#f5d0b5", hat="",        shirt="#db2777", badge="NENE"),
    "gf-dark":           dict(bg="#140914", accent="#f43f5e", hair="#431407", skin="#cbd5e1", hat="",        shirt="#991b1b", badge="DARK"),
    "nene-dark":         dict(bg="#140a1a", accent="#d946ef", hair="#09090b", skin="#cbd5e1", hat="",        shirt="#86198f", badge="DARK"),
    "gf-christmas":      dict(bg="#2e0f14", accent="#4ade80", hair="#7c2d12", skin="#ffe0c2", hat="#dc2626", shirt="#dc2626", badge="XMAS"),
    "nene-christmas":    dict(bg="#2c0f1d", accent="#4ade80", hair="#18181b", skin="#f5d0b5", hat="#dc2626", shirt="#db2777", badge="XMAS"),
    "gf-pixel":          dict(bg="#2b1224", accent="#fb7185", hair="#9a3412", skin="#fde68a", hat="",        shirt="#ef4444", badge="8-BIT", pixel=True),
    "nene-pixel":        dict(bg="#261229", accent="#f472b6", hair="#18181b", skin="#fde68a", hat="",        shirt="#ec4899", badge="8-BIT", pixel=True),
    "gf-car":            dict(bg="#330e2b", accent="#f472b6", hair="#7c2d12", skin="#ffe0c2", hat="",        shirt="#dc2626", badge="LIMO"),
    "gf-tankmen":        dict(bg="#22191c", accent="#f87171", hair="#7c2d12", skin="#ffe0c2", hat="",        shirt="#b91c1c", badge="W7"),
    "nene-tankmen":      dict(bg="#221726", accent="#e879f9", hair="#18181b", skin="#f5d0b5", hat="",        shirt="#a21caf", badge="W7"),
    "pico-speaker":      dict(bg="#241c0d", accent="#4ade80", hair="#f97316", skin="#f8d8b8", hat="",        shirt="#22c55e", badge="SPK"),
    "otis-speaker":      dict(bg="#172419", accent="#84cc16", hair="#18181b", skin="#8d5524", hat="",        shirt="#4d7c0f", badge="OTIS"),
}


def _build_svg_portrait(char_id: str) -> bytes:
    v = _CHAR_VISUALS.get(char_id, dict(bg="#141b2d", accent="#38bdf8", hair="#3b82f6", skin="#fde0c2", hat="", shirt="#334155", badge="FNF"))
    bg = v["bg"]
    acc = v["accent"]
    hair = v["hair"]
    skin = v["skin"]
    hat = v.get("hat", "")
    shirt = v["shirt"]
    badge = v.get("badge", "")
    kind = v.get("kind", "human")
    eyes = v.get("eyes", "#0f172a")
    is_px = bool(v.get("pixel", False))

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96" width="96" height="96">',
        f'<defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1">'
        f'<stop offset="0%" stop-color="{bg}"/><stop offset="100%" stop-color="#070a12"/></linearGradient></defs>',
        '<rect width="96" height="96" rx="14" fill="url(#g)"/>',
        f'<circle cx="48" cy="48" r="38" fill="{acc}" opacity="0.14"/>',
    ]

    if kind == "spooky":
        # Skid (skeleton) + Pump (pumpkin) side-by-side!
        parts.append('<ellipse cx="32" cy="54" rx="16" ry="17" fill="#f8fafc" stroke="#0f172a" stroke-width="2.5"/>')
        parts.append('<circle cx="26" cy="52" r="4" fill="#0f172a"/><circle cx="38" cy="52" r="4" fill="#0f172a"/>')
        parts.append('<path d="M25 63 Q32 68 39 63" stroke="#0f172a" stroke-width="2.5" fill="none"/>')
        parts.append('<ellipse cx="64" cy="46" rx="17" ry="16" fill="#f97316" stroke="#7c2d12" stroke-width="2.5"/>')
        parts.append('<rect x="61" y="25" width="6" height="8" rx="2" fill="#15803d"/>')
        parts.append('<polygon points="55,44 60,39 63,46" fill="#0f172a"/><polygon points="73,44 68,39 65,46" fill="#0f172a"/>')
        parts.append('<path d="M55 54 L60 51 L64 55 L68 51 L73 54" stroke="#0f172a" stroke-width="2.5" fill="none"/>')
    elif kind == "monster":
        # Lemon Demon head!
        parts.append('<path d="M48 16 C64 20 72 34 70 54 C68 72 58 80 48 80 C38 80 28 72 26 54 C24 34 32 20 48 16 Z" fill="#fde047" stroke="#854d0e" stroke-width="2.5"/>')
        parts.append('<circle cx="38" cy="42" r="6" fill="#0f172a"/><circle cx="58" cy="42" r="6" fill="#0f172a"/>')
        parts.append('<circle cx="38" cy="42" r="2.2" fill="#ef4444"/><circle cx="58" cy="42" r="2.2" fill="#ef4444"/>')
        parts.append('<path d="M31 58 Q48 73 65 58 Z" fill="#991b1b" stroke="#0f172a" stroke-width="2"/>')
    elif kind == "tankman":
        # Black tactical helmet + glowing white visor + bold grin
        parts.append(f'<rect x="24" y="66" width="48" height="28" rx="10" fill="{shirt}"/>')
        parts.append(f'<circle cx="48" cy="46" r="24" fill="{hat}" stroke="#475569" stroke-width="2.5"/>')
        parts.append(f'<rect x="30" y="34" width="36" height="14" rx="5" fill="{skin}" stroke="#0f172a" stroke-width="2"/>')
        parts.append('<line x1="48" y1="34" x2="48" y2="48" stroke="#0f172a" stroke-width="2.5"/>')
        parts.append(f'<path d="M36 56 Q48 65 60 56" stroke="{skin}" stroke-width="3" fill="none" stroke-linecap="round"/>')
    elif kind == "spirit":
        # Pixel ghostly crimson face
        parts.append('<rect x="26" y="18" width="44" height="54" fill="#ff2e93" opacity="0.9"/>')
        parts.append('<rect x="32" y="24" width="32" height="42" fill="#fda4af"/>')
        parts.append('<rect x="36" y="34" width="8" height="10" fill="#4c0519"/><rect x="52" y="34" width="8" height="10" fill="#4c0519"/>')
        parts.append('<rect x="38" y="50" width="20" height="10" fill="#4c0519"/>')
    else:
        # Crisp FNF-style character portrait (supports Pixel mode cleanly!)
        r_head = "4" if is_px else "21"
        parts.append(f'<rect x="22" y="66" width="52" height="30" rx="{"4" if is_px else "14"}" fill="{shirt}"/>')
        # Hair back
        parts.append(f'<rect x="22" y="20" width="52" height="34" rx="{"3" if is_px else "16"}" fill="{hair}"/>')
        # Face
        parts.append(f'<rect x="27" y="30" width="42" height="38" rx="{r_head}" fill="{skin}" stroke="#0f172a" stroke-width="2"/>')
        # Spiky hair fringe
        if is_px:
            parts.append(f'<rect x="24" y="20" width="48" height="14" fill="{hair}"/>')
            parts.append(f'<rect x="20" y="26" width="12" height="12" fill="{hair}"/>')
        else:
            parts.append(f'<path d="M22 38 Q26 16 48 16 Q72 16 74 36 L66 32 L58 37 L48 30 L38 37 L30 32 Z" fill="{hair}"/>')
        # Hat (BF cap or Santa hat!)
        if hat:
            parts.append(f'<path d="M24 30 Q48 12 72 28 L78 33 L24 33 Z" fill="{hat}" stroke="#0f172a" stroke-width="2"/>')
            if badge == "XMAS":
                parts.append('<rect x="23" y="28" width="50" height="6" rx="3" fill="#ffffff"/>')
                parts.append('<circle cx="74" cy="24" r="5" fill="#ffffff"/>')
        # Eyes + Smile
        parts.append(f'<ellipse cx="40" cy="48" rx="3.8" ry="5.2" fill="{eyes}"/>')
        parts.append(f'<ellipse cx="56" cy="48" rx="3.8" ry="5.2" fill="{eyes}"/>')
        parts.append('<path d="M40 59 Q48 64 56 59" stroke="#0f172a" stroke-width="2.4" fill="none" stroke-linecap="round"/>')

    if badge:
        parts.append(
            f'<rect x="50" y="72" width="40" height="17" rx="5" fill="#090d18" stroke="{acc}" stroke-width="1.5"/>'
            f'<text x="70" y="84" text-anchor="middle" font-family="Segoe UI, Arial, sans-serif" '
            f'font-size="9.5" font-weight="800" fill="{acc}">{badge}</text>'
        )

    parts.append(f'<rect x="1.5" y="1.5" width="93" height="93" rx="13" fill="none" stroke="{acc}" stroke-width="2" opacity="0.55"/>')
    parts.append('</svg>')
    return "".join(parts).encode("utf-8")


@lru_cache(maxsize=64)
def get_character_preview_bytes(char_id: str) -> tuple[bytes, str]:
    """
    Return `(image_bytes, content_type)` for a character ID.
    Uses local FNF icon PNG (left neutral face) on PC when installed for base characters,
    and rich custom SVG portraits everywhere else (including Mobile Colab!).
    """
    cid = str(char_id or "bf").strip().lower()
    # Use real FNF icon PNG on PC for base characters whose exact icon exists on disk
    exact_local_only = {
        "bf", "bf-pixel", "pico", "pico-playable", "pico-pixel", "dad", "darnell",
        "spooky", "mom-car", "parents-christmas", "monster", "senpai",
        "senpai-angry", "spirit", "tankman", "tankman-bloody", "gf",
    }
    if cid in exact_local_only and os.path.isdir(_LOCAL_ICONS_DIR):
        stem = _CHAR_TO_ICON.get(cid, cid)
        ico_path = os.path.join(_LOCAL_ICONS_DIR, f"icon-{stem}.png")
        if os.path.isfile(ico_path):
            try:
                im = Image.open(ico_path).convert("RGBA")
                w, h = im.size
                # Standard FNF icon sheet is 2 frames side-by-side (neutral | losing) -> crop left half!
                if w >= h * 1.6:
                    im = im.crop((0, 0, w // 2, h))
                # Trim transparent margin and center nicely onto a clean dark-accented 96x96 badge
                bbox = im.getbbox()
                if bbox:
                    im = im.crop(bbox)
                v = _CHAR_VISUALS.get(cid, {"bg": "#111827", "accent": "#38bdf8"})
                canvas = Image.new("RGBA", (96, 96), v["bg"])
                im.thumbnail((80, 80), Image.Resampling.NEAREST if v.get("pixel") else Image.Resampling.LANCZOS)
                ox = (96 - im.width) // 2
                oy = (96 - im.height) // 2
                canvas.alpha_composite(im, (ox, oy))
                buf = io.BytesIO()
                canvas.save(buf, format="PNG", optimize=True)
                return buf.getvalue(), "image/png"
            except Exception:
                pass

    return _build_svg_portrait(cid), "image/svg+xml"
