"""
Themed Falling Particles / Confetti Generator for FNF MiMusica Studio v8.5.

Auto-detects song theme from title, artist, lyrics, and audio profile (or respects user's
manual choice) and generates lightweight 64x64 transparent PNG sprites in
`mods/MiMusica/images/mimusica/particles/<theme>_0..3.png` for Flixel pooled particles
during intense drops, fast rap bursts, and choruses!
"""

import math
import os
import re
import unicodedata
from PIL import Image, ImageDraw, ImageFont

from .config import MOD_DIR


PARTICLE_THEMES = [
    {"id": "auto",     "label": "Auto (Detecta según la canción)"},
    {"id": "roses",    "label": "Rosas y Pétalos (Genérico elegante)"},
    {"id": "notes",    "label": "Notas Musicales (Clásica / Melodía)"},
    {"id": "elements", "label": "Elementos Químicos (Ciencia / Átomos)"},
    {"id": "fire",     "label": "Fuego y Rayos (Rap / Batallas 1v1)"},
    {"id": "horror",   "label": "Terror y Glitch (FNAF / Creepypasta)"},
    {"id": "neon",     "label": "Neón y Diamantes (Electrónica / EDM)"},
    {"id": "stars",    "label": "Estrellas y Destellos (Retro / Espacio)"},
    {"id": "off",      "label": "Desactivado (Máximo rendimiento)"},
]

_THEME_KEYWORDS = {
    "elements": [
        "elemento", "elementos", "tabla periodica", "quimica", "atomo", "hidrogeno",
        "oxigeno", "helio", "carbono", "hierro", "ciencia", "insulini", "chemistry",
        "periodic table", "science", "molecule", "uranio", "litio", "sodio",
    ],
    "notes": [
        "clasica", "classical", "vivaldi", "mozart", "beethoven", "bach", "chopin",
        "carmen", "oiseau", "concerto", "sinfonia", "symphony", "sonata", "opera",
        "violin", "piano", "orquesta", "orchestra", "presto", "allegro", "valse",
        "waltz", "nocturne", "toccata", "habanera", "flauta", "cello", "guitarra acustica",
    ],
    "horror": [
        "fnaf", "freddy", "afton", "slenderman", "jeff", "creepypasta", "slasher",
        "horror", "terror", "nightmare", "pesadilla", "survive the night", "spooky",
        "halloween", "monster", "demon", "haunted", "ghost", "fantasma", "offenderman",
        "jason", "chucky", "sonic exe", "bite of 87", "puppet", "springtrap",
    ],
    "fire": [
        "rap", "battle", "batalla", " vs ", "versus", "combate", "fire", "fuego",
        "burn", "flame", "llamas", "inferno", "infierno", "god", "goku", "shaggy",
        "guerra", "epica", "epic", "thunder", "lightning", "rayo", "explos",
    ],
    "neon": [
        "animals", "garrix", "gigi", "dagostino", "bla bla", "edm", "techno",
        "dubstep", "electro", "electronic", "electronica", "remix", "house",
        "trance", "phonk", "rave", "club", "disco", "cyber", "neon", "laser", "bass",
    ],
    "stars": [
        "star", "stars", "estrella", "estrellas", "space", "espacio", "galaxy",
        "galaxia", "moon", "luna", "sky", "cielo", "cosmos", "sintetizador",
        "synthwave", "retrowave", "gary", "arcade", "pixel", "80s", "dream",
    ],
}


def _norm_txt(s: str) -> str:
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode("ascii")
    return " " + re.sub(r"[^a-z0-9]+", " ", s.lower()).strip() + " "


def detect_particle_theme(
    title: str = "",
    artist: str = "",
    lyrics_lines: list = None,
    effective_source: str = "vocals",
    electronic_score: float = 0.0,
) -> str:
    """
    Intelligently detect the best falling-confetti theme for any song:
    - Elements / Science -> 'elements'
    - Classical / Orchestral -> 'notes'
    - Horror / FNAF / Creepypasta -> 'horror'
    - Rap Battles / High-energy fire -> 'fire'
    - EDM / Electronic -> 'neon'
    - Space / Retro / Synth -> 'stars'
    - Generic fallback when nothing specific matches -> 'roses' (petals & roses!)
    """
    header_txt = _norm_txt(f"{title} {artist}")
    lyr_sample = ""
    if lyrics_lines:
        lyr_sample = _norm_txt(" ".join(str(x.get("text") or x.get("txt") or "") for x in lyrics_lines[:24]))

    scores = {k: 0.0 for k in _THEME_KEYWORDS}
    for theme, kws in _THEME_KEYWORDS.items():
        for kw in kws:
            kw_n = kw.strip()
            if kw_n in header_txt:
                scores[theme] += 4.0
            elif lyr_sample and len(kw_n) >= 5 and kw_n in lyr_sample:
                scores[theme] += 1.2

    if effective_source == "melody":
        if electronic_score >= 0.62:
            scores["neon"] += 2.8
        else:
            scores["notes"] += 2.6

    best_theme, best_score = max(scores.items(), key=lambda kv: kv[1])
    if best_score >= 2.4:
        return best_theme
    return "roses"


def _load_font(size: int):
    for path in (
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/segoeuib.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
    ):
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _draw_star_poly(cx, cy, r_out, r_in, points=5, rot=-math.pi / 2):
    pts = []
    for i in range(points * 2):
        r = r_out if i % 2 == 0 else r_in
        ang = rot + i * math.pi / points
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    return pts


def _render_particle_variant(theme: str, idx: int) -> Image.Image:
    sz = 64
    im = Image.new("RGBA", (sz, sz), (0, 0, 0, 0))
    dr = ImageDraw.Draw(im)

    if theme == "roses":
        # Falling rose blossoms & silky petals
        if idx in (0, 2):
            col_outer = (235, 38, 88, 245) if idx == 0 else (255, 76, 128, 245)
            col_mid = (190, 18, 60, 255) if idx == 0 else (225, 29, 72, 255)
            col_core = (255, 165, 190, 255)
            # Green tiny leaves underneath
            dr.polygon([(32, 48), (12, 56), (22, 40)], fill=(34, 165, 76, 235))
            dr.polygon([(32, 48), (52, 56), (42, 40)], fill=(22, 140, 64, 235))
            # Layered rose petals
            for a_deg in range(0, 360, 60):
                a = math.radians(a_deg)
                px = 32 + 12 * math.cos(a)
                py = 29 + 12 * math.sin(a)
                dr.ellipse([px - 11, py - 11, px + 11, py + 11], fill=col_outer)
            dr.ellipse([19, 16, 45, 42], fill=col_mid)
            dr.arc([22, 19, 42, 39], 20, 310, fill=col_core, width=3)
            dr.ellipse([27, 24, 37, 34], fill=(255, 200, 215, 255))
        else:
            # Floating single rose petal
            col = (244, 63, 94, 235) if idx == 1 else (251, 113, 133, 230)
            dr.ellipse([14, 10, 50, 52], fill=col)
            dr.ellipse([20, 14, 44, 42], fill=(255, 150, 175, 110))
            dr.polygon([(32, 54), (24, 42), (40, 42)], fill=col)

    elif theme == "notes":
        pal = [(250, 204, 21, 248), (56, 189, 248, 248), (244, 114, 182, 248), (167, 139, 250, 248)]
        col = pal[idx % len(pal)]
        outline = (20, 24, 38, 245)
        if idx % 2 == 0:
            # Double beamed eighth note
            dr.rectangle([18, 12, 50, 20], fill=col, outline=outline, width=2)
            dr.rectangle([18, 12, 24, 46], fill=col, outline=outline, width=2)
            dr.rectangle([44, 12, 50, 42], fill=col, outline=outline, width=2)
            dr.ellipse([8, 38, 26, 54], fill=col, outline=outline, width=2)
            dr.ellipse([34, 34, 52, 50], fill=col, outline=outline, width=2)
        else:
            # Single eighth note with curved flag
            dr.rectangle([28, 10, 35, 48], fill=col, outline=outline, width=2)
            dr.polygon([(34, 10), (52, 20), (48, 30), (34, 22)], fill=col, outline=outline)
            dr.ellipse([16, 40, 36, 56], fill=col, outline=outline, width=2)

    elif theme == "elements":
        tiles = [
            ("H",  "1",  (56, 189, 248, 245),  (12, 74, 110, 240)),
            ("O",  "8",  (52, 211, 153, 245),  (6, 78, 59, 240)),
            ("Au", "79", (250, 204, 21, 245),  (113, 63, 18, 240)),
            ("Fe", "26", (244, 114, 182, 245), (131, 24, 67, 240)),
        ]
        sym, num, border_c, bg_c = tiles[idx % len(tiles)]
        if idx == 3:
            # Glowing Atom symbol
            dr.ellipse([8, 22, 56, 42], outline=(56, 189, 248, 240), width=3)
            dr.ellipse([22, 8, 42, 56], outline=(168, 85, 247, 240), width=3)
            dr.line([(13, 13), (51, 51)], fill=(52, 211, 153, 200), width=2)
            dr.ellipse([25, 25, 39, 39], fill=(250, 204, 21, 255))
        else:
            dr.rounded_rectangle([6, 6, 58, 58], radius=10, fill=bg_c, outline=border_c, width=3)
            f_num = _load_font(12)
            f_sym = _load_font(24)
            dr.text((12, 9), num, fill=border_c, font=f_num)
            bbox = dr.textbbox((0, 0), sym, font=f_sym)
            tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            dr.text((32 - tw / 2, 35 - th / 2), sym, fill=(255, 255, 255, 255), font=f_sym)

    elif theme == "fire":
        if idx in (0, 2):
            # Stylized flame
            outer = (249, 115, 22, 245) if idx == 0 else (239, 68, 68, 245)
            dr.polygon([(32, 6), (48, 26), (52, 42), (42, 56), (22, 56), (12, 42), (16, 26)], fill=outer)
            dr.polygon([(32, 20), (42, 36), (38, 52), (26, 52), (22, 36)], fill=(250, 204, 21, 255))
            dr.ellipse([27, 40, 37, 52], fill=(255, 251, 235, 255))
        else:
            # Electric lightning bolt
            dr.polygon([(38, 6), (16, 34), (30, 34), (24, 58), (48, 28), (34, 28)], fill=(250, 204, 21, 255), outline=(234, 88, 12, 255))

    elif theme == "horror":
        if idx == 0:
            # Eerie glowing eye / wisp
            dr.polygon([(8, 32), (32, 14), (56, 32), (32, 50)], fill=(127, 29, 29, 235), outline=(248, 113, 113, 255))
            dr.ellipse([22, 22, 42, 42], fill=(239, 68, 68, 255))
            dr.ellipse([28, 26, 36, 38], fill=(10, 10, 16, 255))
        elif idx == 1:
            # Purple shadow wisp
            dr.polygon([(32, 8), (50, 28), (44, 54), (32, 44), (20, 54), (14, 28)], fill=(126, 34, 206, 235))
            dr.ellipse([24, 24, 40, 40], fill=(216, 180, 254, 240))
        else:
            # Glitch shard
            c1 = (239, 68, 68, 235) if idx == 2 else (168, 85, 247, 235)
            dr.rectangle([10, 18, 50, 30], fill=c1)
            dr.rectangle([18, 28, 56, 40], fill=(24, 24, 34, 230), outline=(255, 255, 255, 190), width=2)
            dr.rectangle([14, 38, 44, 46], fill=(244, 63, 94, 220))

    elif theme == "neon":
        cols = [(0, 240, 255, 245), (255, 46, 147, 245), (18, 250, 5, 245), (168, 85, 247, 245)]
        col = cols[idx % len(cols)]
        if idx % 2 == 0:
            # Hollow glowing neon diamond
            dr.polygon([(32, 8), (56, 32), (32, 56), (8, 32)], fill=(col[0], col[1], col[2], 70), outline=col)
            dr.line([(32, 8), (56, 32), (32, 56), (8, 32), (32, 8)], fill=col, width=4)
            dr.polygon([(32, 20), (44, 32), (32, 44), (20, 32)], fill=(255, 255, 255, 220))
        else:
            # Neon triangle / prism
            dr.polygon([(32, 10), (54, 52), (10, 52)], fill=(col[0], col[1], col[2], 75), outline=col)
            dr.line([(32, 10), (54, 52), (10, 52), (32, 10)], fill=col, width=4)

    else:  # stars
        cols = [(250, 204, 21, 250), (56, 189, 248, 250), (244, 114, 182, 250), (255, 255, 255, 250)]
        col = cols[idx % len(cols)]
        pts = _draw_star_poly(32, 32, 26, 11, points=5 if idx % 2 == 0 else 4)
        dr.polygon(pts, fill=col, outline=(255, 255, 255, 240))

    return im


def ensure_particle_assets(theme: str) -> str:
    """
    Guarantee `mods/MiMusica/images/mimusica/particles/<theme>_0..3.png` exist on disk.
    Returns the normalized theme id ('roses', 'notes', 'elements', 'fire', 'horror', 'neon', 'stars').
    """
    valid = {"roses", "notes", "elements", "fire", "horror", "neon", "stars"}
    t = str(theme or "roses").strip().lower()
    if t not in valid:
        t = "roses"

    out_dir = os.path.join(MOD_DIR, "images", "mimusica", "particles")
    os.makedirs(out_dir, exist_ok=True)
    for i in range(4):
        p = os.path.join(out_dir, f"{t}_{i}.png")
        if not os.path.isfile(p) or os.path.getsize(p) < 128:
            im = _render_particle_variant(t, i)
            im.save(p, "PNG", optimize=True)
    return t
