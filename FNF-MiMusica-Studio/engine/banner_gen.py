"""
FNF MiMusica Studio v6 — Custom Per-Song Album Banner, Palette Extractor & Freeplay Theme Generator
Generates 100% native Friday Night Funkin' v0.8.6 V-Slice Freeplay assets:
  - mods/MiMusica/data/ui/freeplay/albums/mm-<sid>.json
  - mods/MiMusica/images/freeplay/albumRoll/mm-<sid>.png       (262x262 RGBA custom album cover!)
  - mods/MiMusica/images/freeplay/albumRoll/mm-<sid>-text.png  (468x133 RGBA Sparrow animated title!)
  - mods/MiMusica/images/freeplay/albumRoll/mm-<sid>-text.xml  (exact idle0001..0008 + switch0001..0004!)
  - mods/MiMusica/data/ui/freeplay/mimusica_themes.json        (per-song color themes for dynamic Freeplay tint!)
  - mods/MiMusica/images/mimusica/tv_bezel.png                 (custom FNF-style CRT TV-Head bezel sprite!)
"""
import colorsys
import hashlib
import json
import math
import os
import re
import subprocess
import sys
import urllib.request
from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from .config import MOD_DIR, PROJECTS_DIR

# Curated vibrant pro palettes (primary, secondary, bgDark) for procedural covers
_CURATED_PALETTES = [
    ("#ff2e93", "#00e5ff", "#1a0b2e"),
    ("#7c3aed", "#38bdf8", "#120c2b"),
    ("#ef4444", "#facc15", "#26090c"),
    ("#10b981", "#22d3ee", "#07201a"),
    ("#f97316", "#ec4899", "#241008"),
    ("#3b82f6", "#a855f7", "#0b142c"),
    ("#e11d48", "#fb7185", "#220814"),
    ("#06b6d4", "#818cf8", "#071c26"),
    ("#eab308", "#f43f5e", "#211906"),
    ("#8b5cf6", "#34d399", "#130d29"),
]


def _hex_to_rgb(h: str, fallback=(59, 130, 246)):
    try:
        s = str(h or "").strip().lstrip("#")
        if len(s) == 6:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
    except Exception:
        pass
    return fallback


def _rgb_to_hex(rgb) -> str:
    r, g, b = [max(0, min(255, int(round(c)))) for c in rgb[:3]]
    return f"#{r:02x}{g:02x}{b:02x}"


def _load_font(size: int, bold: bool = True):
    candidates = (
        [
            r"C:\Windows\Fonts\impact.ttf",
            r"C:\Windows\Fonts\ariblk.ttf",
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\segoeuib.ttf",
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\segoeui.ttf",
        ]
    )
    for fp in candidates:
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                continue
    return ImageFont.load_default()


def default_palette_for_song(song_id: str) -> dict:
    h = int(hashlib.md5(str(song_id or "song").encode("utf-8")).hexdigest()[:8], 16)
    p, s, bg = _CURATED_PALETTES[h % len(_CURATED_PALETTES)]
    return {"primary": p, "secondary": s, "bgDark": bg}


def extract_palette_from_image(img: Image.Image, fallback_id: str = "song") -> dict:
    """Extract vibrant dominant primary, complementary secondary, and deep dark bg hex colors."""
    try:
        small = img.convert("RGB").resize((96, 96), Image.Resampling.BILINEAR)
        q = small.quantize(colors=10, method=Image.Quantize.MEDIANCUT)
        pal = q.getpalette() or []
        counts = sorted(q.getcolors() or [], reverse=True)
        scored = []
        for cnt, idx in counts:
            if idx * 3 + 2 >= len(pal):
                continue
            r, g, b = pal[idx * 3 : idx * 3 + 3]
            hue, sat, val = colorsys.rgb_to_hsv(r / 255.0, g / 255.0, b / 255.0)
            # Favor vivid, readable colors over pure black/white/gray
            vib = sat * (0.45 + 0.55 * (1.0 - abs(val - 0.72)))
            score = vib * (0.35 + 0.65 * math.sqrt(cnt / (96.0 * 96.0)))
            scored.append((score, (r, g, b), hue, sat, val))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return default_palette_for_song(fallback_id)

        _, pr_rgb, pr_h, pr_s, pr_v = scored[0]
        # Lift saturation/brightness gently if image is very dark/desaturated
        if pr_s < 0.28 or pr_v < 0.42:
            r1, g1, b1 = colorsys.hsv_to_rgb(pr_h, max(0.55, pr_s), max(0.75, pr_v))
            pr_rgb = (int(r1 * 255), int(g1 * 255), int(b1 * 255))

        # Pick distinct secondary color (hue distance >= 0.14)
        sec_rgb = None
        for _, rgb, hue, sat, val in scored[1:]:
            hd = min(abs(hue - pr_h), 1.0 - abs(hue - pr_h))
            if hd >= 0.14 and sat >= 0.25 and val >= 0.35:
                r2, g2, b2 = colorsys.hsv_to_rgb(hue, max(0.55, sat), max(0.78, val))
                sec_rgb = (int(r2 * 255), int(g2 * 255), int(b2 * 255))
                break
        if sec_rgb is None:
            r2, g2, b2 = colorsys.hsv_to_rgb((pr_h + 0.38) % 1.0, 0.72, 0.92)
            sec_rgb = (int(r2 * 255), int(g2 * 255), int(b2 * 255))

        rd, gd, bd = colorsys.hsv_to_rgb(pr_h, min(0.75, max(0.35, pr_s)), 0.18)
        bg_rgb = (int(rd * 255), int(gd * 255), int(bd * 255))
        return {
            "primary": _rgb_to_hex(pr_rgb),
            "secondary": _rgb_to_hex(sec_rgb),
            "bgDark": _rgb_to_hex(bg_rgb),
        }
    except Exception:
        return default_palette_for_song(fallback_id)


def extract_embedded_cover(audio_path: str, dst_png: str) -> bool:
    """Extract embedded ID3 / MP4 cover art from a local audio file via FFmpeg."""
    if not audio_path or not os.path.isfile(audio_path):
        return False
    os.makedirs(os.path.dirname(dst_png), exist_ok=True)
    try:
        res = subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", audio_path, "-an", "-vcodec", "png", "-frames:v", "1", dst_png],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=12,
        )
        return res.returncode == 0 and os.path.isfile(dst_png) and os.path.getsize(dst_png) > 1000
    except Exception:
        return False


def download_thumbnail_image(thumb_url: str, dst_png: str) -> bool:
    """Download YouTube/media thumbnail and save cleanly as PNG."""
    if not thumb_url:
        return False
    os.makedirs(os.path.dirname(dst_png), exist_ok=True)
    try:
        req = urllib.request.Request(thumb_url, headers={"User-Agent": "FNF-MiMusica-Studio/6.0"})
        with urllib.request.urlopen(req, timeout=12) as resp:
            raw = resp.read()
        tmp = dst_png + ".raw"
        with open(tmp, "wb") as f:
            f.write(raw)
        img = Image.open(tmp).convert("RGBA")
        img.save(dst_png, "PNG")
        try:
            os.remove(tmp)
        except OSError:
            pass
        return True
    except Exception:
        return False


def _extract_yt_id(url: str) -> str:
    if not url:
        return ""
    m = re.search(r"(?:v=|youtu\.be/|shorts/|embed/)([A-Za-z0-9_-]{11})", str(url))
    return m.group(1) if m else ""


def fetch_youtube_thumbnail_auto(query_title: str, artist: str, dst_png: str, source_url: str = "") -> bool:
    """
    Fetch the real YouTube thumbnail for a song:
    1) Direct fast fetch from i.ytimg.com if source_url has a YouTube ID.
    2) Otherwise fast metadata-only yt-dlp `ytsearch1:` lookup (no video download!).
    """
    vid_id = _extract_yt_id(source_url)
    if vid_id:
        for qual in ("hqdefault.jpg", "sddefault.jpg", "mqdefault.jpg"):
            if download_thumbnail_image(f"https://i.ytimg.com/vi/{vid_id}/{qual}", dst_png):
                return True

    q_title = str(query_title or "").strip()
    q_artist = str(artist or "").strip()
    if not q_title:
        return False
    if q_artist.lower() in ("mi música", "mi musica", "unknown", "desconocido"):
        q_artist = ""
    query = f"{q_artist} {q_title}".strip() if (q_artist and q_artist.lower() not in q_title.lower()) else q_title

    # Locate yt-dlp inside current venv or PATH
    yt_dlp_bin = os.path.join(os.path.dirname(sys.executable), "yt-dlp.exe")
    if not os.path.isfile(yt_dlp_bin):
        yt_dlp_bin = "yt-dlp"
    try:
        res = subprocess.run(
            [
                yt_dlp_bin,
                "--no-playlist",
                "--skip-download",
                "--print",
                "%(thumbnail)s",
                f"ytsearch1:{query}",
            ],
            capture_output=True,
            text=True,
            timeout=14,
        )
        if res.returncode == 0:
            for line in (res.stdout or "").splitlines():
                u = line.strip()
                if u.startswith("http"):
                    if download_thumbnail_image(u, dst_png):
                        return True
    except Exception:
        pass
    return False


def _strip_black_bars(img: Image.Image) -> Image.Image:
    """Trim top/bottom (or left/right) black letterbox bars common on YouTube 4:3 hqdefault thumbnails."""
    im = img.convert("RGB")
    w, h = im.size
    if w < 60 or h < 60:
        return img.convert("RGBA")
    px = im.load()
    # Scan top & bottom dark rows (mean brightness < 14)
    top = 0
    while top < int(h * 0.22):
        row_avg = sum(px[x, top][0] + px[x, top][1] + px[x, top][2] for x in range(0, w, max(1, w // 32))) / (3 * max(1, len(range(0, w, max(1, w // 32)))))
        if row_avg < 14:
            top += 1
        else:
            break
    bot = h - 1
    while bot > int(h * 0.78):
        row_avg = sum(px[x, bot][0] + px[x, bot][1] + px[x, bot][2] for x in range(0, w, max(1, w // 32))) / (3 * max(1, len(range(0, w, max(1, w // 32)))))
        if row_avg < 14:
            bot -= 1
        else:
            break
    if bot - top >= int(h * 0.55) and (top > 4 or bot < h - 5):
        return img.convert("RGBA").crop((0, top, w, bot + 1))
    return img.convert("RGBA")


def _fit_square_crop(img: Image.Image, size: int) -> Image.Image:
    im = _strip_black_bars(img)
    w, h = im.size
    side = min(w, h)
    x0 = (w - side) // 2
    y0 = (h - side) // 2
    cropped = im.crop((x0, y0, x0 + side, y0 + side))
    out = cropped.resize((size, size), Image.Resampling.LANCZOS)
    # Slight punchy contrast/color boost so thumbnails pop inside tilted Freeplay album roll
    rgb = ImageEnhance.Contrast(out.convert("RGB")).enhance(1.08)
    rgb = ImageEnhance.Color(rgb).enhance(1.12)
    return rgb.convert("RGBA")


def _wrap_cover_title(title: str, max_chars: int = 14) -> list:
    txt = str(title or "MI MÚSICA").strip().upper()
    if len(txt) <= max_chars:
        return [txt]
    words = txt.split()
    lines = []
    cur = ""
    for w in words:
        cand = (cur + " " + w).strip() if cur else w
        if len(cand) <= max_chars or not cur:
            cur = cand
        else:
            lines.append(cur)
            cur = w
        if len(lines) >= 2:
            break
    if cur and len(lines) < 3:
        lines.append(cur)
    return [ln[:18] for ln in lines[:3]]


def _render_procedural_cover(size: int, title: str, artist: str, pal: dict) -> Image.Image:
    """Render a vivid, representative FNF album cover with big song title & song color palette."""
    c1 = _hex_to_rgb(pal["primary"])
    c2 = _hex_to_rgb(pal["secondary"])
    bg = _hex_to_rgb(pal["bgDark"])

    img = Image.new("RGBA", (size, size), (*bg, 255))
    draw = ImageDraw.Draw(img, "RGBA")

    # Vivid diagonal gradient from bg -> primary -> secondary
    for y in range(size):
        t = y / float(max(1, size - 1))
        r = int(bg[0] * (1 - t * 0.72) + c1[0] * t * 0.78)
        g = int(bg[1] * (1 - t * 0.72) + c1[1] * t * 0.78)
        b = int(bg[2] * (1 - t * 0.72) + c1[2] * t * 0.78)
        draw.line([(0, y), (size, y)], fill=(r, g, b, 255))

    # Comic diagonal stripes
    for k in range(-size, size * 2, 24):
        draw.line([(k, 0), (k - 90, size)], fill=(*c2, 34), width=8)

    # Radial glow burst + stylized vinyl crest in upper-right
    glow = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    gd = ImageDraw.Draw(glow)
    gd.ellipse([size // 2 - 95, 16, size // 2 + 95, 206], fill=(*c1, 150))
    gd.ellipse([size // 2 - 65, 36, size // 2 + 65, 166], fill=(*c2, 130))
    glow = glow.filter(ImageFilter.GaussianBlur(22))
    img = Image.alpha_composite(img, glow)
    draw = ImageDraw.Draw(img, "RGBA")

    # Equalizer bars along upper background
    h_seed = int(hashlib.md5(str(title).encode("utf-8")).hexdigest()[:8], 16)
    for i in range(11):
        bh = 18 + ((h_seed >> (i * 2)) & 0x7) * 7
        bx = 16 + i * 21
        draw.rounded_rectangle([bx, 72 - bh, bx + 13, 76], radius=3, fill=(*c2, 145), outline=(0, 0, 0, 120), width=1)

    # Vinyl emblem badge behind title
    cx, cy = size // 2, int(size * 0.44)
    draw.ellipse([cx - 64, cy - 64, cx + 64, cy + 64], fill=(12, 14, 22, 225), outline=(*c2, 220), width=3)
    for rad in (52, 42, 32):
        draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], outline=(255, 255, 255, 34), width=1)
    draw.ellipse([cx - 20, cy - 20, cx + 20, cy + 20], fill=(*c1, 255), outline=(0, 0, 0, 255), width=2)

    # BIG readable wrapped song title directly centered on the procedural cover!
    lines = _wrap_cover_title(title, max_chars=13)
    fsize = 34 if len(lines) == 1 else (28 if len(lines) == 2 else 23)
    f_tit = _load_font(fsize, bold=True)
    while fsize > 15:
        f_tit = _load_font(fsize, bold=True)
        mw = max((draw.textbbox((0, 0), ln, font=f_tit)[2] for ln in lines), default=0)
        if mw <= size - 28:
            break
        fsize -= 2

    line_h = fsize + 5
    y0 = int(size * 0.44) - (len(lines) * line_h) // 2
    for ln in lines:
        bb = draw.textbbox((0, 0), ln, font=f_tit)
        tw = bb[2] - bb[0]
        tx = max(12, (size - tw) // 2)
        draw.text((tx + 2, y0 + 3), ln, font=f_tit, fill=(0, 0, 0, 240), stroke_width=4, stroke_fill=(0, 0, 0, 255))
        draw.text((tx, y0), ln, font=f_tit, fill=(255, 255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0, 255))
        y0 += line_h

    return img


def _render_album_cover_262(src_img_path: str, title: str, artist: str, pal: dict) -> Image.Image:
    """Create the official 262x262 FNF Freeplay square album cover PNG."""
    size = 262
    c1 = _hex_to_rgb(pal["primary"])
    c2 = _hex_to_rgb(pal["secondary"])
    used_photo = False

    if src_img_path and os.path.isfile(src_img_path):
        try:
            base = _fit_square_crop(Image.open(src_img_path), size)
            used_photo = True
        except Exception:
            base = _render_procedural_cover(size, title, artist, pal)
    else:
        base = _render_procedural_cover(size, title, artist, pal)

    # Subtle bottom gradient vignette so FNF title/artist reads cleanly over YouTube photos too
    overlay = Image.new("RGBA", (size, size), (0, 0, 0, 0))
    od = ImageDraw.Draw(overlay, "RGBA")
    y_vig = int(size * (0.52 if used_photo else 0.64))
    for y in range(y_vig, size):
        frac = max(0.0, (y - y_vig) / float(max(1, size - y_vig)))
        alpha = int(min(230, (frac ** 1.35) * 230))
        od.line([(0, y), (size, y)], fill=(8, 10, 16, alpha))

    # Glossy corner diagonal sheen
    od.polygon([(0, 0), (size * 0.56, 0), (0, size * 0.36)], fill=(255, 255, 255, 16))

    # Accent color top & bottom strips + crisp FNF black comic border
    od.rectangle([0, 0, size - 1, 5], fill=(*c1, 245))
    od.rectangle([0, size - 6, size - 1, size - 1], fill=(*c2, 245))
    od.rectangle([0, 0, size - 1, size - 1], outline=(0, 0, 0, 255), width=4)
    od.rectangle([4, 4, size - 5, size - 5], outline=(*c1, 165), width=2)

    img = Image.alpha_composite(base, overlay)
    draw = ImageDraw.Draw(img, "RGBA")

    # On photo/YouTube covers, stamp crisp readable title right above the artist pill!
    if used_photo:
        t_txt = str(title or "MI MÚSICA").strip().upper()[:26]
        f_sz = 20
        f_t = _load_font(f_sz, bold=True)
        while f_sz > 12:
            f_t = _load_font(f_sz, bold=True)
            bb_t = draw.textbbox((0, 0), t_txt, font=f_t)
            if (bb_t[2] - bb_t[0]) <= size - 26:
                break
            f_sz -= 1
        bb_t = draw.textbbox((0, 0), t_txt, font=f_t)
        th_t = bb_t[3] - bb_t[1]
        ty_t = size - 44 - th_t - bb_t[1]
        draw.text((12 - bb_t[0], ty_t), t_txt, font=f_t, fill=(255, 255, 255, 255), stroke_width=3, stroke_fill=(0, 0, 0, 255))

    # Clean artist tag pill at bottom-left inside cover (exact glyph-centered bbox!)
    art_txt = str(artist or "MI MÚSICA").strip().upper()[:22]
    f_art = _load_font(12, bold=False)
    bb = draw.textbbox((0, 0), art_txt, font=f_art)
    aw, ah = bb[2] - bb[0], bb[3] - bb[1]
    pad_x, pad_y = 7, 4
    pill_h = ah + pad_y * 2
    pill_w = min(size - 24, aw + pad_x * 2)
    px = 12
    py = size - pill_h - 11
    draw.rounded_rectangle([px, py, px + pill_w, py + pill_h], radius=5, fill=(*c1, 235), outline=(0, 0, 0, 255), width=2)
    draw.text((px + pad_x - bb[0], py + pad_y - bb[1]), art_txt, font=f_art, fill=(255, 255, 255, 255), stroke_width=1, stroke_fill=(0, 0, 0, 255))

    return img


def _render_album_title_sparrow(title: str, subtitle: str, pal: dict, out_png: str, out_xml: str):
    """
    Create the official 468x133 FNF Freeplay Album Title Sparrow atlas (`idle` + `switch`)
    matching volume1-text.png / volume1-text.xml dimensions and SubTexture names exactly!
    """
    w_frame, h_frame = 233, 133
    sheet = Image.new("RGBA", (468, 133), (0, 0, 0, 0))
    c1 = _hex_to_rgb(pal["primary"])
    c2 = _hex_to_rgb(pal["secondary"])

    disp = str(title or "MI MÚSICA").strip().upper()
    sub = str(subtitle or "MI MÚSICA OST").strip().upper()[:20]

    # Split title cleanly into 1 or 2 bold comic lines
    if len(disp) > 13 and " " in disp:
        parts = disp.split(" ")
        best_i = 1
        best_d = 999
        for i in range(1, len(parts)):
            l1 = " ".join(parts[:i])
            l2 = " ".join(parts[i:])
            d = abs(len(l1) - len(l2))
            if d < best_d:
                best_d, best_i = d, i
        lines = [" ".join(parts[:best_i])[:16], " ".join(parts[best_i:])[:16]]
    else:
        lines = [disp[:16]]

    def draw_panel(x_off: int, y_shift: int, tint_top):
        panel = Image.new("RGBA", (w_frame, h_frame), (0, 0, 0, 0))
        d = ImageDraw.Draw(panel, "RGBA")

        # Subtitle pill metrics first so we reserve guaranteed bottom clearance (ZERO clipping!)
        f_sub = _load_font(13, bold=True)
        bb_s = d.textbbox((0, 0), sub, font=f_sub)
        sw, sh = bb_s[2] - bb_s[0], bb_s[3] - bb_s[1]
        sub_pad_x, sub_pad_y = 9, 4
        pill_w = min(w_frame - 16, sw + sub_pad_x * 2)
        pill_h = sh + sub_pad_y * 2

        # Choose largest bold font that fits BOTH horizontally (<= 204px) AND vertically above the subtitle pill!
        avail_title_h = h_frame - pill_h - 24
        fsize = 32 if len(lines) == 1 else 26
        f_title = _load_font(fsize, bold=True)
        line_bboxes = []
        while fsize >= 14:
            f_title = _load_font(fsize, bold=True)
            line_bboxes = [d.textbbox((0, 0), ln, font=f_title) for ln in lines]
            max_w = max((bb[2] - bb[0] for bb in line_bboxes), default=0)
            sum_h = sum((bb[3] - bb[1]) for bb in line_bboxes) + max(0, len(lines) - 1) * 7
            if max_w <= 204 and sum_h <= avail_title_h:
                break
            fsize -= 2

        line_gap = 7
        title_block_h = sum((bb[3] - bb[1]) for bb in line_bboxes) + max(0, len(lines) - 1) * line_gap
        total_h = title_block_h + 10 + pill_h
        y_top = max(8, min(h_frame - total_h - 10, (h_frame - total_h) // 2 + y_shift))

        y_cur = y_top
        for idx, (ln, bb) in enumerate(zip(lines, line_bboxes)):
            tw = bb[2] - bb[0]
            th = bb[3] - bb[1]
            tx = max(8, (w_frame - tw) // 2) - bb[0]
            ty = y_cur - bb[1]
            # Bold comic hard drop-shadow in accent color
            d.text((tx + 3, ty + 3), ln, font=f_title, fill=(*c1, 255), stroke_width=4, stroke_fill=(0, 0, 0, 255))
            # Crisp main text with thick FNF black ink outline
            fill_c = tint_top if idx == 0 else (255, 255, 255, 255)
            d.text((tx, ty), ln, font=f_title, fill=fill_c, stroke_width=4, stroke_fill=(0, 0, 0, 255))
            y_cur += th + line_gap

        # Subtitle ribbon ("ALHAN" / artist / custom subtitle) — mathematically centered inside pill with >=10px bottom safety!
        pill_x = max(8, (w_frame - pill_w) // 2)
        pill_y = min(h_frame - pill_h - 10, y_cur + 3)
        d.rounded_rectangle([pill_x, pill_y, pill_x + pill_w, pill_y + pill_h], radius=6, fill=(*c2, 240), outline=(0, 0, 0, 255), width=2)
        txt_x = pill_x + (pill_w - sw) // 2 - bb_s[0]
        txt_y = pill_y + (pill_h - sh) // 2 - bb_s[1]
        d.text((txt_x, txt_y), sub, font=f_sub, fill=(10, 12, 18, 255))

        sheet.paste(panel, (x_off, 0), panel)

    draw_panel(0, 0, (255, 255, 255, 255))
    draw_panel(234, -4, (*c2, 255))
    sheet.save(out_png, "PNG")

    img_base = os.path.basename(out_png)
    xml = f"""<?xml version="1.0" encoding="UTF-8"?>
<TextureAtlas imagePath="{img_base}" width="468" height="133">
  <SubTexture name="switch0001" x="234" y="0" width="233" height="133" frameX="0" frameY="-7" frameWidth="234" frameHeight="142"/>
  <SubTexture name="switch0002" x="234" y="0" width="233" height="133" frameX="0" frameY="-7" frameWidth="234" frameHeight="142"/>
  <SubTexture name="switch0003" x="234" y="0" width="233" height="133" frameX="0" frameY="-7" frameWidth="234" frameHeight="142"/>
  <SubTexture name="switch0004" x="234" y="0" width="233" height="133" frameX="0" frameY="-7" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0001" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0002" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0003" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0004" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0005" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0006" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0007" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
  <SubTexture name="idle0008" x="0" y="0" width="233" height="133" frameX="0" frameY="0" frameWidth="234" frameHeight="142"/>
</TextureAtlas>
"""
    with open(out_xml, "w", encoding="utf-8") as f:
        f.write(xml)


def ensure_tv_bezel_asset() -> str:
    """
    Generate a crisp FNF-style retro CRT TV-Head frame PNG with transparent inner screen window
    so the live YouTube FlxVideoSprite renders cleanly INSIDE the TV mounted on Dad's head!
    """
    out_dir = os.path.join(MOD_DIR, "images", "mimusica")
    os.makedirs(out_dir, exist_ok=True)
    out_path = os.path.join(out_dir, "tv_bezel.png")

    W, H = 340, 232
    img = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    d = ImageDraw.Draw(img, "RGBA")

    # Rabbit-ear antennas on top of TV
    d.line([(135, 36), (92, 6)], fill=(18, 20, 28, 255), width=8)
    d.line([(135, 36), (92, 6)], fill=(140, 152, 178, 255), width=4)
    d.line([(205, 36), (248, 6)], fill=(18, 20, 28, 255), width=8)
    d.line([(205, 36), (248, 6)], fill=(140, 152, 178, 255), width=4)
    d.ellipse([84, 0, 99, 15], fill=(255, 46, 147, 255), outline=(0, 0, 0, 255), width=3)
    d.ellipse([241, 0, 256, 15], fill=(0, 240, 255, 255), outline=(0, 0, 0, 255), width=3)
    d.rounded_rectangle([124, 24, 216, 44], radius=8, fill=(46, 52, 68, 255), outline=(0, 0, 0, 255), width=4)

    # Main chunky CRT TV casing (thick FNF comic outline)
    d.rounded_rectangle([8, 34, W - 8, H - 10], radius=24, fill=(32, 36, 48, 255), outline=(0, 0, 0, 255), width=6)
    # Metallic top bevel highlight
    d.rounded_rectangle([16, 40, W - 16, H - 16], radius=18, outline=(78, 88, 114, 200), width=3)

    # Right-side control strip (2 vintage dials + power LED + speaker grill)
    d.ellipse([W - 44, 64, W - 20, 88], fill=(64, 72, 92, 255), outline=(0, 0, 0, 255), width=3)
    d.line([(W - 32, 68), (W - 32, 78)], fill=(230, 236, 250, 255), width=2)
    d.ellipse([W - 44, 98, W - 20, 122], fill=(64, 72, 92, 255), outline=(0, 0, 0, 255), width=3)
    d.line([(W - 32, 102), (W - 24, 110)], fill=(230, 236, 250, 255), width=2)
    # Speaker vent slits
    for sy in range(136, 178, 8):
        d.line([(W - 42, sy), (W - 22, sy)], fill=(12, 14, 20, 255), width=3)
    # Glowing green power LED
    d.ellipse([W - 38, 188, W - 24, 202], fill=(34, 255, 136, 255), outline=(0, 0, 0, 255), width=2)

    # Cut out the inner CRT screen window (x=24..284, y=50..206 -> 260x156 exact 16:9.6 area!)
    scr = (24, 50, 284, 206)
    d.rounded_rectangle([scr[0] - 4, scr[1] - 4, scr[2] + 4, scr[3] + 4], radius=12, fill=(10, 12, 18, 255), outline=(0, 0, 0, 255), width=4)
    # Clear alpha inside screen so live video shines right through!
    mask = Image.new("L", (W, H), 255)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle(scr, radius=10, fill=0)
    r_ch, g_ch, b_ch, a_ch = img.split()
    new_a = Image.composite(a_ch, Image.new("L", (W, H), 0), mask)
    img = Image.merge("RGBA", (r_ch, g_ch, b_ch, new_a))

    # Subtle glass corner reflection over top-left of screen
    refl = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    rd = ImageDraw.Draw(refl, "RGBA")
    rd.polygon([(28, 54), (118, 54), (28, 102)], fill=(255, 255, 255, 26))
    img = Image.alpha_composite(img, refl)

    img.save(out_path, "PNG")
    return out_path


def register_freeplay_theme(
    song_id: str,
    title: str,
    artist: str,
    album_id: str,
    pal: dict,
    preview_start_ms: int = None,
    preview_end_ms: int = None,
):
    """Persist song color theme + preview window into mods/MiMusica/data/ui/freeplay/mimusica_themes.json."""
    themes_path = os.path.join(MOD_DIR, "data", "ui", "freeplay", "mimusica_themes.json")
    os.makedirs(os.path.dirname(themes_path), exist_ok=True)
    data = {}
    if os.path.exists(themes_path):
        try:
            data = json.load(open(themes_path, "r", encoding="utf-8"))
        except Exception:
            data = {}
    prev_entry = data.get(song_id) or {}
    data[song_id] = {
        "title": title,
        "artist": artist,
        "albumId": album_id,
        "primary": pal["primary"],
        "secondary": pal["secondary"],
        "bgDark": pal["bgDark"],
        "previewStart": int(preview_start_ms) if preview_start_ms is not None else int(prev_entry.get("previewStart", 20000)),
        "previewEnd": int(preview_end_ms) if preview_end_ms is not None else int(prev_entry.get("previewEnd", 40000)),
    }
    with open(themes_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def ensure_polymod_icon() -> str:
    """Create mods/MiMusica/_polymod_icon.png (256x256) so Polymod loads cleanly with 0 icon warnings."""
    out_path = os.path.join(MOD_DIR, "_polymod_icon.png")
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 1000:
        return out_path
    os.makedirs(MOD_DIR, exist_ok=True)
    img = _render_procedural_cover(256, "MI MUSICA", "STUDIO v6", {"primary": "#3b82f6", "secondary": "#06b6d4", "bgDark": "#0b1020"})
    img.save(out_path, "PNG")
    return out_path


def ensure_freeplay_theme_module():
    """
    Write mods/MiMusica/scripts/modules/MiMusicaFreeplayModule.hxc:
    1) Fixes OpenGL white-box texture bug by persisting custom album FlxGraphic (`persist=true`)
       and re-binding `fp.albumRoll.newAlbumArt.replaceSymbolGraphic('album art placeholder', g)`.
    2) Hooks FreeplayState.onCapsuleSelected (inspired by FNF's [TAB] color switcher!)
       so highlighting ANY MiMusica song smoothly shifts Freeplay accent colors & background tint
       to match that song's custom album banner palette!
    """
    mod_scripts_dir = os.path.join(MOD_DIR, "scripts", "modules")
    os.makedirs(mod_scripts_dir, exist_ok=True)
    hxc_path = os.path.join(mod_scripts_dir, "MiMusicaFreeplayModule.hxc")

    code = """import Reflect;
import StringTools;
import flixel.FlxG;
import flixel.tweens.FlxEase;
import flixel.tweens.FlxTween;
import flixel.util.FlxColor;
import funkin.Assets;
import funkin.Paths;
import funkin.audio.FunkinSound;
import funkin.graphics.FunkinSprite;
import funkin.modding.module.Module;
import funkin.ui.freeplay.FreeplayState;
import haxe.Json;

class MiMusicaFreeplayModule extends Module
{
  var themeMap:Dynamic = null;
  var tintOverlay:FunkinSprite = null;
  var accentBar:FunkinSprite = null;
  var lastSongId:String = '';
  var lastAlbumId:String = '';
  var activeSongIsCustom:Bool = false;
  var activePreviewStart:Float = 0;
  var activePreviewEnd:Float = 20000;
  var activeFp:FreeplayState = null;

  // Full-mix Freeplay preview vocal accompaniment (synced with Freeplay's Inst.ogg!)
  var prevVocDad:FunkinSound = null;
  var prevVocBf:FunkinSound = null;
  var prevLoadedFor:String = '';
  var prevSyncTimer:Float = 0;

  public function new()
  {
    super('MiMusicaFreeplayModule', 10);
  }

  function parseHexColor(hex:Dynamic, fallback:Int):Int
  {
    if (hex == null) return fallback;
    var s:String = Std.string(hex);
    if (StringTools.startsWith(s, '#')) s = s.substr(1);
    else if (StringTools.startsWith(s, '0x') || StringTools.startsWith(s, '0X')) s = s.substr(2);
    if (s.length == 6) s = 'FF' + s;
    var v:Null<Int> = Std.parseInt('0x' + s);
    return v != null ? v : fallback;
  }

  function stopPreviewVocals():Void
  {
    try { if (prevVocDad != null) { prevVocDad.stop(); prevVocDad.destroy(); } } catch (e:Dynamic) {}
    try { if (prevVocBf != null) { prevVocBf.stop(); prevVocBf.destroy(); } } catch (e:Dynamic) {}
    prevVocDad = null;
    prevVocBf = null;
    prevLoadedFor = '';
    prevSyncTimer = 0;
  }

  function startPreviewVocalsFor(sid:String, startTimeMs:Float, vol:Float):Void
  {
    stopPreviewVocals();
    if (sid == null || sid == '') return;
    prevLoadedFor = sid;
    try
    {
      var pDad:String = Paths.voices(sid, '-dad');
      if (pDad != null && Assets.exists(pDad))
      {
        prevVocDad = FunkinSound.load(pDad, vol, true, false, false);
        if (prevVocDad != null)
        {
          prevVocDad.play(true, startTimeMs);
          prevVocDad.volume = vol;
        }
      }
    }
    catch (e:Dynamic) { prevVocDad = null; }
    try
    {
      var pBf:String = Paths.voices(sid, '-bf');
      if (pBf != null && Assets.exists(pBf))
      {
        prevVocBf = FunkinSound.load(pBf, vol, true, false, false);
        if (prevVocBf != null)
        {
          prevVocBf.play(true, startTimeMs);
          prevVocBf.volume = vol;
        }
      }
    }
    catch (e:Dynamic) { prevVocBf = null; }
  }

  function loadThemes():Void
  {
    try
    {
      var path:String = Paths.json('ui/freeplay/mimusica_themes');
      if (Assets.exists(path))
      {
        themeMap = Json.parse(Assets.getText(path));
      }
    }
    catch (e:Dynamic)
    {
      themeMap = null;
    }
  }

  function getFreeplay():FreeplayState
  {
    if (FlxG.state != null && FlxG.state.subState != null && Std.isOfType(FlxG.state.subState, FreeplayState))
      return cast FlxG.state.subState;
    if (FlxG.state != null && Std.isOfType(FlxG.state, FreeplayState))
      return cast FlxG.state;
    return null;
  }

  function ensureOverlays(fp:FreeplayState):Void
  {
    if (fp == null) return;
    activeFp = fp;
    if (tintOverlay != null && tintOverlay.exists) return;
    try
    {
      tintOverlay = new FunkinSprite(0, 0);
      tintOverlay.makeSolidColor(FlxG.width, FlxG.height, 0xFFFFFFFF);
      tintOverlay.scrollFactor.set(0, 0);
      tintOverlay.alpha = 0.0;
      tintOverlay.blend = 9; // MULTIPLY/SOFT TINT
      tintOverlay.zIndex = 6;
      fp.add(tintOverlay);

      accentBar = new FunkinSprite(0, 0);
      accentBar.makeSolidColor(FlxG.width, 6, 0xFFFFFFFF);
      accentBar.scrollFactor.set(0, 0);
      accentBar.alpha = 0.0;
      accentBar.zIndex = 999;
      fp.add(accentBar);

      fp.refresh();
    }
    catch (e:Dynamic) {}
  }

  function applyCustomAlbumCover(fp:FreeplayState, albumId:String):Void
  {
    if (fp == null || albumId == null || albumId == '') return;
    try
    {
      var imgPath:String = Paths.image('freeplay/albumRoll/' + albumId);
      if (!Assets.exists(imgPath)) return;

      // Persist the FlxGraphic in VRAM so OpenGL NEVER clears it into a white square!
      var g = FlxG.bitmap.add(imgPath, false, imgPath);
      if (g != null)
      {
        g.persist = true;
        g.destroyOnNoUse = false;
      }

      if (fp.albumRoll != null)
      {
        if (fp.albumRoll.albumId != albumId)
        {
          fp.albumRoll.albumId = albumId;
        }
        if (fp.albumRoll.newAlbumArt != null && g != null)
        {
          fp.albumRoll.newAlbumArt.replaceSymbolGraphic('album art placeholder', g, true);
        }
      }
    }
    catch (e:Dynamic) {}
  }

  public override function onCapsuleSelected(event:CapsuleScriptEvent):Void
  {
    super.onCapsuleSelected(event);
    try
    {
      if (event == null || event.capsule == null || event.capsule.freeplayData == null) return;
      var fd:Dynamic = event.capsule.freeplayData;
      var sid:String = (fd.data != null && fd.data.id != null) ? fd.data.id : (fd.songId != null ? fd.songId : '');
      if (sid == '') return;

      if (themeMap == null) loadThemes();
      var fp:FreeplayState = getFreeplay();
      if (fp == null) return;

      ensureOverlays(fp);

      var entry:Dynamic = (themeMap != null && Reflect.hasField(themeMap, sid)) ? Reflect.field(themeMap, sid) : null;
      if (entry != null)
      {
        if (entry.albumId != null)
        {
          lastAlbumId = entry.albumId;
          applyCustomAlbumCover(fp, entry.albumId);
        }

        if (sid != lastSongId)
        {
          stopPreviewVocals();
          lastSongId = sid;
          activeSongIsCustom = true;
          activePreviewStart = entry.previewStart != null ? entry.previewStart : 20000;
          activePreviewEnd = entry.previewEnd != null ? entry.previewEnd : 40000;

          var prim:Int = parseHexColor(entry.primary, 0xFF3B82F6);
          var sec:Int = parseHexColor(entry.secondary, 0xFF06B6D4);
          if (tintOverlay != null)
          {
            FlxTween.cancelTweensOf(tintOverlay);
            tintOverlay.color = prim;
            FlxTween.tween(tintOverlay, {alpha: 0.20}, 0.28, {ease: FlxEase.quadOut});
          }
          if (accentBar != null)
          {
            FlxTween.cancelTweensOf(accentBar);
            accentBar.color = sec;
            FlxTween.tween(accentBar, {alpha: 0.92}, 0.22, {ease: FlxEase.quadOut});
          }
          if (fp.bgDad != null)
          {
            FlxTween.cancelTweensOf(fp.bgDad);
            FlxTween.color(fp.bgDad, 0.30, fp.bgDad.color, FlxColor.interpolate(0xFFFFFFFF, prim, 0.34));
          }
        }
      }
      else if (sid != lastSongId)
      {
        stopPreviewVocals();
        lastSongId = sid;
        lastAlbumId = '';
        activeSongIsCustom = false;
        if (tintOverlay != null)
        {
          FlxTween.cancelTweensOf(tintOverlay);
          FlxTween.tween(tintOverlay, {alpha: 0.0}, 0.24, {ease: FlxEase.quadOut});
        }
        if (accentBar != null)
        {
          FlxTween.cancelTweensOf(accentBar);
          FlxTween.tween(accentBar, {alpha: 0.0}, 0.20, {ease: FlxEase.quadOut});
        }
        if (fp.bgDad != null)
        {
          FlxTween.cancelTweensOf(fp.bgDad);
          FlxTween.color(fp.bgDad, 0.28, fp.bgDad.color, 0xFFFFFFFF);
        }
      }
    }
    catch (e:Dynamic) {}
  }

  public override function onUpdate(event:UpdateScriptEvent):Void
  {
    super.onUpdate(event);
    if (!activeSongIsCustom || lastSongId == '')
    {
      if (prevVocDad != null || prevVocBf != null) stopPreviewVocals();
      return;
    }

    var fp:FreeplayState = getFreeplay();
    if (fp == null)
    {
      stopPreviewVocals();
      activeSongIsCustom = false;
      return;
    }

    try
    {
      var mus = FlxG.sound.music;
      if (mus == null || !mus.playing)
      {
        if (prevVocDad != null || prevVocBf != null) stopPreviewVocals();
        return;
      }

      // Check if Freeplay is actively playing THIS song's Inst preview (inside its previewStart..previewEnd window)
      var mt:Float = mus.time;
      var inPreviewWindow:Bool = (mt >= Math.max(0, activePreviewStart - 600) && mt <= activePreviewEnd + 1800);
      if (!inPreviewWindow)
      {
        if (prevVocDad != null || prevVocBf != null) stopPreviewVocals();
        return;
      }

      // Boost quiet Freeplay preview volume cleanly up to ~0.92 so the song is loud & unmistakable!
      if (mus.volume > 0.08 && mus.volume < 0.90)
      {
        mus.volume = Math.min(0.92, mus.volume + event.elapsed * 0.85);
      }

      var targetVol:Float = Math.min(1.0, mus.volume * 1.05);

      if (prevLoadedFor != lastSongId)
      {
        startPreviewVocalsFor(lastSongId, mt, targetVol);
      }
      else
      {
        if (prevVocDad != null) prevVocDad.volume = targetVol;
        if (prevVocBf != null) prevVocBf.volume = targetVol;

        prevSyncTimer += event.elapsed;
        if (prevSyncTimer >= 0.20)
        {
          prevSyncTimer = 0;
          if (prevVocDad != null && prevVocDad.playing && Math.abs(prevVocDad.time - mt) > 90)
            prevVocDad.time = mt;
          if (prevVocBf != null && prevVocBf.playing && Math.abs(prevVocBf.time - mt) > 90)
            prevVocBf.time = mt;
        }
      }
    }
    catch (e:Dynamic) {}
  }

  public override function onStateChangeBegin(event:StateChangeScriptEvent):Void
  {
    super.onStateChangeBegin(event);
    stopPreviewVocals();
  }

  public override function onFreeplayClose(event:ScriptEvent):Void
  {
    super.onFreeplayClose(event);
    stopPreviewVocals();
    tintOverlay = null;
    accentBar = null;
    activeFp = null;
    lastSongId = '';
    lastAlbumId = '';
    activeSongIsCustom = false;
    themeMap = null;
  }
}
"""
    with open(hxc_path, "w", encoding="utf-8") as f:
        f.write(code)
    return hxc_path


def ensure_pause_difficulty_module():
    """
    Write mods/MiMusica/scripts/modules/MiMusicaPauseModule.hxc:
    Lets the player switch between ALL 5 difficulties (Easy, Normal, Hard, Erect, Nightmare)
    directly from the Pause Menu ("Change Difficulty" OR keys 1-5 while paused, OR F1-F5 mid-song)
    WITHOUT exiting back to Freeplay — seamlessly crossing between `default` and `erect` variations!
    """
    mod_scripts_dir = os.path.join(MOD_DIR, "scripts", "modules")
    os.makedirs(mod_scripts_dir, exist_ok=True)
    hxc_path = os.path.join(mod_scripts_dir, "MiMusicaPauseModule.hxc")

    code = """import StringTools;
import flixel.FlxG;
import flixel.text.FlxText;
import flixel.text.FlxTextBorderStyle;
import funkin.Paths;
import funkin.graphics.FunkinSprite;
import funkin.modding.module.Module;
import funkin.play.PauseSubState;
import funkin.play.PlayState;
import funkin.ui.transition.LoadingState;

class MiMusicaPauseModule extends Module
{
  var activePause:PauseSubState = null;
  var savedMainEntries:Array<Dynamic> = null;
  var inAllDiffMenu:Bool = false;
  var switching:Bool = false;
  var diffBarBg:FunkinSprite = null;
  var diffBarText:FlxText = null;
  var diffBarHint:FlxText = null;
  var diffBtnSpecs:Array<Dynamic> = [];

  var allDiffIds:Array<String> = ['easy', 'normal', 'hard', 'erect', 'nightmare'];
  var allDiffLabels:Array<String> = ['Easy', 'Normal', 'Hard', 'Erect', 'Nightmare'];
  var allDiffVars:Array<String> = ['default', 'default', 'default', 'erect', 'erect'];

  public function new()
  {
    super('MiMusicaPauseModule', 20);
  }

  function hasDifficulty(song:Dynamic, diffId:String, varId:String):Bool
  {
    if (song == null) return false;
    try
    {
      var ch = song.getDifficulty(diffId, varId);
      return ch != null;
    }
    catch (e:Dynamic)
    {
      return false;
    }
  }

  function getAvailableAllDiffs(song:Dynamic):Array<Dynamic>
  {
    var list:Array<Dynamic> = [];
    for (i in 0...allDiffIds.length)
    {
      if (hasDifficulty(song, allDiffIds[i], allDiffVars[i]))
      {
        list.push({
          idx: i + 1,
          id: allDiffIds[i],
          label: allDiffLabels[i],
          variation: allDiffVars[i]
        });
      }
    }
    return list;
  }

  function switchSongDifficulty(diffId:String, varId:String):Void
  {
    if (switching) return;
    if (PlayState.instance == null || PlayState.instance.currentSong == null) return;
    var song = PlayState.instance.currentSong;
    if (!hasDifficulty(song, diffId, varId)) return;

    switching = true;
    try
    {
      if (activePause != null)
      {
        try
        {
          if (activePause.pauseMusic != null) activePause.pauseMusic.stop();
        }
        catch (e:Dynamic) {}
      }
      var isPractice:Bool = false;
      var isBot:Bool = false;
      try { isPractice = PlayState.instance.isPracticeMode; } catch (e:Dynamic) {}
      try { isBot = PlayState.instance.isBotPlayMode; } catch (e:Dynamic) {}

      try { if (FlxG.sound.music != null) { FlxG.sound.music.volume = 0; FlxG.sound.music.stop(); } } catch (e:Dynamic) {}
      try
      {
        if (PlayState.instance.vocals != null) { PlayState.instance.vocals.volume = 0; PlayState.instance.vocals.stop(); }
        PlayState.instance.mayPauseGame = false;
        PlayState.instance.isInCountdown = false;
        PlayState.instance.startingSong = true;
      }
      catch (e:Dynamic) {}

      // Pass shouldStopMusic = false so FlxG.sound.music is NOT nulled mid-frame before PlayState.hx#1172!
      LoadingState.loadPlayState({
        targetSong: song,
        targetDifficulty: diffId,
        targetVariation: varId,
        practiceMode: isPractice,
        botPlayMode: isBot
      }, false);
    }
    catch (e:Dynamic)
    {
      switching = false;
    }
  }

  function openAllDifficultiesSubmenu(ps:Dynamic):Void
  {
    if (ps == null || PlayState.instance == null || PlayState.instance.currentSong == null) return;
    var avail = getAvailableAllDiffs(PlayState.instance.currentSong);
    if (avail.length < 2) return;

    var curDiff:String = PlayState.instance.currentDifficulty != null ? PlayState.instance.currentDifficulty.toLowerCase() : 'hard';
    var entries:Array<Dynamic> = [];
    for (d in avail)
    {
      var isCur:Bool = (d.id == curDiff);
      var lbl:String = isCur ? (d.label + ' (Actual)') : d.label;
      var dId:String = d.id;
      var vId:String = d.variation;
      entries.push({
        text: lbl,
        callback: function(state:Dynamic)
        {
          if (dId == curDiff)
          {
            restoreMainMenu(state);
          }
          else
          {
            switchSongDifficulty(dId, vId);
          }
        }
      });
    }
    entries.push({
      text: 'Back',
      callback: function(state:Dynamic)
      {
        restoreMainMenu(state);
      }
    });

    inAllDiffMenu = true;
    ps.currentMenuEntries = entries;
    ps.clearAndAddMenuEntries();
    ps.resetSelection();
    ps.changeSelection(0);
  }

  function restoreMainMenu(ps:Dynamic):Void
  {
    if (ps == null || savedMainEntries == null) return;
    inAllDiffMenu = false;
    var fresh:Array<Dynamic> = [];
    for (spec in savedMainEntries)
    {
      if (spec.filter != null)
        fresh.push({ text: spec.text, callback: spec.callback, filter: spec.filter });
      else
        fresh.push({ text: spec.text, callback: spec.callback });
    }
    ps.currentMenuEntries = fresh;
    ps.clearAndAddMenuEntries();
    ps.resetSelection();
    ps.changeSelection(0);
  }

  function buildQuickDiffBar(ps:Dynamic, avail:Array<Dynamic>):Void
  {
    diffBtnSpecs = [];
    try
    {
      var curDiff:String = PlayState.instance != null && PlayState.instance.currentDifficulty != null
        ? PlayState.instance.currentDifficulty.toLowerCase()
        : 'hard';

      var bw:Int = FlxG.width - 80;
      var bx:Float = 40;
      var by:Float = FlxG.height - 62;

      diffBarBg = new FunkinSprite(bx, by);
      diffBarBg.makeSolidColor(bw, 54, 0xFF0A0D16);
      diffBarBg.alpha = 0.88;
      diffBarBg.scrollFactor.set(0, 0);
      if (ps.cameras != null) diffBarBg.cameras = ps.cameras;
      ps.add(diffBarBg);

      var cnt:Int = avail.length;
      var gap:Float = 10;
      var btnW:Int = Std.int((bw - 24 - gap * (cnt - 1)) / cnt);
      var btnH:Int = 28;
      var btnY:Float = by + 5;
      var diffCols:Array<Int> = [0xFF22C55E, 0xFF38BDF8, 0xFFF43F5E, 0xFFEC4899, 0xFFA855F7];

      for (i in 0...cnt)
      {
        var d:Dynamic = avail[i];
        var isCur:Bool = (d.id == curDiff);
        var px:Float = bx + 12 + i * (btnW + gap);
        var dCol:Int = (d.idx - 1 >= 0 && d.idx - 1 < diffCols.length) ? diffCols[d.idx - 1] : 0xFF38BDF8;

        var pillBg = new FunkinSprite(px, btnY);
        pillBg.makeSolidColor(btnW, btnH, 0xFFFFFFFF);
        pillBg.color = isCur ? dCol : 0xFF1E293B;
        pillBg.alpha = isCur ? 0.94 : 0.86;
        pillBg.scrollFactor.set(0, 0);
        if (ps.cameras != null) pillBg.cameras = ps.cameras;
        ps.add(pillBg);

        var tag:String = '[' + d.idx + '] ' + d.label.toUpperCase();
        var pillTxt = new FlxText(px + 4, btnY + 6, btnW - 8, tag, 13);
        pillTxt.setFormat(Paths.font('vcr.ttf'), 13, isCur ? 0xFFFFFFFF : dCol, 'center', FlxTextBorderStyle.OUTLINE, 0xFF000000);
        pillTxt.borderSize = 1.4;
        pillTxt.scrollFactor.set(0, 0);
        if (ps.cameras != null) pillTxt.cameras = ps.cameras;
        ps.add(pillTxt);

        diffBtnSpecs.push({ bg: pillBg, id: d.id, variation: d.variation });
      }

      diffBarHint = new FlxText(bx + 10, by + 36, bw - 20, 'Toca cualquier dificultad (Android/Mouse) o pulsa 1-5 / F1-F5 en batalla', 11);
      diffBarHint.setFormat(Paths.font('vcr.ttf'), 11, 0xFFD0D8EC, 'center', FlxTextBorderStyle.OUTLINE, 0xFF000000);
      diffBarHint.borderSize = 1.1;
      diffBarHint.scrollFactor.set(0, 0);
      if (ps.cameras != null) diffBarHint.cameras = ps.cameras;
      ps.add(diffBarHint);
    }
    catch (e:Dynamic) {}
  }

  public override function onSubStateOpenEnd(event:SubStateScriptEvent):Void
  {
    super.onSubStateOpenEnd(event);
    switching = false;
    if (event == null || event.targetState == null) return;
    if (!Std.isOfType(event.targetState, PauseSubState)) return;
    if (PlayState.instance == null || PlayState.instance.currentSong == null) return;

    var avail = getAvailableAllDiffs(PlayState.instance.currentSong);
    if (avail.length < 2) return;

    var ps:Dynamic = event.targetState;
    activePause = cast event.targetState;
    inAllDiffMenu = false;

    try
    {
      if (ps.currentMenuEntries != null)
      {
        var specs:Array<Dynamic> = [];
        var foundChangeDiff:Bool = false;
        for (entry in ps.currentMenuEntries)
        {
          if (entry == null) continue;
          if (entry.text == 'Change Difficulty')
          {
            foundChangeDiff = true;
            // Mutate callback IN-PLACE so entry.sprite stays 100% intact (fixes PauseSubState.hx#820 crash!)
            entry.callback = function(state:Dynamic)
            {
              openAllDifficultiesSubmenu(state);
            };
            specs.push({ text: entry.text, callback: entry.callback, filter: entry.filter });
          }
          else
          {
            specs.push({ text: entry.text, callback: entry.callback, filter: entry.filter });
          }
        }
        // If playing Erect/Nightmare where vanilla PauseSubState hides Change Difficulty, inject & rebuild sprites!
        if (!foundChangeDiff && specs.length >= 2)
        {
          var cdSpec:Dynamic = {
            text: 'Change Difficulty',
            callback: function(state:Dynamic)
            {
              openAllDifficultiesSubmenu(state);
            },
            filter: null
          };
          specs.insert(2, cdSpec);
          var rebuilt:Array<Dynamic> = [];
          for (sp in specs)
          {
            if (sp.filter != null)
              rebuilt.push({ text: sp.text, callback: sp.callback, filter: sp.filter });
            else
              rebuilt.push({ text: sp.text, callback: sp.callback });
          }
          ps.currentMenuEntries = rebuilt;
          ps.clearAndAddMenuEntries();
          ps.resetSelection();
          ps.changeSelection(0);
        }
        savedMainEntries = specs;
      }

      buildQuickDiffBar(ps, avail);
    }
    catch (e:Dynamic) {}
  }

  public override function onSubStateCloseEnd(event:SubStateScriptEvent):Void
  {
    super.onSubStateCloseEnd(event);
    activePause = null;
    savedMainEntries = null;
    inAllDiffMenu = false;
    diffBarBg = null;
    diffBarText = null;
    diffBarHint = null;
    diffBtnSpecs = [];
  }

  public override function onStateChangeEnd(event:StateChangeScriptEvent):Void
  {
    super.onStateChangeEnd(event);
    switching = false;
    activePause = null;
    savedMainEntries = null;
    inAllDiffMenu = false;
  }

  public override function onUpdate(event:UpdateScriptEvent):Void
  {
    super.onUpdate(event);
    if (switching) return;
    if (PlayState.instance == null || PlayState.instance.currentSong == null) return;

    // 1) Instant Touch/Mouse tap OR 1-5 number keys while Pause Menu is open
    if (activePause != null && FlxG.state != null && FlxG.state.subState == activePause)
    {
      if (FlxG.mouse.justPressed && diffBtnSpecs.length > 0)
      {
        var pCam:Dynamic = (activePause.cameras != null && activePause.cameras.length > 0) ? activePause.cameras[0] : FlxG.camera;
        var mp:Dynamic = null;
        try { mp = FlxG.mouse.getScreenPosition(pCam); } catch (e:Dynamic) { mp = null; }
        var px:Float = mp != null ? mp.x : FlxG.mouse.screenX;
        var py:Float = mp != null ? mp.y : FlxG.mouse.screenY;
        var curDTap:String = PlayState.instance.currentDifficulty != null ? PlayState.instance.currentDifficulty.toLowerCase() : '';
        for (spec in diffBtnSpecs)
        {
          var b:Dynamic = spec.bg;
          if (b != null && b.exists && px >= b.x && px <= (b.x + b.width) && py >= b.y && py <= (b.y + b.height))
          {
            if (spec.id != curDTap && hasDifficulty(PlayState.instance.currentSong, spec.id, spec.variation))
            {
              switchSongDifficulty(spec.id, spec.variation);
            }
            return;
          }
        }
      }

      var k:Int = -1;
      if (FlxG.keys.justPressed.ONE) k = 0;
      else if (FlxG.keys.justPressed.TWO) k = 1;
      else if (FlxG.keys.justPressed.THREE) k = 2;
      else if (FlxG.keys.justPressed.FOUR) k = 3;
      else if (FlxG.keys.justPressed.FIVE) k = 4;

      if (k >= 0 && k < allDiffIds.length)
      {
        var dId:String = allDiffIds[k];
        var vId:String = allDiffVars[k];
        var curDiff:String = PlayState.instance.currentDifficulty != null ? PlayState.instance.currentDifficulty.toLowerCase() : '';
        if (dId != curDiff && hasDifficulty(PlayState.instance.currentSong, dId, vId))
        {
          switchSongDifficulty(dId, vId);
        }
      }
      return;
    }

    // 2) Instant F1-F5 hotkeys even mid-battle (without needing to exit to Freeplay!)
    if (FlxG.state == PlayState.instance && FlxG.state.subState == null)
    {
      var fk:Int = -1;
      if (FlxG.keys.justPressed.F1) fk = 0;
      else if (FlxG.keys.justPressed.F2) fk = 1;
      else if (FlxG.keys.justPressed.F3) fk = 2;
      else if (FlxG.keys.justPressed.F4) fk = 3;
      else if (FlxG.keys.justPressed.F5) fk = 4;

      if (fk >= 0 && fk < allDiffIds.length)
      {
        var dId2:String = allDiffIds[fk];
        var vId2:String = allDiffVars[fk];
        var curDiff2:String = PlayState.instance.currentDifficulty != null ? PlayState.instance.currentDifficulty.toLowerCase() : '';
        if (dId2 != curDiff2 && hasDifficulty(PlayState.instance.currentSong, dId2, vId2))
        {
          switchSongDifficulty(dId2, vId2);
        }
      }
    }
  }
}
"""
    with open(hxc_path, "w", encoding="utf-8") as f:
        f.write(code)
    return hxc_path


def generate_song_album_assets(
    song_id: str,
    title: str,
    artist: str,
    banner_cfg: dict = None,
    src_audio_path: str = None,
    thumb_url: str = None,
    source_url: str = None,
    fetch_yt_thumb: bool = True,
    preview_start_ms: int = None,
    preview_end_ms: int = None,
) -> dict:
    """
    Build all custom FNF v0.8.6 album banner assets for `song_id` + register dynamic Freeplay colors.
    Automatically pulls YouTube thumbnail (from URL or smart yt-dlp search) or embedded MP3 cover art,
    falling back to a vivid song-titled cover in the song's representative color palette!
    """
    cfg = dict(banner_cfg or {})
    album_id = f"mm-{song_id}"
    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    os.makedirs(proj_dir, exist_ok=True)

    custom_src = os.path.join(proj_dir, "banner_source.png")
    if not os.path.isfile(custom_src):
        got = False
        if thumb_url:
            got = download_thumbnail_image(thumb_url, custom_src)
        if not got and src_audio_path:
            got = extract_embedded_cover(src_audio_path, custom_src)
        if not got and fetch_yt_thumb:
            got = fetch_youtube_thumbnail_auto(title, artist, custom_src, source_url=source_url or "")

    has_img = os.path.isfile(custom_src)

    # Extract palette automatically from artwork unless user explicitly locked manual colors
    auto_pal = (
        extract_palette_from_image(Image.open(custom_src), fallback_id=song_id)
        if has_img
        else default_palette_for_song(song_id)
    )
    pal = {
        "primary": cfg.get("primaryColor") if cfg.get("customColors") else auto_pal["primary"],
        "secondary": cfg.get("secondaryColor") if cfg.get("customColors") else auto_pal["secondary"],
        "bgDark": cfg.get("bgColor") if cfg.get("customColors") else auto_pal["bgDark"],
    }
    # Ensure valid hex strings
    pal["primary"] = _rgb_to_hex(_hex_to_rgb(pal["primary"]))
    pal["secondary"] = _rgb_to_hex(_hex_to_rgb(pal["secondary"]))
    pal["bgDark"] = _rgb_to_hex(_hex_to_rgb(pal["bgDark"]))

    banner_title = str(cfg.get("title") or title or song_id).strip()
    banner_sub = str(cfg.get("subtitle") or artist or "MI MÚSICA").strip()

    album_roll_dir = os.path.join(MOD_DIR, "images", "freeplay", "albumRoll")
    albums_data_dir = os.path.join(MOD_DIR, "data", "ui", "freeplay", "albums")
    os.makedirs(album_roll_dir, exist_ok=True)
    os.makedirs(albums_data_dir, exist_ok=True)

    cover_png = os.path.join(album_roll_dir, f"{album_id}.png")
    text_png = os.path.join(album_roll_dir, f"{album_id}-text.png")
    text_xml = os.path.join(album_roll_dir, f"{album_id}-text.xml")
    album_json = os.path.join(albums_data_dir, f"{album_id}.json")

    cover_img = _render_album_cover_262(custom_src if has_img else None, banner_title, artist, pal)
    cover_img.save(cover_png, "PNG")
    # Save studio preview copy too
    cover_img.save(os.path.join(proj_dir, "banner_preview.png"), "PNG")

    _render_album_title_sparrow(banner_title, banner_sub, pal, text_png, text_xml)

    album_meta = {
        "version": "1.0.0",
        "name": banner_title,
        "artists": [artist or "Mi Música"],
        "albumArtAsset": f"freeplay/albumRoll/{album_id}",
        "albumTitleAsset": f"freeplay/albumRoll/{album_id}-text",
        "albumTitleOffsets": [8, 0],
    }
    with open(album_json, "w", encoding="utf-8") as f:
        json.dump(album_meta, f, indent=2, ensure_ascii=False)

    register_freeplay_theme(
        song_id,
        banner_title,
        artist or "Mi Música",
        album_id,
        pal,
        preview_start_ms=preview_start_ms,
        preview_end_ms=preview_end_ms,
    )
    ensure_polymod_icon()
    ensure_freeplay_theme_module()
    ensure_pause_difficulty_module()
    try:
        from .playlist_manager import ensure_playlist_module
        ensure_playlist_module()
    except Exception:
        pass
    ensure_tv_bezel_asset()

    return {
        "albumId": album_id,
        "title": banner_title,
        "subtitle": banner_sub,
        "primaryColor": pal["primary"],
        "secondaryColor": pal["secondary"],
        "bgColor": pal["bgDark"],
        "customColors": bool(cfg.get("customColors", False)),
        "hasCustomImage": has_img,
    }
