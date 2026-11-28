"""
FNF MiMusica Studio v5 — YouTube / Media URL Audio Importer
Downloads high-quality audio from YouTube, YouTube Music, SoundCloud, etc. via yt-dlp + FFmpeg
directly into `Mi Musica/` so it integrates automatically with the 5-difficulty AI pipeline!
"""
import ipaddress
import os
import re
from urllib.parse import urlparse

from .config import MI_MUSICA_DIR

MAX_DURATION_SEC = 15 * 60  # 15 minutes guard so Demucs never stalls on multi-hour streams

_NOISE_RE = re.compile(
    r"\s*[\(\[\|]\s*(?:"
    r"official\s+(?:music\s+)?video|official\s+audio|official\s+lyric(?:s)?(?:\s+video)?|"
    r"video\s+oficial|audio\s+oficial|letra|lyrics?|sub\.?\s*espa[nñ]ol|"
    r"hd|hq|4k(?:\s+remaster(?:ed)?)?|remaster(?:ed)?|visualizer|mv|m/v|"
    r"full\s+song|topic|audio\s+only"
    r")[^\)\]]*[\)\]]?",
    re.IGNORECASE,
)


def _require_ytdlp():
    try:
        import yt_dlp  # type: ignore
        return yt_dlp
    except ImportError as exc:
        raise RuntimeError(
            "Falta la librería 'yt-dlp' para descargar desde YouTube. "
            "Ejecuta Instalar_FNF_Studio.bat o instala 'yt-dlp' en el entorno Python."
        ) from exc


def validate_media_url(url: str) -> str:
    u = str(url or "").strip()
    if not u:
        raise ValueError("Pega una URL válida (por ejemplo de YouTube o SoundCloud).")
    if not re.match(r"^https?://", u, re.IGNORECASE):
        u = "https://" + u
    parsed = urlparse(u)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        raise ValueError("URL inválida. Usa un enlace completo como https://www.youtube.com/watch?v=...")
    host = (parsed.hostname or "").lower()
    if host in ("localhost", "127.0.0.1", "0.0.0.0", "::1"):
        raise ValueError("No se permiten direcciones locales.")
    try:
        ip = ipaddress.ip_address(host)
        if ip.is_private or ip.is_loopback or ip.is_link_local:
            raise ValueError("No se permiten direcciones IP privadas o locales.")
    except ValueError as exc:
        # Non-IP domain name (normal case like youtube.com / youtu.be)
        if "privadas" in str(exc) or "locales" in str(exc):
            raise
    if "." not in host:
        raise ValueError("El enlace no parece tener un dominio válido (ej. youtube.com / youtu.be).")
    return u


def clean_media_metadata(raw_title: str, raw_artist: str = "", uploader: str = ""):
    """Turn noisy YouTube titles into crisp FNF song titles & artist credits."""
    title = str(raw_title or "").strip()
    artist = str(raw_artist or "").strip()
    up = str(uploader or "").strip()
    if up.lower().endswith(" - topic"):
        up = up[:-8].strip()

    # Strip trailing pipes like "| Official Video"
    title = re.sub(r"\s*\|\s*(?:official|video\s+oficial|letra|lyrics).*$", "", title, flags=re.IGNORECASE).strip()
    title = _NOISE_RE.sub("", title).strip()
    title = re.sub(r"\s{2,}", " ", title).strip(" -|")

    # Split "Artist - Track Title" OR "Track Title - Artist" smartly using uploader hint!
    if " - " in title and (not artist or artist.lower() == up.lower()):
        left, right = title.split(" - ", 1)
        ls, rs = left.strip(), right.strip()
        if 1 <= len(ls) <= 50 and len(rs) >= 2:
            up_key = re.sub(r"[^a-z0-9]", "", up.lower())
            l_key = re.sub(r"[^a-z0-9]", "", ls.lower())
            r_key = re.sub(r"[^a-z0-9]", "", rs.lower())
            if up_key and (up_key in r_key or r_key in up_key) and not (up_key in l_key):
                title = ls
                artist = re.sub(r"\s*\([^)]*\)\s*$", "", rs).strip() or up
            else:
                artist = ls
                title = rs

    if not artist:
        artist = up or "Mi Música"
    if not title:
        title = "Canción de YouTube"
    return title, artist


def _safe_filename(name: str) -> str:
    clean = re.sub(r'[<>:"/\\|?*\x00-\x1f]+', "", str(name or "cancion")).strip()
    clean = re.sub(r"\s{2,}", " ", clean)
    return (clean[:80].strip(" .") or "cancion_youtube")


def probe_media_url(url: str) -> dict:
    """Fast metadata-only lookup (no download) to preview title, artist, duration & thumbnail."""
    yt_dlp = _require_ytdlp()
    clean_url = validate_media_url(url)

    opts = {
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 15,
        "extract_flat": False,
    }
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(clean_url, download=False)
    except Exception as exc:
        raise RuntimeError(f"No se pudo leer el enlace: {exc}") from exc

    if not info:
        raise RuntimeError("No se encontró audio en ese enlace.")
    if info.get("is_live"):
        raise ValueError("No se pueden importar transmisiones en vivo (Live). Usa un video o canción normal.")

    dur = float(info.get("duration") or 0)
    if dur > MAX_DURATION_SEC:
        mins = int(dur // 60)
        raise ValueError(f"El video dura {mins} minutos (máximo permitido: 15 min para mantener el análisis rápido).")

    title, artist = clean_media_metadata(
        info.get("track") or info.get("title") or "",
        info.get("artist") or info.get("creator") or "",
        info.get("uploader") or info.get("channel") or "",
    )
    return {
        "url": clean_url,
        "title": title,
        "artist": artist,
        "duration": round(dur, 1),
        "thumbnail": info.get("thumbnail") or "",
        "extractor": info.get("extractor_key") or "Web",
    }


def download_audio_from_url(url: str, preferred_title: str = None, progress_cb=None):
    """
    Download best audio from URL directly into `Mi Musica/<title>.mp3` via yt-dlp + FFmpeg.
    Returns `(mp3_path, detected_title, detected_artist)`.
    """
    yt_dlp = _require_ytdlp()
    clean_url = validate_media_url(url)
    os.makedirs(MI_MUSICA_DIR, exist_ok=True)

    if progress_cb:
        progress_cb(2, "Conectando con el enlace y verificando audio...")

    meta = probe_media_url(clean_url)
    final_title = (preferred_title or "").strip() or meta["title"]
    final_artist = meta["artist"]

    base_name = _safe_filename(final_title)
    out_mp3 = os.path.join(MI_MUSICA_DIR, f"{base_name}.mp3")
    # Avoid colliding with an unrelated existing file if desired, or cleanly overwrite same song
    out_tmpl = os.path.join(MI_MUSICA_DIR, f"{base_name}.%(ext)s")

    def _hook(d):
        if not progress_cb:
            return
        st = d.get("status")
        if st == "downloading":
            tot = d.get("total_bytes") or d.get("total_bytes_estimate") or 0
            done = d.get("downloaded_bytes") or 0
            if tot > 0:
                frac = min(1.0, done / float(tot))
                pct = 4 + int(frac * 10)
                progress_cb(pct, f"Descargando audio ({int(frac * 100)}%)...")
            else:
                progress_cb(8, "Descargando audio desde el enlace...")
        elif st == "finished":
            progress_cb(15, "Convirtiendo audio descargado a MP3 de alta calidad...")

    opts = {
        "format": "bestaudio/best",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": True,
        "outtmpl": out_tmpl,
        "socket_timeout": 20,
        "retries": 3,
        "progress_hooks": [_hook],
        "postprocessors": [
            {
                "key": "FFmpegExtractAudio",
                "preferredcodec": "mp3",
                "preferredquality": "192",
            }
        ],
    }

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([clean_url])
    except Exception as exc:
        raise RuntimeError(f"Error descargando el audio: {exc}") from exc

    if not os.path.isfile(out_mp3):
        # Fallback: look for any audio file created with base_name
        for ext in (".mp3", ".m4a", ".opus", ".ogg", ".wav", ".webm"):
            cand = os.path.join(MI_MUSICA_DIR, f"{base_name}{ext}")
            if os.path.isfile(cand):
                out_mp3 = cand
                break

    if not os.path.isfile(out_mp3):
        raise RuntimeError("La descarga terminó pero no se generó el archivo de audio esperado.")

    if progress_cb:
        progress_cb(17, f"Audio guardado en Mi Musica/{os.path.basename(out_mp3)}")

    return out_mp3, final_title, final_artist
