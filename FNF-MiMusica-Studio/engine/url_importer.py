"""
FNF MiMusica Studio v5 — YouTube / Media URL Audio Importer
Downloads high-quality audio from YouTube, YouTube Music, SoundCloud, etc. via yt-dlp + FFmpeg
directly into `Mi Musica/` so it integrates automatically with the 5-difficulty AI pipeline!
"""
import ipaddress
import os
import re
import subprocess
import tempfile
from urllib.parse import urlparse

from .config import MI_MUSICA_DIR, MOD_DIR, PROJECTS_DIR, STUDIO_DIR, IS_CLOUD_MODE, clean_fnf_display_title

MAX_DURATION_SEC = 15 * 60  # 15 minutes guard so Demucs never stalls on multi-hour streams
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")


def _clean_ytdlp_error(exc: Exception, context: str = "audio") -> str:
    msg = _ANSI_RE.sub("", str(exc or "")).strip()
    low = msg.lower()
    is_bot_block = any(
        tok in low
        for tok in (
            "sign in to confirm",
            "not a bot",
            "cookies-from-browser",
            "confirm your age",
            "login required",
            "authentication",
            "use --cookies",
            "http error 403",
        )
    )
    if is_bot_block:
        if context == "video":
            return (
                "YouTube bloqueó este video por filtro anti-bot porque no detectó una cuenta iniciada. "
                "💡 Solución: inicia sesión en YouTube en tu navegador y vuelve a intentar, o usa el botón "
                "'Subir MP4 local' justo debajo (100% directo y sin bloqueos)."
            )
        if IS_CLOUD_MODE:
            return (
                "YouTube activó su filtro anti-bot porque el navegador del servidor no tiene una cuenta de YouTube iniciada. "
                "💡 No te preocupes — solución rápida: descarga el MP3 en tu celular y súbelo con 'Subir audio local', "
                "o prueba con otro enlace de YouTube de la misma canción."
            )
        return (
            "YouTube bloqueó la descarga por filtro anti-bot porque necesitas tener una cuenta iniciada en tu navegador. "
            "💡 Solución rápida: inicia sesión con tu cuenta de Google/YouTube en Chrome, Edge o Firefox y vuelve a intentarlo, "
            "o sube la canción en MP3/WAV desde 'Subir audio local' (100% directo). "
            "(También puedes guardar tu cookies.txt oficial en FNF-MiMusica-Studio/cookies.txt)."
        )
    return msg


def _apply_user_cookies_opt(opts: dict) -> dict:
    """Attach user-supplied FNF-MiMusica-Studio/cookies.txt via official yt-dlp cookiefile option if present."""
    ck = os.path.join(STUDIO_DIR, "cookies.txt")
    if os.path.isfile(ck) and os.path.getsize(ck) > 16:
        opts["cookiefile"] = ck
    return opts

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


def _probe_youtube_oembed(clean_url: str) -> dict | None:
    """Fast (<0.5s) official YouTube oEmbed fallback when Colab datacenter IP is slow or rate-limited."""
    host = (urlparse(clean_url).hostname or "").lower()
    if not any(h in host for h in ("youtube.com", "youtu.be", "music.youtube.com")):
        return None
    try:
        import json as _json
        import urllib.parse as _up
        import urllib.request as _ur
        api = f"https://www.youtube.com/oembed?url={_up.quote(clean_url, safe='')}&format=json"
        req = _ur.Request(api, headers={"User-Agent": "FNF-MiMusica-Studio/8.2"})
        with _ur.urlopen(req, timeout=6) as resp:
            data = _json.loads(resp.read().decode("utf-8", errors="replace"))
        raw_title = str(data.get("title") or "").strip()
        author = str(data.get("author_name") or "").strip()
        thumb = str(data.get("thumbnail_url") or "").strip()
        if not raw_title:
            return None
        title, artist = clean_media_metadata(raw_title, "", author)
        return {
            "url": clean_url,
            "title": title,
            "artist": artist,
            "duration": 0.0,
            "thumbnail": thumb,
            "extractor": "YouTube",
        }
    except Exception:
        return None


def probe_media_url(url: str) -> dict:
    """Fast metadata-only lookup (no download) to preview title, artist, duration & thumbnail."""
    yt_dlp = _require_ytdlp()
    clean_url = validate_media_url(url)

    opts = _apply_user_cookies_opt({
        "quiet": True,
        "no_warnings": True,
        "noplaylist": True,
        "skip_download": True,
        "socket_timeout": 8,
        "retries": 1,
        "extractor_retries": 1,
        "extract_flat": False,
    })
    info = None
    last_exc = None
    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            info = ydl.extract_info(clean_url, download=False)
    except Exception as exc:
        last_exc = exc

    if not info:
        # Fast fallback to YouTube oEmbed so Detectar works cleanly even if Colab IP gets challenged!
        oembed = _probe_youtube_oembed(clean_url)
        if oembed:
            return oembed
        if last_exc is not None:
            raise RuntimeError(f"No se pudo leer el enlace: {_clean_ytdlp_error(last_exc, context='audio')}") from last_exc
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

    opts = _apply_user_cookies_opt({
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
    })

    try:
        with yt_dlp.YoutubeDL(opts) as ydl:
            ydl.download([clean_url])
    except Exception as exc:
        raise RuntimeError(f"Error descargando el audio: {_clean_ytdlp_error(exc, context='audio')}") from exc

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

    return out_mp3, final_title, final_artist, meta


def transcode_video_for_tvhead(
    src_video: str,
    song_id: str,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    progress_cb=None,
) -> str:
    """
    Encode a lightweight, 100% silent (-an) 480x270 30fps H.264 MP4 trimmed cleanly to
    [trim_start, trim_end] so FlxVideoSprite renders inside TV-Head Dad at ~1% CPU with
    ZERO audio conflict and exact frame sync to Inst.ogg!
    """
    if not src_video or not os.path.isfile(src_video):
        raise FileNotFoundError(f"Video no encontrado: {src_video}")

    videos_dir = os.path.join(MOD_DIR, "videos", "videos")
    os.makedirs(videos_dir, exist_ok=True)
    dst_mp4 = os.path.join(videos_dir, f"mm-{song_id}.mp4")

    if progress_cb:
        progress_cb(88, "Preparando video 480p silencioso para TV-Head Rival...")

    cmd = ["ffmpeg", "-y", "-v", "error"]
    t0 = max(0.0, float(trim_start or 0.0))
    t1 = float(trim_end or 0.0)
    if t0 > 0.02:
        cmd.extend(["-ss", f"{t0:.3f}"])
    cmd.extend(["-i", src_video])
    if t1 > t0 + 1.0:
        cmd.extend(["-t", f"{(t1 - t0):.3f}"])
    cmd.extend([
        "-an",
        "-vf", "scale=480:270:force_original_aspect_ratio=decrease,pad=480:270:(ow-iw)/2:(oh-ih)/2:black",
        "-r", "30",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "26",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        dst_mp4,
    ])
    subprocess.run(cmd, check=True, timeout=180)
    if not os.path.isfile(dst_mp4) or os.path.getsize(dst_mp4) < 1024:
        raise RuntimeError("FFmpeg no pudo generar el MP4 para TV-Head.")
    return dst_mp4


def download_video_for_tvhead(
    url: str,
    song_id: str,
    trim_start: float = 0.0,
    trim_end: float = 0.0,
    progress_cb=None,
) -> str:
    """
    Download lightweight 480p video from YouTube/URL, keep a cached raw copy in projects/<sid>/source_video.mp4
    (so later trim edits stay instant!), and encode the silent synced mods/MiMusica/videos/mm-<sid>.mp4!
    """
    yt_dlp = _require_ytdlp()
    clean_url = validate_media_url(url)
    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    os.makedirs(proj_dir, exist_ok=True)
    raw_cache = os.path.join(proj_dir, "source_video.mp4")

    if progress_cb:
        progress_cb(82, "Descargando video de YouTube para pantalla TV-Head Rival...")

    tmp_dir = tempfile.mkdtemp(prefix="fnf_tv_")
    out_tmpl = os.path.join(tmp_dir, "vid.%(ext)s")
    opts = _apply_user_cookies_opt({
        "format": "bestvideo[height<=480][ext=mp4]/best[height<=480][ext=mp4]/bestvideo[height<=480]/best[height<=480]/worst",
        "noplaylist": True,
        "quiet": True,
        "no_warnings": True,
        "overwrites": True,
        "outtmpl": out_tmpl,
        "socket_timeout": 25,
        "retries": 3,
    })
    try:
        try:
            with yt_dlp.YoutubeDL(opts) as ydl:
                ydl.download([clean_url])
        except Exception as exc:
            raise RuntimeError(_clean_ytdlp_error(exc, context="video")) from exc
        downloaded = None
        for fn in os.listdir(tmp_dir):
            fp = os.path.join(tmp_dir, fn)
            if os.path.isfile(fp) and os.path.getsize(fp) > 4096:
                downloaded = fp
                break
        if not downloaded:
            raise RuntimeError("No se encontró flujo de video descargable en este enlace.")
        # Keep trimmed-ready raw source in project folder
        import shutil
        shutil.copyfile(downloaded, raw_cache)
        return transcode_video_for_tvhead(raw_cache, song_id, trim_start=trim_start, trim_end=trim_end, progress_cb=progress_cb)
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)
