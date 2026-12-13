"""
Android Mod Pack ZIP Exporter for Friday Night Funkin' v0.8.6 Mobile (Android).

Packages `mods/MiMusica/` into a clean, self-contained `MiMusica-Android.zip` ready to
unzip directly into FNF Mobile's `mods/` folder, including:
- All touch-enabled in-game modules (Playlists, Quick Difficulty Pause, Freeplay Themes)
- Selected song(s) or the entire mod pack (charts, metadata, OGG stems, album art, lyrics)
- Optional lightweight 360p mobile-optimized TV-Head videos for smooth mobile RAM usage
- Clear Spanish & English install instructions (`LEEME_ANDROID.txt`)
"""

import json
import os
import subprocess
import tempfile
import zipfile

from .config import MOD_DIR, PROJECTS_DIR
from .banner_gen import ensure_freeplay_theme_module, ensure_pause_difficulty_module
from .exporter import ensure_polymod_meta
from .playlist_manager import ensure_playlist_module


LEEME_ANDROID = """================================================================
  FNF MiMusica Studio v7.1 — Instalacion en Android (FNF Mobile)
================================================================

COMPATIBLE CON: Friday Night Funkin' v0.8.6 (V-Slice / Polymod 0.8.0)

PASOS EN TU CELULAR ANDROID (1 minuto):
1. Abre la app "ZArchiver" (gratis en Play Store) o tu Gestor de Archivos.
2. Busca este archivo `MiMusica-Android.zip` en tu carpeta `Descargas` (Downloads).
3. Extrae la carpeta `MiMusica` completa dentro de la carpeta `mods` de tu FNF Mobile:
   - Ruta habitual en FNF Mobile oficial / V-Slice Android:
     `Android/data/me.funkin.fnf/files/mods/MiMusica/`
     (En algunos ports de Android puede estar en `Documents/Funkin/mods/MiMusica/`
      o en la carpeta `mods/` del propio juego).
4. Abre Friday Night Funkin' en tu celular -> entra a **Freeplay** ->
   veras tus canciones con su portada, colores y dificultades Easy -> Nightmare!

CONTROLES TACTILES INCLUIDOS EN EL MOD:
- En Freeplay (abajo a la derecha):
  * Toca `PLAYLISTS` -> abre tus sesiones continuas tipo Spotify (toca `> JUGAR`,
    `DIFF`, `SHF`, `LOOP`, `^ / v` o `X CERRAR`).
  * Toca `+COLA` -> agrega o quita la cancion seleccionada a tu Cola Rapida.
- Durante la batalla (arriba a la izquierda, en modo Playlist):
  * Toca `SIG >` para saltar a la siguiente cancion al instante.
  * Toca `X` para detener la playlist al terminar la cancion actual.
- En Pausa (abajo):
  * Toca directamente `EASY`, `NORMAL`, `HARD`, `ERECT` o `NIGHTMARE` para cambiar
    de dificultad sin salir a Freeplay.

CONSEJO: Si agregas canciones nuevas mas tarde, solo descarga el nuevo ZIP
y vuelve a extraerlo reemplazando los archivos en `mods/MiMusica/`.

Proyecto Open-Source: https://github.com/Leonardo251207/fnf-mimusica
"""


def _ensure_mobile_tv_video(src_mp4: str, song_id: str) -> str:
    """Create a lightweight 480x270 24fps H.264 mobile-friendly TV-Head video (cached)."""
    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    os.makedirs(proj_dir, exist_ok=True)
    dst_mp4 = os.path.join(proj_dir, "tv_mobile_360p.mp4")
    if os.path.isfile(dst_mp4) and os.path.getmtime(dst_mp4) >= os.path.getmtime(src_mp4):
        return dst_mp4
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", src_mp4,
                "-vf", "scale=480:270:force_original_aspect_ratio=decrease,pad=480:270:(ow-iw)/2:(oh-ih)/2",
                "-r", "24",
                "-an",
                "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0",
                "-preset", "fast", "-crf", "26", "-pix_fmt", "yuv420p",
                "-movflags", "+faststart",
                dst_mp4,
            ],
            check=True,
            timeout=120,
        )
        if os.path.isfile(dst_mp4) and os.path.getsize(dst_mp4) > 2048:
            return dst_mp4
    except Exception:
        pass
    return src_mp4


def build_android_mod_zip(
    song_id: str = None,
    include_videos: bool = True,
    lite_video: bool = True,
) -> tuple[str, str, dict]:
    """
    Build a ready-to-install Android ZIP containing `MiMusica/` + `LEEME_ANDROID.txt`.
    Returns `(zip_path, download_filename, stats_dict)`.
    """
    os.makedirs(MOD_DIR, exist_ok=True)
    # Guarantee latest touch-enabled in-game modules & polymod metadata exist before packing!
    ensure_polymod_meta()
    ensure_freeplay_theme_module()
    ensure_pause_difficulty_module()
    ensure_playlist_module()

    song_filter = str(song_id or "").strip() or None
    songs_data_root = os.path.join(MOD_DIR, "data", "songs")
    available_ids = []
    if os.path.isdir(songs_data_root):
        available_ids = sorted(
            d for d in os.listdir(songs_data_root)
            if os.path.isdir(os.path.join(songs_data_root, d))
        )

    if song_filter:
        if song_filter not in available_ids:
            raise FileNotFoundError(f"La canción '{song_filter}' aún no está guardada en el mod.")
        selected_ids = [song_filter]
        dl_name = f"MiMusica-{song_filter}-Android.zip"
    else:
        selected_ids = available_ids
        dl_name = "MiMusica-Android.zip"

    if not selected_ids:
        raise ValueError("Aún no hay canciones guardadas en el mod. Crea o guarda al menos una canción primero.")

    tmp_fd, zip_path = tempfile.mkstemp(prefix="mimusica_android_", suffix=".zip")
    os.close(tmp_fd)

    files_added = 0
    videos_added = 0

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("LEEME_ANDROID.txt", LEEME_ANDROID.encode("utf-8"))

        # 1) Root polymod metadata & icon
        for root_file in ("_polymod_meta.json", "_polymod_icon.png"):
            p = os.path.join(MOD_DIR, root_file)
            if os.path.isfile(p):
                zf.write(p, f"MiMusica/{root_file}")
                files_added += 1

        # 2) All 3 Touch-enabled in-game modules
        mod_scripts_dir = os.path.join(MOD_DIR, "scripts", "modules")
        if os.path.isdir(mod_scripts_dir):
            for fn in sorted(os.listdir(mod_scripts_dir)):
                if fn.endswith(".hxc") and not fn.startswith("_Temp"):
                    zf.write(os.path.join(mod_scripts_dir, fn), f"MiMusica/scripts/modules/{fn}")
                    files_added += 1

        # 3) Level json (filtered if single song export!)
        lvl_path = os.path.join(MOD_DIR, "data", "levels", "mimusica.json")
        if song_filter:
            lvl_obj = {
                "version": "1.0.0",
                "name": "Mi Musica",
                "titleAsset": "storymenu/titles/week1",
                "props": [],
                "background": "#1E1B4B",
                "songs": [song_filter],
                "visible": False,
            }
            if os.path.isfile(lvl_path):
                try:
                    existing_lvl = json.load(open(lvl_path, "r", encoding="utf-8"))
                    existing_lvl["songs"] = [song_filter]
                    lvl_obj = existing_lvl
                except Exception:
                    pass
            zf.writestr(
                "MiMusica/data/levels/mimusica.json",
                json.dumps(lvl_obj, indent=2, ensure_ascii=False).encode("utf-8"),
            )
            files_added += 1
        elif os.path.isfile(lvl_path):
            zf.write(lvl_path, "MiMusica/data/levels/mimusica.json")
            files_added += 1

        # 4) Global playlists & Freeplay themes
        for rel_data in (
            os.path.join("data", "playlists.json"),
            os.path.join("data", "ui", "freeplay", "mimusica_themes.json"),
        ):
            p = os.path.join(MOD_DIR, rel_data)
            if os.path.isfile(p):
                zf.write(p, "MiMusica/" + rel_data.replace("\\", "/"))
                files_added += 1

        # 5) Per-song data, audio stems, scripts, albums, banners, and optional mobile TV-Head video
        for sid in selected_ids:
            # data/songs/<sid>/*
            sd = os.path.join(MOD_DIR, "data", "songs", sid)
            if os.path.isdir(sd):
                for fn in sorted(os.listdir(sd)):
                    fp = os.path.join(sd, fn)
                    if os.path.isfile(fp):
                        zf.write(fp, f"MiMusica/data/songs/{sid}/{fn}")
                        files_added += 1

            # songs/<sid>/*.ogg
            ad = os.path.join(MOD_DIR, "songs", sid)
            if os.path.isdir(ad):
                for fn in sorted(os.listdir(ad)):
                    fp = os.path.join(ad, fn)
                    if os.path.isfile(fp):
                        # OGG is already compressed — store cleanly
                        zf.write(fp, f"MiMusica/songs/{sid}/{fn}", compress_type=zipfile.ZIP_STORED)
                        files_added += 1

            # scripts/songs/<sid>.hxc
            sh = os.path.join(MOD_DIR, "scripts", "songs", f"{sid}.hxc")
            if os.path.isfile(sh):
                zf.write(sh, f"MiMusica/scripts/songs/{sid}.hxc")
                files_added += 1

            # Custom album json + cover art + title art + banner
            for rel_asset in (
                os.path.join("data", "ui", "freeplay", "albums", f"mm-{sid}.json"),
                os.path.join("images", "freeplay", "albumRoll", f"mm-{sid}.png"),
                os.path.join("images", "freeplay", "albumRoll", f"mm-{sid}-text.png"),
                os.path.join("images", "mimusica", f"{sid}-banner.png"),
            ):
                ap = os.path.join(MOD_DIR, rel_asset)
                if os.path.isfile(ap):
                    zf.write(ap, "MiMusica/" + rel_asset.replace("\\", "/"))
                    files_added += 1

            # TV-Head video (optional + mobile 360p transcode for smooth Android RAM!)
            if include_videos:
                vp = os.path.join(MOD_DIR, "videos", "videos", f"mm-{sid}.mp4")
                if os.path.isfile(vp):
                    use_vp = _ensure_mobile_tv_video(vp, sid) if lite_video else vp
                    zf.write(
                        use_vp,
                        f"MiMusica/videos/videos/mm-{sid}.mp4",
                        compress_type=zipfile.ZIP_STORED,
                    )
                    files_added += 1
                    videos_added += 1

    size_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)
    stats = {
        "songs": len(selected_ids),
        "files": files_added,
        "videos": videos_added,
        "sizeMB": size_mb,
        "liteVideo": bool(lite_video),
    }
    return zip_path, dl_name, stats
