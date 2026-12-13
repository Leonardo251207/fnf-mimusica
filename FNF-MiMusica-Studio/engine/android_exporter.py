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
  FNF MiMusica Studio v8.0 — Instalacion en Android (FNF Mobile)
================================================================

COMPATIBLE CON: Friday Night Funkin' Mobile oficial v0.8.6 - v0.8.9+
(V-Slice / Polymod — NOTA: NO es para Psych Engine; para Psych Engine
 usa el boton "Psych ZIP" en el Studio!)

REQUISITO PREVIO:
- Debes tener instalado Friday Night Funkin' Mobile oficial (gratis en
  Google Play Store) y haberlo abierto al menos 1 vez para que cree su
  carpeta interna `mods/`.
- Este ZIP solo contiene TU mod (`MiMusica/`), NO el juego base.

PASOS EN TU CELULAR ANDROID (1 minuto):
1. Instala "ZArchiver" (gratis en Play Store) si aun no la tienes.
2. Busca este archivo `MiMusica-Android.zip` en tu carpeta `Descargas`
   y extrae la carpeta `MiMusica` ahi mismo en `Descargas`.
3. Mueve o copia la carpeta `MiMusica` dentro de `mods/`:
   - METODO FACIL (RECOMENDADO PARA ANDROID 13 / 14 / 15):
     Si ZArchiver te bloquea el acceso a `Android/data/`, abre
     Friday Night Funkin' Mobile -> entra a **Options** -> toca
     **"Open Data Folder"** (eso abre la carpeta del juego con permiso
     oficial sin necesitar root ni PC). Usa el menu lateral para copiar
     `MiMusica/` desde Descargas y pegala dentro de `mods/`.
   - METODO DIRECTO (Android 10-12 o ZArchiver con permisos):
     Extrae `MiMusica/` directamente en:
     `Android/data/me.funkin.fnf/files/mods/MiMusica/`
4. Cierra y vuelve a abrir Friday Night Funkin' Mobile -> entra a
   **Freeplay** -> veras tus canciones con portada, colores, luces disco,
   TV-Head ligero 360p y dificultades Easy -> Nightmare!

SI USAS FNF v0.8.9 (o futura 0.8.x) Y NO APARECE EL MOD:
- En el Studio puedes elegir tu version exacta (0.8.0 Universal, 0.8.6
  o 0.8.9) antes de descargar el ZIP, o abrir `MiMusica/_polymod_meta.json`
  y ajustar `"api_version"` a tu version exacta de FNF Mobile.

CONTROLES TACTILES INCLUIDOS EN EL MOD:
- En Freeplay (abajo a la derecha):
  * Toca `PLAYLISTS` -> sesiones continuas tipo Spotify (`> JUGAR`,
    `DIFF`, `SHF`, `LOOP`, `^ / v`, `X CERRAR`).
  * Toca `+COLA` -> agrega o quita la cancion seleccionada a tu Cola Rapida.
- Durante la batalla (arriba a la izquierda, en modo Playlist):
  * Toca `SIG >` para saltar a la siguiente cancion al instante.
  * Toca `X` para detener la playlist al terminar la cancion actual.
- En Pausa (abajo):
  * Toca directamente `EASY`, `NORMAL`, `HARD`, `ERECT` o `NIGHTMARE`
    para cambiar de dificultad sin salir a Freeplay.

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
    fnf_version: str = "0.8.0",
    progress_cb=None,
) -> tuple[str, str, dict]:
    """
    Build a ready-to-install Android ZIP containing `MiMusica/` + `LEEME_ANDROID.txt`.
    Supports selecting `fnf_version` ("0.8.0" universal 0.8.x, "0.8.6", or "0.8.9")
    written cleanly into `MiMusica/_polymod_meta.json` inside the ZIP!
    Returns `(zip_path, download_filename, stats_dict)`.
    """
    def _prog(pct, msg):
        if progress_cb:
            try:
                progress_cb(int(pct), str(msg))
            except Exception:
                pass

    _prog(8, "Preparando módulos táctiles y metadatos de FNF Mobile...")
    os.makedirs(MOD_DIR, exist_ok=True)
    # Guarantee latest touch-enabled in-game modules & polymod metadata exist before packing!
    ensure_polymod_meta()
    ensure_freeplay_theme_module()
    ensure_pause_difficulty_module()
    ensure_playlist_module()

    target_api = str(fnf_version or "0.8.0").strip()
    if target_api not in ("0.8.0", "0.8.6", "0.8.7", "0.8.8", "0.8.9"):
        target_api = "0.8.0"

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

        # 1) Root polymod metadata (with selected FNF API version!) & icon
        meta_path = os.path.join(MOD_DIR, "_polymod_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta_obj = json.load(mf)
            except Exception:
                meta_obj = {"title": "Mi Musica Mod Pack", "author": "FNF MiMusica Studio", "license": "MIT"}
            meta_obj["api_version"] = target_api
            meta_obj["mod_version"] = "8.0.0"
            zf.writestr("MiMusica/_polymod_meta.json", json.dumps(meta_obj, indent=2, ensure_ascii=False).encode("utf-8"))
            files_added += 1
        icon_path = os.path.join(MOD_DIR, "_polymod_icon.png")
        if os.path.isfile(icon_path):
            zf.write(icon_path, "MiMusica/_polymod_icon.png")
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
        n_sel = max(1, len(selected_ids))
        for idx_s, sid in enumerate(selected_ids):
            base_pct = 18 + int((idx_s / float(n_sel)) * 74)
            _prog(base_pct, f"Empaquetando canción {idx_s + 1}/{n_sel}: {sid[:26]}...")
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
                    ctype = zipfile.ZIP_STORED if ap.lower().endswith(".png") else zipfile.ZIP_DEFLATED
                    zf.write(ap, "MiMusica/" + rel_asset.replace("\\", "/"), compress_type=ctype)
                    files_added += 1

            # TV-Head video (optional + mobile 360p transcode for smooth Android RAM!)
            if include_videos:
                vp = os.path.join(MOD_DIR, "videos", "videos", f"mm-{sid}.mp4")
                if os.path.isfile(vp):
                    if lite_video:
                        _prog(min(94, base_pct + 4), f"Optimizando video TV-Head 360p ({idx_s + 1}/{n_sel})...")
                    use_vp = _ensure_mobile_tv_video(vp, sid) if lite_video else vp
                    zf.write(
                        use_vp,
                        f"MiMusica/videos/videos/mm-{sid}.mp4",
                        compress_type=zipfile.ZIP_STORED,
                    )
                    files_added += 1
                    videos_added += 1

    _prog(98, "Finalizando archivo Android ZIP...")

    size_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)
    stats = {
        "songs": len(selected_ids),
        "files": files_added,
        "videos": videos_added,
        "sizeMB": size_mb,
        "liteVideo": bool(lite_video),
    }
    return zip_path, dl_name, stats
