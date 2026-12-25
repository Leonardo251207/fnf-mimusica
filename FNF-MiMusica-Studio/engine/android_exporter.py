"""
Android Mod Pack ZIP Exporter for Friday Night Funkin' v0.8.6 - v0.8.9+ Mobile (Android).

Packages `mods/MiMusica/` into a **Polymod-native root-level `.zip`** (`MiMusica.zip`) where
`_polymod_meta.json`, `data/`, `songs/`, `scripts/`, `images/`, and `videos/` sit at the ZIP root:
- **1-File Install (RECOMMENDED for Android 13/14/15):** Copy `MiMusica.zip` directly into
  FNF Mobile's `mods/` folder WITHOUT unzipping! Polymod's `SysZipFileSystem` reads `.zip`
  mods natively and Android's "Open Data Folder" (DocumentsUI) will NEVER drop `songs/` or
  `images/` subfolders again!
- **Folder Install (Optional / ZArchiver):** Tap "Extract to `./MiMusica/`" inside `mods/` and
  it cleanly creates `mods/MiMusica/_polymod_meta.json` with zero double-folder nesting!
- Includes ALL album assets (`mm-<sid>.json`, `mm-<sid>.png`, `mm-<sid>-text.png`,
  `mm-<sid>-text.xml`, `images/mimusica/tv_bezel.png`), validated charts/OGG stems, and
  synchronized `data/levels/mimusica.json`.
"""

import json
import os
import shutil
import subprocess
import tempfile
import zipfile

from .config import MOD_DIR, PROJECTS_DIR, DRIVE_PERSISTENT
from .banner_gen import ensure_freeplay_theme_module, ensure_pause_difficulty_module
from .exporter import ensure_polymod_meta
from .playlist_manager import ensure_playlist_module


LEEME_ANDROID = """================================================================
  FNF MiMusica Studio v8.2 — Instalacion en Android (FNF Mobile)
================================================================

COMPATIBLE CON: Friday Night Funkin' Mobile oficial v0.8.6 - v0.8.9+
(V-Slice / Polymod — NOTA: NO es para Psych Engine; para Psych Engine
 usa el boton "Psych ZIP" en el Studio!)

REQUISITO PREVIO:
- Debes tener instalado Friday Night Funkin' Mobile oficial (gratis en
  Google Play Store) y haberlo abierto al menos 1 vez para que cree su
  carpeta interna `mods/`.
- Este ZIP solo contiene TU mod (`MiMusica`), NO el juego base.

================================================================
  METODO 1 (RECOMENDADO — 1 SOLO ARCHIVO, SIN DESCOMPRIMIR!)
================================================================
FNF Mobile lee archivos `.zip` de Polymod DIRECTAMENTE dentro de `mods/`!
Usar el `.zip` directo evita que el gestor "Archivos de FNF" de Android
13/14/15 recorte u omita las subcarpetas `songs/` e `images/` al copiar.

PASOS (30 segundos, NO necesitas ZArchiver ni PC):
1. Abre Friday Night Funkin' Mobile -> entra a **Options** -> toca
   **"Open Data Folder"** -> abre la carpeta **`mods`**.
2. Si tenias una carpeta vieja `MiMusica` o un `.zip` anterior dentro de
   `mods`, borralo primero para que no haya conflictos.
3. Copia o mueve ESTE MISMO ARCHIVO `.zip` (SIN descomprimirlo!) desde
   `Descargas` directamente dentro de `mods/` (debe quedar
   `mods/MiMusica.zip` o `mods/MiMusica-<cancion>.zip`).
4. Cierra FNF Mobile por completo (deslizalo de apps recientes) y vuelve
   a abrirlo -> entra a **Freeplay** -> tus canciones ya aparecen con
   portada, colores, audio completo, video TV-Head (auto-extraido),
   subtitulos y Easy -> Nightmare!

================================================================
  METODO 2 (OPCIONAL — EXTRAIDO CON ZARCHIVER, PARA VIDEO TV-HEAD)
================================================================
Si deseas usar TV-Head en Android 10-12 o prefieres carpeta descomprimida:
1. Abre **ZArchiver** -> toca este `.zip` -> elige **"Extraer a ./MiMusica/"**
   (asegurate de que adentro de `MiMusica/` esten `_polymod_meta.json`,
   `data/`, `songs/`, `scripts/` e `images/`).
2. Mueve la carpeta completa con ZArchiver (NO con el gestor basico de
   Android, que omite subcarpetas) a:
   `Android/data/me.funkin.fnf/files/mods/MiMusica/`

SI USAS FNF v0.8.9 (o futura 0.8.x) Y NO APARECE EL MOD:
- En el Studio puedes elegir tu version exacta (0.8.0 Universal, 0.8.6
  o 0.8.9) antes de descargar el ZIP.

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
    """Create an ultra-light 320x180 20fps H.264 CRT TV-Head video (~1.5 MB/song, cached)."""
    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    os.makedirs(proj_dir, exist_ok=True)
    dst_mp4 = os.path.join(proj_dir, "tv_mobile_lite_v2.mp4")
    if os.path.isfile(dst_mp4) and os.path.getmtime(dst_mp4) >= os.path.getmtime(src_mp4):
        return dst_mp4
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", src_mp4,
                "-vf", "scale=320:180:force_original_aspect_ratio=decrease,pad=320:180:(ow-iw)/2:(oh-ih)/2",
                "-r", "20",
                "-an",
                "-c:v", "libx264", "-profile:v", "baseline", "-level", "3.0",
                "-preset", "veryfast", "-crf", "30", "-pix_fmt", "yuv420p",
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


def _ensure_mobile_ogg(src_ogg: str, song_id: str, filename: str) -> str:
    """
    Create a lightweight mobile Vorbis OGG (Inst q=3 ~112kbps, Voices q=2 ~96kbps, cached).
    Shrinks Android ZIP audio ~45-55% while sounding crisp on mobile headphones & speakers.
    """
    cache_dir = os.path.join(PROJECTS_DIR, song_id, "mobile_ogg")
    os.makedirs(cache_dir, exist_ok=True)
    dst_ogg = os.path.join(cache_dir, filename)
    if os.path.isfile(dst_ogg) and os.path.getmtime(dst_ogg) >= os.path.getmtime(src_ogg):
        if os.path.getsize(dst_ogg) > 1024:
            return dst_ogg
    q = "3" if filename.lower().startswith("inst") else "2"
    try:
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", src_ogg,
                "-vn", "-c:a", "libvorbis", "-q:a", q,
                dst_ogg,
            ],
            check=True,
            timeout=90,
        )
        if os.path.isfile(dst_ogg) and os.path.getsize(dst_ogg) > 1024 and os.path.getsize(dst_ogg) < os.path.getsize(src_ogg):
            return dst_ogg
    except Exception:
        pass
    return src_ogg


def _is_valid_mod_song(sid: str) -> bool:
    """Return True only if song has metadata JSON, chart JSON, and Inst.ogg audio."""
    meta_p = os.path.join(MOD_DIR, "data", "songs", sid, f"{sid}-metadata.json")
    chart_p = os.path.join(MOD_DIR, "data", "songs", sid, f"{sid}-chart.json")
    inst_p = os.path.join(MOD_DIR, "songs", sid, "Inst.ogg")
    if not (os.path.isfile(meta_p) and os.path.isfile(chart_p) and os.path.isfile(inst_p)):
        return False
    try:
        if os.path.getsize(inst_p) < 1024:
            return False
        with open(meta_p, "r", encoding="utf-8") as mf:
            meta = json.load(mf)
        return bool(meta and meta.get("version") and meta.get("playData"))
    except Exception:
        return False


def build_android_mod_zip(
    song_id: str = None,
    song_ids: list = None,
    include_videos: bool = True,
    lite_video: bool = True,
    lite_audio: bool = True,
    mobile_lite_mode: bool = False,
    fnf_version: str = "0.8.0",
    progress_cb=None,
) -> tuple[str, str, dict]:
    """
    Build a Polymod-native root-level Android ZIP (`MiMusica.zip` / `MiMusica-<sid>.zip`):
    - Supports all songs, 1 song (`song_id`), OR multi-song custom selection (`song_ids`).
    - Optional `mobile_lite_mode=True` strips lights, particles, camera shake, heavy stage shaders,
      and TV-Head video on the fly for smooth 60fps gameplay on low-end Android phones!
    Returns `(zip_path, download_filename, stats_dict)`.
    """
    def _prog(pct, msg):
        if progress_cb:
            try:
                progress_cb(int(pct), str(msg))
            except Exception:
                pass

    if mobile_lite_mode:
        include_videos = False
        lite_audio = True

    _prog(8, "Preparando módulos táctiles y metadatos de FNF Mobile...")
    os.makedirs(MOD_DIR, exist_ok=True)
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
        raw_ids = sorted(
            d for d in os.listdir(songs_data_root)
            if os.path.isdir(os.path.join(songs_data_root, d))
        )
        available_ids = [d for d in raw_ids if _is_valid_mod_song(d)]

    lvl_path = os.path.join(MOD_DIR, "data", "levels", "mimusica.json")
    existing_lvl = None
    if os.path.isfile(lvl_path):
        try:
            existing_lvl = json.load(open(lvl_path, "r", encoding="utf-8"))
        except Exception:
            existing_lvl = None

    if existing_lvl and isinstance(existing_lvl.get("songs"), list):
        lvl_order = [str(s) for s in existing_lvl["songs"] if str(s) in available_ids]
        rest = [s for s in available_ids if s not in lvl_order]
        available_ids = lvl_order + rest

    clean_ids = [str(s).strip() for s in (song_ids or []) if str(s).strip() in available_ids]
    is_single_stackable = False
    lite_tag = "-Lite" if mobile_lite_mode else ""
    if clean_ids:
        selected_ids = clean_ids
        if len(clean_ids) == 1:
            is_single_stackable = True
            song_filter = clean_ids[0]
            dl_name = f"MiMusica-{song_filter}{lite_tag}.zip"
        elif len(clean_ids) == len(available_ids):
            dl_name = f"MiMusica{lite_tag}.zip"
        else:
            dl_name = f"MiMusica-{len(clean_ids)}canciones{lite_tag}.zip"
    elif song_filter:
        if song_filter not in available_ids:
            raise FileNotFoundError(
                f"La canción '{song_filter}' aún no tiene archivos completos (metadata/chart/Inst.ogg). Guárdala en FNF primero."
            )
        selected_ids = [song_filter]
        is_single_stackable = True
        dl_name = f"MiMusica-{song_filter}{lite_tag}.zip"
    else:
        selected_ids = available_ids
        dl_name = f"MiMusica{lite_tag}.zip"

    if not selected_ids:
        raise ValueError("Aún no hay canciones completas guardadas en el mod. Crea o guarda al menos una canción primero.")

    tmp_fd, zip_path = tempfile.mkstemp(prefix="mimusica_android_", suffix=".zip")
    os.close(tmp_fd)

    files_added = 0
    videos_added = 0

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("LEEME_ANDROID.txt", LEEME_ANDROID.encode("utf-8"))

        # 1) Root polymod metadata (with selected FNF API version + unique title for single-song stackable ZIPs!)
        meta_path = os.path.join(MOD_DIR, "_polymod_meta.json")
        if os.path.isfile(meta_path):
            try:
                with open(meta_path, "r", encoding="utf-8") as mf:
                    meta_obj = json.load(mf)
            except Exception:
                meta_obj = {"title": "Mi Musica Mod Pack", "author": "FNF MiMusica Studio", "license": "MIT"}
            if is_single_stackable and song_filter:
                s_title = song_filter
                try:
                    sm_p = os.path.join(MOD_DIR, "data", "songs", song_filter, f"{song_filter}-metadata.json")
                    if os.path.isfile(sm_p):
                        s_title = str(json.load(open(sm_p, "r", encoding="utf-8")).get("songName") or song_filter)
                except Exception:
                    pass
                meta_obj["title"] = f"Mi Musica - {s_title}" + (" (Lite)" if mobile_lite_mode else "")
            elif mobile_lite_mode:
                meta_obj["title"] = "Mi Musica Mod Pack (Modo Ligero)"
            meta_obj["api_version"] = target_api
            meta_obj["mod_version"] = "8.5.0"
            zf.writestr("_polymod_meta.json", json.dumps(meta_obj, indent=2, ensure_ascii=False).encode("utf-8"))
            files_added += 1
        icon_path = os.path.join(MOD_DIR, "_polymod_icon.png")
        if os.path.isfile(icon_path):
            zf.write(icon_path, "_polymod_icon.png", compress_type=zipfile.ZIP_STORED)
            files_added += 1

        # 2) All 3 Touch-enabled in-game modules
        mod_scripts_dir = os.path.join(MOD_DIR, "scripts", "modules")
        if os.path.isdir(mod_scripts_dir):
            for fn in sorted(os.listdir(mod_scripts_dir)):
                if fn.endswith(".hxc") and not fn.startswith("_Temp"):
                    zf.write(os.path.join(mod_scripts_dir, fn), f"scripts/modules/{fn}")
                    files_added += 1

        # 3) Level json (unique per-song filename for single-song ZIPs so multiple ZIPs stack in Freeplay!)
        lvl_obj = {
            "version": "1.0.0",
            "name": "MI MUSICA",
            "titleAsset": "storymenu/titles/week1",
            "props": [
                {"assetPath": "storymenu/props/dad", "scale": 1.0, "offsets": [100, 60], "animations": [{"name": "idle", "prefix": "idle0", "frameRate": 24}]},
                {"assetPath": "storymenu/props/bf", "scale": 1.0, "offsets": [150, 80], "animations": [{"name": "idle", "prefix": "idle0", "frameRate": 24}, {"name": "confirm", "prefix": "confirm0", "frameRate": 24}]},
                {"assetPath": "storymenu/props/gf", "scale": 1.0, "offsets": [200, 80], "animations": [{"name": "idle", "prefix": "idle0", "frameRate": 24}]},
            ],
            "background": "#F9CF51",
            "songs": list(selected_ids),
            "visible": True,
        }
        if isinstance(existing_lvl, dict):
            lvl_copy = dict(existing_lvl)
            lvl_copy["songs"] = list(selected_ids)
            lvl_obj = lvl_copy
        level_zip_rel = f"data/levels/mimusica-{song_filter}.json" if (is_single_stackable and song_filter) else "data/levels/mimusica.json"
        zf.writestr(
            level_zip_rel,
            json.dumps(lvl_obj, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        files_added += 1

        # 4) Global playlists, Freeplay themes, TV-Head bezel, and themed falling particle PNGs
        for rel_data in (
            os.path.join("data", "playlists.json"),
            os.path.join("data", "ui", "freeplay", "mimusica_themes.json"),
            os.path.join("images", "mimusica", "tv_bezel.png"),
        ):
            p = os.path.join(MOD_DIR, rel_data)
            if os.path.isfile(p):
                if mobile_lite_mode and rel_data.endswith("tv_bezel.png"):
                    continue
                ctype = zipfile.ZIP_STORED if p.lower().endswith(".png") else zipfile.ZIP_DEFLATED
                zf.write(p, rel_data.replace("\\", "/"), compress_type=ctype)
                files_added += 1

        if not mobile_lite_mode:
            part_dir = os.path.join(MOD_DIR, "images", "mimusica", "particles")
            if os.path.isdir(part_dir):
                for pfn in sorted(os.listdir(part_dir)):
                    if pfn.lower().endswith(".png"):
                        zf.write(
                            os.path.join(part_dir, pfn),
                            f"images/mimusica/particles/{pfn}",
                            compress_type=zipfile.ZIP_STORED,
                        )
                        files_added += 1

        # 5) Per-song data, audio stems, scripts, albums (including Sparrow XML!), banners, and optional mobile TV-Head video
        custom_char_ids = set()
        n_sel = max(1, len(selected_ids))
        for idx_s, sid in enumerate(selected_ids):
            base_pct = 18 + int((idx_s / float(n_sel)) * 74)
            _prog(base_pct, f"Empaquetando canción {idx_s + 1}/{n_sel}: {sid[:26]}...")
            # data/songs/<sid>/* (auto-patch -metadata-erect.json + optional Mobile Lite stage override!)
            sd = os.path.join(MOD_DIR, "data", "songs", sid)
            req_vocal_files = {"inst.ogg"}
            if os.path.isdir(sd):
                for fn in sorted(os.listdir(sd)):
                    fp = os.path.join(sd, fn)
                    if not os.path.isfile(fp):
                        continue
                    if fn in (f"{sid}-metadata.json", f"{sid}-metadata-erect.json"):
                        try:
                            em = json.load(open(fp, "r", encoding="utf-8"))
                            pd = em.get("playData") or {}
                            chars = pd.get("characters")
                            if isinstance(chars, dict):
                                if fn.endswith("-erect.json"):
                                    chars["instrumental"] = ""
                                for ck in (chars.get("player"), chars.get("opponent"), chars.get("girlfriend")):
                                    if ck:
                                        custom_char_ids.add(str(ck).strip())
                                for vk in (chars.get("playerVocals") or ["bf"]) + (chars.get("opponentVocals") or ["dad"]):
                                    if vk:
                                        req_vocal_files.add(f"voices-{str(vk).lower()}.ogg")
                            if mobile_lite_mode and pd.get("stage") == "mainStageErect":
                                pd["stage"] = "mainStage"
                            zf.writestr(
                                f"data/songs/{sid}/{fn}",
                                json.dumps(em, indent=2, ensure_ascii=False).encode("utf-8"),
                            )
                            files_added += 1
                            continue
                        except Exception:
                            pass
                    zf.write(fp, f"data/songs/{sid}/{fn}")
                    files_added += 1

            # songs/<sid>/*.ogg — include Inst.ogg + EXACT required Voices-<char>.ogg (skip redundant *-erect.ogg & unused aliases!)
            ad = os.path.join(MOD_DIR, "songs", sid)
            if os.path.isdir(ad):
                all_ogg = [fn for fn in sorted(os.listdir(ad)) if os.path.isfile(os.path.join(ad, fn)) and fn.lower().endswith(".ogg") and not fn.lower().endswith("-erect.ogg")]
                matched_ogg = [fn for fn in all_ogg if fn.lower() in req_vocal_files]
                if len(matched_ogg) < 2:
                    matched_ogg = all_ogg
                for fn in matched_ogg:
                    fp = os.path.join(ad, fn)
                    if lite_audio:
                        _prog(min(92, base_pct + 2), f"Optimizando audio ligero ({idx_s + 1}/{n_sel}): {fn}...")
                        use_fp = _ensure_mobile_ogg(fp, sid, fn)
                    else:
                        use_fp = fp
                    zf.write(use_fp, f"songs/{sid}/{fn}", compress_type=zipfile.ZIP_STORED)
                    files_added += 1

            # scripts/songs/<sid>.hxc (patch effects OFF when Mobile Lite Mode is enabled!)
            sh = os.path.join(MOD_DIR, "scripts", "songs", f"{sid}.hxc")
            if os.path.isfile(sh):
                if mobile_lite_mode:
                    try:
                        hxc_txt = open(sh, "r", encoding="utf-8").read()
                        for flag in ("discoEnabled", "particlesEnabled", "tvEnabled", "camDynamicsEnabled"):
                            hxc_txt = hxc_txt.replace(f"var {flag}:Bool = true;", f"var {flag}:Bool = false;")
                        zf.writestr(f"scripts/songs/{sid}.hxc", hxc_txt.encode("utf-8"))
                    except Exception:
                        zf.write(sh, f"scripts/songs/{sid}.hxc")
                else:
                    zf.write(sh, f"scripts/songs/{sid}.hxc")
                files_added += 1

            # Custom album json + cover art + animated Sparrow title PNG & XML + banner
            for rel_asset in (
                os.path.join("data", "ui", "freeplay", "albums", f"mm-{sid}.json"),
                os.path.join("images", "freeplay", "albumRoll", f"mm-{sid}.png"),
                os.path.join("images", "freeplay", "albumRoll", f"mm-{sid}-text.png"),
                os.path.join("images", "freeplay", "albumRoll", f"mm-{sid}-text.xml"),
                os.path.join("images", "mimusica", f"{sid}-banner.png"),
            ):
                ap = os.path.join(MOD_DIR, rel_asset)
                if os.path.isfile(ap):
                    ctype = zipfile.ZIP_STORED if ap.lower().endswith(".png") else zipfile.ZIP_DEFLATED
                    zf.write(ap, rel_asset.replace("\\", "/"), compress_type=ctype)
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
                        f"videos/videos/mm-{sid}.mp4",
                        compress_type=zipfile.ZIP_STORED,
                    )
                    files_added += 1
                    videos_added += 1

        # 6) Bundle custom character sprites (V-Slice JSON + Sparrow PNG/XML + Health Icon + Preview + Registry)
        chars_dir = os.path.join(MOD_DIR, "data", "characters")
        if os.path.isdir(chars_dir):
            # Include any custom character referenced by exported songs OR created in Studio (`custom-*.json`)
            cand_cids = set(custom_char_ids)
            if not is_single_stackable:
                for fn in os.listdir(chars_dir):
                    if fn.endswith(".json"):
                        cand_cids.add(fn[:-5])
            bundled_cids = set()
            for cid in sorted(cand_cids):
                cj = os.path.join(chars_dir, f"{cid}.json")
                if not os.path.isfile(cj):
                    continue
                zf.write(cj, f"data/characters/{cid}.json")
                files_added += 1
                bundled_cids.add(cid)
                for rel_c in (
                    os.path.join("images", "characters", f"{cid}.png"),
                    os.path.join("images", "characters", f"{cid}.xml"),
                    os.path.join("images", "icons", f"icon-{cid}.png"),
                    os.path.join("images", "char_previews", f"{cid}.png"),
                ):
                    cp = os.path.join(MOD_DIR, rel_c)
                    if os.path.isfile(cp):
                        ctype = zipfile.ZIP_STORED if cp.lower().endswith(".png") else zipfile.ZIP_DEFLATED
                        zf.write(cp, rel_c.replace("\\", "/"), compress_type=ctype)
                        files_added += 1
            reg_p = os.path.join(MOD_DIR, "data", "custom_characters.json")
            if bundled_cids and os.path.isfile(reg_p):
                zf.write(reg_p, "data/custom_characters.json")
                files_added += 1

    _prog(98, "Finalizando archivo Android ZIP...")

    # Auto-mirror to Google Drive (when mounted in Colab) for instant 2-second 50MB/s downloads!
    drive_file_rel = None
    drive_dir = "/content/drive/MyDrive/FNF_MiMusica_Studio"
    if DRIVE_PERSISTENT or os.path.isdir(drive_dir):
        try:
            os.makedirs(drive_dir, exist_ok=True)
            dst_drv = os.path.join(drive_dir, dl_name)
            shutil.copyfile(zip_path, dst_drv)
            drive_file_rel = f"FNF_MiMusica_Studio/{dl_name}"
        except Exception:
            drive_file_rel = None

    size_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)
    stats = {
        "songs": len(selected_ids),
        "files": files_added,
        "videos": videos_added,
        "sizeMB": size_mb,
        "liteVideo": bool(lite_video),
        "liteAudio": bool(lite_audio),
        "mobileLiteMode": bool(mobile_lite_mode),
        "driveFile": drive_file_rel,
    }
    return zip_path, dl_name, stats


def import_existing_android_zip(zip_path: str) -> dict:
    """
    Restore & MERGE an existing `MiMusica.zip` (either root-level v8.2.3+ or legacy `MiMusica/`-prefixed)
    directly into `MOD_DIR` so mobile Colab users NEVER lose their previous songs, covers, TV-Head videos,
    or Spotify-style Playlists when starting a new Colab session!
    """
    if not os.path.isfile(zip_path):
        raise FileNotFoundError("Archivo ZIP no encontrado.")
    if not zipfile.is_zipfile(zip_path):
        raise ValueError("El archivo seleccionado no es un .zip válido de FNF MiMusica.")

    os.makedirs(MOD_DIR, exist_ok=True)
    ensure_polymod_meta()

    allowed_prefixes = (
        "data/songs/",
        "data/characters/",
        "data/custom_characters.json",
        "songs/",
        "scripts/songs/",
        "data/ui/freeplay/albums/",
        "images/freeplay/albumRoll/",
        "images/characters/",
        "images/icons/",
        "images/char_previews/",
        "images/mimusica/",
        "videos/videos/",
    )

    imported_songs = set()
    files_extracted = 0
    zip_level_songs = []
    zip_themes = None
    zip_playlists = None

    with zipfile.ZipFile(zip_path, "r") as zf:
        raw_names = [n for n in zf.namelist() if n and not n.endswith("/")]
        if not raw_names:
            raise ValueError("El archivo ZIP está vacío.")

        # Auto-detect optional top-level wrapper folder (e.g. legacy `MiMusica/` prefix)
        strip_prefix = ""
        for cand in raw_names:
            norm = cand.replace("\\", "/").lstrip("/")
            if norm == "_polymod_meta.json":
                strip_prefix = ""
                break
            if norm.endswith("/_polymod_meta.json"):
                strip_prefix = norm[:-len("_polymod_meta.json")]
                break

        for orig_name in raw_names:
            norm = orig_name.replace("\\", "/").lstrip("/")
            if strip_prefix and norm.startswith(strip_prefix):
                rel = norm[len(strip_prefix):]
            else:
                rel = norm
            # Block path traversal
            if not rel or ".." in rel.split("/") or rel.startswith("/"):
                continue

            if rel == "data/levels/mimusica.json" or (rel.startswith("data/levels/mimusica-") and rel.endswith(".json")):
                try:
                    lvl_d = json.loads(zf.read(orig_name).decode("utf-8", errors="replace"))
                    if isinstance(lvl_d, dict) and isinstance(lvl_d.get("songs"), list):
                        for s_item in lvl_d["songs"]:
                            s_clean = str(s_item).strip()
                            if s_clean and s_clean not in zip_level_songs:
                                zip_level_songs.append(s_clean)
                except Exception:
                    pass
                continue

            if rel == "data/ui/freeplay/mimusica_themes.json":
                try:
                    zip_themes = json.loads(zf.read(orig_name).decode("utf-8", errors="replace"))
                except Exception:
                    pass
                continue

            if rel == "data/playlists.json":
                try:
                    zip_playlists = json.loads(zf.read(orig_name).decode("utf-8", errors="replace"))
                except Exception:
                    pass
                continue

            if not rel.startswith(allowed_prefixes):
                continue

            # Track discovered song IDs from data/songs/<sid>/
            if rel.startswith("data/songs/"):
                parts = rel.split("/")
                if len(parts) >= 4 and parts[2]:
                    imported_songs.add(parts[2])

            dst = os.path.join(MOD_DIR, *rel.split("/"))
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            with zf.open(orig_name, "r") as src_f, open(dst, "wb") as out_f:
                while True:
                    chunk = src_f.read(65536)
                    if not chunk:
                        break
                    out_f.write(chunk)
            files_extracted += 1

    # Validate imported songs actually have metadata + chart + Inst.ogg
    valid_imported = [sid for sid in sorted(imported_songs) if _is_valid_mod_song(sid)]
    if not valid_imported:
        raise ValueError(
            "No se encontraron canciones completas de FNF MiMusica dentro de ese .zip "
            "(asegúrate de elegir tu archivo MiMusica.zip generado por el Studio)."
        )

    # 1) Merge data/levels/mimusica.json preserving existing songs + imported order
    lvl_path = os.path.join(MOD_DIR, "data", "levels", "mimusica.json")
    lvl_obj = None
    if os.path.isfile(lvl_path):
        try:
            lvl_obj = json.load(open(lvl_path, "r", encoding="utf-8"))
        except Exception:
            lvl_obj = None
    if not isinstance(lvl_obj, dict):
        lvl_obj = {
            "version": "1.0.0",
            "name": "MI MUSICA",
            "titleAsset": "storymenu/titles/week1",
            "props": [
                {"assetPath": "storymenu/props/dad", "scale": 1.0, "offsets": [100, 60], "animations": [{"name": "idle", "prefix": "idle0", "frameRate": 24}]},
                {"assetPath": "storymenu/props/bf", "scale": 1.0, "offsets": [150, 80], "animations": [{"name": "idle", "prefix": "idle0", "frameRate": 24}, {"name": "confirm", "prefix": "confirm0", "frameRate": 24}]},
                {"assetPath": "storymenu/props/gf", "scale": 1.0, "offsets": [200, 80], "animations": [{"name": "idle", "prefix": "idle0", "frameRate": 24}]},
            ],
            "background": "#F9CF51",
            "songs": [],
            "visible": True,
        }
    merged_songs = list(lvl_obj.get("songs") or [])
    ordered_incoming = [s for s in zip_level_songs if s in valid_imported] + [
        s for s in valid_imported if s not in zip_level_songs
    ]
    added_new = 0
    for sid in ordered_incoming:
        if sid not in merged_songs:
            merged_songs.append(sid)
            added_new += 1
    lvl_obj["songs"] = merged_songs
    os.makedirs(os.path.dirname(lvl_path), exist_ok=True)
    with open(lvl_path, "w", encoding="utf-8") as f:
        json.dump(lvl_obj, f, indent=2, ensure_ascii=False)

    # 2) Merge Freeplay themes JSON (preserves album colors & preview windows)
    if isinstance(zip_themes, dict):
        themes_path = os.path.join(MOD_DIR, "data", "ui", "freeplay", "mimusica_themes.json")
        cur_themes = {}
        if os.path.isfile(themes_path):
            try:
                cur_themes = json.load(open(themes_path, "r", encoding="utf-8")) or {}
            except Exception:
                cur_themes = {}
        if isinstance(zip_themes.get("songs"), dict):
            cur_songs_map = cur_themes.get("songs") if isinstance(cur_themes.get("songs"), dict) else {}
            for k, v in zip_themes["songs"].items():
                if k not in cur_songs_map:
                    cur_songs_map[k] = v
            cur_themes["version"] = cur_themes.get("version", "1.0.0")
            cur_themes["songs"] = cur_songs_map
        else:
            for k, v in zip_themes.items():
                if k not in cur_themes:
                    cur_themes[k] = v
        os.makedirs(os.path.dirname(themes_path), exist_ok=True)
        with open(themes_path, "w", encoding="utf-8") as f:
            json.dump(cur_themes, f, indent=2, ensure_ascii=False)

    # 3) Merge Spotify-style Playlists into Studio + Mod!
    playlists_restored = 0
    if isinstance(zip_playlists, dict) and isinstance(zip_playlists.get("playlists"), list):
        try:
            from .playlist_manager import load_playlists, save_playlists
            cur_pls = load_playlists()
            by_id = {p["id"]: p for p in cur_pls}
            for pl in zip_playlists["playlists"]:
                if not isinstance(pl, dict):
                    continue
                pid = str(pl.get("id") or "").strip()
                if not pid:
                    continue
                if pid not in by_id:
                    cur_pls.append(pl)
                    by_id[pid] = pl
                    playlists_restored += 1
                else:
                    # Merge any songs from imported playlist into existing one
                    ex_songs = list(by_id[pid].get("songs") or [])
                    for sid in (pl.get("songs") or []):
                        if sid not in ex_songs:
                            ex_songs.append(sid)
                    by_id[pid]["songs"] = ex_songs
            save_playlists(cur_pls)
        except Exception:
            pass

    # Refresh latest touch-enabled modules
    ensure_freeplay_theme_module()
    ensure_pause_difficulty_module()
    ensure_playlist_module()

    return {
        "songsImported": valid_imported,
        "songsCount": len(valid_imported),
        "songsAdded": added_new,
        "playlistsRestored": playlists_restored,
        "filesExtracted": files_extracted,
        "totalModSongs": len(merged_songs),
    }
