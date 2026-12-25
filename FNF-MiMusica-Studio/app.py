import argparse
import json
import mimetypes
import os
import re
import socket
import sys
import threading
import time
import traceback
import uuid
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import urlparse, parse_qs, unquote, quote

from engine.config import (
    MI_MUSICA_DIR,
    MOD_DIR,
    PROJECTS_DIR,
    WEB_DIR,
    STAGES,
    CHARACTERS,
    AUDIO_EXTS,
    ensure_dirs,
    get_runtime_info,
)
from engine.android_exporter import build_android_mod_zip, import_existing_android_zip
from engine.psych_exporter import build_psych_mod_zip
from engine.mod_manager import (
    list_mi_musica_files,
    list_mod_songs,
    write_level_songs,
    delete_mod_song,
    load_or_import_project,
)
from engine.pipeline import process_new_song, rebuild_project, process_modder_stems
from engine.particles import PARTICLE_THEMES
from engine.char_previews import (
    get_character_preview_bytes,
    get_characters_with_custom_mods,
    get_character_geometry,
)
from engine.ai_assistant import handle_assistant_message
from engine.url_importer import (
    probe_media_url,
    download_audio_from_url,
    download_video_for_tvhead,
    transcode_video_for_tvhead,
)
from engine.banner_gen import generate_song_album_assets, ensure_tv_bezel_asset
from engine.lyrics_fetcher import (
    fetch_exact_lyrics,
    fetch_lyrics_from_url,
    parse_or_align_user_lyrics,
    lines_to_lrc_text,
)
from engine.exporter import export_synced_lyrics_json, export_mod_package
from engine.mod_manager import load_merged_chart
from engine.playlist_manager import (
    load_playlists,
    upsert_playlist,
    delete_playlist,
    reorder_playlists,
)
from engine.custom_sprites import (
    generate_template_png,
    load_custom_characters_registry,
    create_custom_character,
    convert_psych_character_to_vslice,
    build_custom_character_mobile_zip,
    delete_custom_character,
)
from engine.bf_voice_synth import (
    VOICE_MIX_MODES,
    list_custom_chromatics,
    install_custom_chromatic,
)

JOBS = {}
JOBS_LOCK = threading.Lock()


def update_job(job_id: str, **kwargs):
    with JOBS_LOCK:
        if job_id in JOBS:
            JOBS[job_id].update(kwargs)
            JOBS[job_id]["updatedAt"] = time.time()


def start_process_job(src_path: str, title: str, artist: str, settings: dict):
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 2,
            "stage": "Iniciando procesamiento...",
            "songId": None,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            def on_prog(pct, msg):
                update_job(job_id, percent=int(pct), stage=str(msg))

            proj = process_new_song(
                src_path=src_path,
                title=title,
                artist=artist,
                settings=settings,
                progress_cb=on_prog,
            )
            update_job(
                job_id,
                status="done",
                percent=100,
                stage="¡Listo! Canción instalada en el mod.",
                songId=proj["id"],
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage="Error al procesar la canción",
                error=str(exc),
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


def start_url_process_job(url: str, title: str, artist: str, settings: dict, download_only: bool = False, download_video: bool = True):
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 2,
            "stage": "Conectando con YouTube / URL...",
            "songId": None,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            def on_dl_prog(pct, msg):
                update_job(job_id, percent=int(pct), stage=str(msg))

            mp3_path, det_title, det_artist, meta = download_audio_from_url(
                url, preferred_title=title, progress_cb=on_dl_prog
            )
            final_title = (title or "").strip() or det_title
            final_artist = (artist or "").strip() or det_artist
            thumb_url = (meta or {}).get("thumbnail") or ""

            if download_only:
                update_job(
                    job_id,
                    status="done",
                    percent=100,
                    stage=f"¡Descargado en Mi Musica/{os.path.basename(mp3_path)}!",
                    songId=None,
                )
                return

            def on_ai_prog(pct, msg):
                scaled = 18 + int(float(pct) * 0.82)
                update_job(job_id, percent=min(99, scaled), stage=str(msg))

            proj = process_new_song(
                src_path=mp3_path,
                title=final_title,
                artist=final_artist,
                settings=settings,
                progress_cb=on_ai_prog,
                source_url=url,
                thumb_url=thumb_url,
                download_video=download_video,
            )
            update_job(
                job_id,
                status="done",
                percent=100,
                stage="¡Descargada e integrada en FNF (Easy → Nightmare + Banner + Letra)!",
                songId=proj["id"],
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage="Error importando desde URL",
                error=str(exc),
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


def start_video_attach_job(song_id: str, url: str):
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 5,
            "stage": "Descargando video de YouTube para TV-Head Rival...",
            "songId": song_id,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            proj_dir = os.path.join(PROJECTS_DIR, song_id)
            proj_path = os.path.join(proj_dir, "project.json")
            proj = json.load(open(proj_path, "r", encoding="utf-8"))
            t0 = float(proj.get("trimStart", 0.0))
            t1 = float(proj.get("trimEnd", proj.get("totalDuration", 0.0)))

            def on_p(pct, msg):
                update_job(job_id, percent=int(pct), stage=str(msg))

            download_video_for_tvhead(url, song_id, trim_start=t0, trim_end=t1, progress_cb=on_p)
            cfg = dict(proj.get("settings") or {})
            cfg["tvHeadEnabled"] = True
            proj["settings"] = cfg
            proj["sourceUrl"] = url
            proj["hasVideo"] = True
            chart = load_merged_chart(song_id) or {"notes": {}, "events": []}
            export_mod_package(
                song_id,
                proj.get("title", song_id),
                proj.get("artist", "Mi Música"),
                float(proj.get("bpm", 120.0)),
                chart,
                proj.get("sections") or [],
                cfg,
                fast_bursts=proj.get("fastBursts"),
                synced_lyrics=proj.get("syncedLyrics"),
                banner_cfg=proj.get("banner"),
            )
            with open(proj_path, "w", encoding="utf-8") as f:
                json.dump(proj, f, indent=2, ensure_ascii=False)
            update_job(
                job_id,
                status="done",
                percent=100,
                stage="¡Video TV-Head sincronizado e instalado en FNF!",
                songId=song_id,
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(job_id, status="error", stage="Error adjuntando video TV-Head", error=str(exc))

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


def start_reanalyze_job(song_id: str, payload: dict):
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 5,
            "stage": "Iniciando análisis neuronal IA v10.0 (5 dificultades)...",
            "songId": song_id,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            def on_prog(pct, msg):
                update_job(job_id, percent=int(pct), stage=str(msg))

            p = dict(payload or {})
            p["reanalyzeSections"] = True
            proj = rebuild_project(song_id, p, chart_only=False, progress_cb=on_prog)
            update_job(
                job_id,
                status="done",
                percent=100,
                stage="¡Re-analizado con IA v10.0 (Easy → Nightmare) y guardado en el mod!",
                songId=proj["id"],
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage="Error al re-analizar con IA v10.0",
                error=str(exc),
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


def start_rebuild_job(song_id: str, payload: dict):
    """Run rebuild_project (including BF Mix chromatic synthesis & OGG encoding) with real-time progress bar updates!"""
    job_id = uuid.uuid4().hex[:10]
    vmix = str(((payload or {}).get("settings") or {}).get("voiceMixMode") or "original").strip().lower()
    init_stage = (
        "Preparando síntesis cromática Boyfriend Mix..."
        if vmix in ("bf_full", "duet_bf", "fnf_classic")
        else "Preparando exportación de 5 dificultades y audio..."
    )
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 6,
            "stage": init_stage,
            "songId": song_id,
            "project": None,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            def on_prog(pct, msg):
                update_job(job_id, percent=max(6, min(99, int(pct))), stage=str(msg))

            p = dict(payload or {})
            chart_only = bool(p.get("chartOnly", False))
            on_prog(12, "Actualizando chart y secciones de la canción...")
            proj = rebuild_project(song_id, p, chart_only=chart_only, progress_cb=on_prog)
            done_msg = (
                "¡BF Mix sintetizado y guardado en FNF! Pulsa ▶ Reproducir para escucharlo."
                if vmix in ("bf_full", "duet_bf", "fnf_classic")
                else "¡Guardado en mods/MiMusica (Easy → Nightmare)! Pulsa F5 en FNF."
            )
            update_job(
                job_id,
                status="done",
                percent=100,
                stage=done_msg,
                songId=proj["id"],
                project=proj,
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage="Error guardando o sintetizando audio",
                error=str(exc),
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


EXPORTS_CACHE = {}
EXPORTS_LOCK = threading.Lock()


def _prune_old_exports(max_age_sec: float = 1200.0):
    now = time.time()
    stale = []
    with EXPORTS_LOCK:
        for tok, info in list(EXPORTS_CACHE.items()):
            if now - float(info.get("createdAt", 0.0)) > max_age_sec:
                stale.append(info.get("path"))
                EXPORTS_CACHE.pop(tok, None)
    for p in stale:
        if p and os.path.isfile(p):
            try:
                os.remove(p)
            except OSError:
                pass


def start_zip_export_job(kind: str, params: dict) -> str:
    """Build Android or Psych ZIP asynchronously with live progress + instant cached download URL."""
    _prune_old_exports()
    job_id = uuid.uuid4().hex[:10]
    kind = "psych" if str(kind or "").lower() == "psych" else "android"
    label = "Psych Engine ZIP" if kind == "psych" else "Android ZIP"
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "kind": kind,
            "status": "running",
            "percent": 4,
            "stage": f"Iniciando empaquetado de {label}...",
            "songId": params.get("song_id"),
            "downloadUrl": None,
            "filename": None,
            "sizeBytes": 0,
            "sizeMB": 0.0,
            "songs": 0,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            def on_p(pct, msg):
                update_job(job_id, percent=int(pct), stage=str(msg))

            sid = (params.get("song_id") or "").strip() or None
            sids = params.get("song_ids") if isinstance(params.get("song_ids"), list) else None
            if kind == "psych":
                zip_path, dl_name, stats = build_psych_mod_zip(song_id=sid, song_ids=sids, progress_cb=on_p)
            else:
                zip_path, dl_name, stats = build_android_mod_zip(
                    song_id=sid,
                    song_ids=sids,
                    include_videos=bool(params.get("include_videos", True)),
                    lite_video=bool(params.get("lite_video", True)),
                    lite_audio=bool(params.get("lite_audio", True)),
                    mobile_lite_mode=bool(params.get("mobile_lite_mode", False)),
                    fnf_version=str(params.get("fnf_version") or "0.8.0"),
                    progress_cb=on_p,
                )
            fsize = os.path.getsize(zip_path)
            tok = uuid.uuid4().hex[:12]
            with EXPORTS_LOCK:
                EXPORTS_CACHE[tok] = {
                    "path": zip_path,
                    "filename": dl_name,
                    "size": fsize,
                    "sizeMB": stats.get("sizeMB", round(fsize / (1024 * 1024), 2)),
                    "songs": stats.get("songs", 0),
                    "driveFile": stats.get("driveFile"),
                    "createdAt": time.time(),
                }
            dl_url = f"/api/export-zip/file/{tok}/{quote(dl_name)}"
            update_job(
                job_id,
                status="done",
                percent=100,
                stage=f"¡Listo! {dl_name} ({stats.get('sizeMB', 0)} MB)",
                downloadUrl=dl_url,
                filename=dl_name,
                sizeBytes=fsize,
                sizeMB=stats.get("sizeMB", 0.0),
                songs=stats.get("songs", 0),
                driveFile=stats.get("driveFile"),
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage=f"Error al crear {label}",
                error=str(exc),
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


def start_modder_process_job(
    inst_path: str,
    bf_path: str,
    opp_path: str,
    title: str,
    artist: str,
    settings: dict,
):
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 3,
            "stage": "Modo Modder: iniciando pistas separadas...",
            "songId": None,
            "error": None,
            "createdAt": time.time(),
            "updatedAt": time.time(),
        }

    def worker():
        try:
            def on_prog(pct, msg):
                update_job(job_id, percent=int(pct), stage=str(msg))

            proj = process_modder_stems(
                inst_path=inst_path,
                bf_path=bf_path,
                opp_path=opp_path,
                title=title,
                artist=artist,
                settings=settings,
                progress_cb=on_prog,
            )
            update_job(
                job_id,
                status="done",
                percent=100,
                stage="¡Mod multi-pista listo en Friday Night Funkin'!",
                songId=proj["id"],
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage="Error en Modo Modder",
                error=str(exc),
            )

    t = threading.Thread(target=worker, daemon=True)
    t.start()
    return job_id


class StudioHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        # Keep console clean and readable
        pass

    def _send_json(self, data, status=HTTPStatus.OK):
        raw = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(raw)

    def _send_error_json(self, msg: str, status=HTTPStatus.BAD_REQUEST):
        self._send_json({"ok": False, "error": msg}, status=status)

    def _read_json_body(self):
        length = int(self.headers.get("Content-Length", "0") or "0")
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        return json.loads(raw.decode("utf-8"))

    def _serve_file(self, path: str, content_type: str = None, allow_range: bool = False):
        if not os.path.isfile(path):
            self.send_error(HTTPStatus.NOT_FOUND, "Archivo no encontrado")
            return
        file_size = os.path.getsize(path)
        ctype = content_type or mimetypes.guess_type(path)[0] or "application/octet-stream"

        range_header = self.headers.get("Range") if allow_range else None
        if range_header:
            m = re.match(r"bytes=(\d+)-(\d*)", range_header)
            if m:
                start = int(m.group(1))
                end = int(m.group(2)) if m.group(2) else file_size - 1
                end = min(end, file_size - 1)
                if start <= end < file_size:
                    length = end - start + 1
                    self.send_response(HTTPStatus.PARTIAL_CONTENT)
                    self.send_header("Content-Type", ctype)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Content-Range", f"bytes {start}-{end}/{file_size}")
                    self.send_header("Content-Length", str(length))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with open(path, "rb") as f:
                        f.seek(start)
                        rem = length
                        while rem > 0:
                            chunk = f.read(min(65536, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                    return

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", ctype)
        if allow_range:
            self.send_header("Accept-Ranges", "bytes")
        self.send_header("Content-Length", str(file_size))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        with open(path, "rb") as f:
            while True:
                chunk = f.read(65536)
                if not chunk:
                    break
                self.wfile.write(chunk)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            if path == "/api/status":
                with JOBS_LOCK:
                    active = [j for j in JOBS.values() if j["status"] == "running"]
                self._send_json({
                    "ok": True,
                    "miMusicaDir": MI_MUSICA_DIR,
                    "modDir": MOD_DIR,
                    "runtime": get_runtime_info(),
                    "stages": STAGES,
                    "characters": get_characters_with_custom_mods(),
                    "customCharacters": load_custom_characters_registry(),
                    "chromatics": list_custom_chromatics(),
                    "voiceMixModes": VOICE_MIX_MODES,
                    "particleThemes": PARTICLE_THEMES,
                    "miMusica": list_mi_musica_files(),
                    "modSongs": list_mod_songs(),
                    "playlists": load_playlists(),
                    "activeJobs": active,
                })
                return

            if path == "/api/custom-sprites/template":
                qs = parse_qs(parsed.query)
                role = (qs.get("role", ["player"])[0] or "player").strip().lower()
                raw_png, dl_name = generate_template_png(role)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "image/png")
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self.send_header("Content-Length", str(len(raw_png)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw_png)
                return

            if path == "/api/custom-sprites/download-mobile-zip":
                qs = parse_qs(parsed.query)
                cid = (qs.get("id", [""])[0] or "").strip()
                fnf_ver = (qs.get("fnf_version", ["0.8.0"])[0] or "0.8.0").strip()
                raw_zip, dl_name = build_custom_character_mobile_zip(cid, fnf_version=fnf_ver)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self.send_header("Content-Length", str(len(raw_zip)))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                self.wfile.write(raw_zip)
                return

            if path == "/api/custom-sprites":
                self._send_json({
                    "ok": True,
                    "customCharacters": load_custom_characters_registry(),
                    "characters": get_characters_with_custom_mods(),
                })
                return

            if path == "/api/bf-mix/chromatics":
                self._send_json({
                    "ok": True,
                    "chromatics": list_custom_chromatics(),
                    "voiceMixModes": VOICE_MIX_MODES,
                })
                return

            if path.startswith("/api/characters/") and path.endswith("/geometry"):
                cid = path[len("/api/characters/"):-len("/geometry")].strip("/")
                if "/" in cid or ".." in cid or not cid:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                self._send_json({"ok": True, "charId": cid, "geometry": get_character_geometry(cid)})
                return

            if path == "/api/tv-bezel":
                bp = ensure_tv_bezel_asset()
                self._serve_file(bp, content_type="image/png", allow_range=False)
                return

            if path.startswith("/api/characters/") and path.endswith("/preview"):
                cid = path[len("/api/characters/"):-len("/preview")].strip("/")
                if "/" in cid or ".." in cid or not cid:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                raw_img, ctype = get_character_preview_bytes(cid)
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(raw_img)))
                self.send_header("Cache-Control", "public, max-age=86400")
                self.end_headers()
                self.wfile.write(raw_img)
                return

            if path.startswith("/api/export-zip/file/"):
                import socket as _sock
                parts = path[len("/api/export-zip/file/"):].split("/", 1)
                tok = parts[0].strip() if parts else ""
                with EXPORTS_LOCK:
                    info = EXPORTS_CACHE.get(tok)
                if not info or not os.path.isfile(info["path"]):
                    self._send_error_json("El archivo ZIP expiró o no existe. Pulsa descargar de nuevo.", HTTPStatus.NOT_FOUND)
                    return
                zip_path = info["path"]
                dl_name = info["filename"]
                file_size = os.path.getsize(zip_path)
                try:
                    self.connection.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)
                except Exception:
                    pass

                # Full HTTP Range (206 Partial Content) support for fast resumable Android Chrome downloads
                range_hdr = self.headers.get("Range")
                start_byte = 0
                end_byte = file_size - 1
                status_code = HTTPStatus.OK
                if range_hdr and range_hdr.startswith("bytes="):
                    try:
                        spec = range_hdr[6:].split(",")[0].strip()
                        p0, p1 = spec.split("-", 1)
                        if p0:
                            start_byte = int(p0)
                            end_byte = int(p1) if p1 else (file_size - 1)
                        elif p1:
                            tail = int(p1)
                            start_byte = max(0, file_size - tail)
                            end_byte = file_size - 1
                        if 0 <= start_byte <= end_byte < file_size:
                            status_code = HTTPStatus.PARTIAL_CONTENT
                        else:
                            start_byte, end_byte = 0, file_size - 1
                    except Exception:
                        start_byte, end_byte = 0, file_size - 1

                send_len = (end_byte - start_byte) + 1
                self.send_response(status_code)
                self.send_header("Content-Type", "application/zip")
                self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                self.send_header("Accept-Ranges", "bytes")
                if status_code == HTTPStatus.PARTIAL_CONTENT:
                    self.send_header("Content-Range", f"bytes {start_byte}-{end_byte}/{file_size}")
                self.send_header("Content-Length", str(send_len))
                self.send_header("Cache-Control", "no-store")
                self.end_headers()
                try:
                    with open(zip_path, "rb") as f:
                        f.seek(start_byte)
                        rem = send_len
                        while rem > 0:
                            chunk = f.read(min(524288, rem))
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                            rem -= len(chunk)
                except (BrokenPipeError, ConnectionResetError):
                    pass
                return

            if path == "/api/export-android-zip":
                qs = parse_qs(parsed.query)
                sid = (qs.get("song_id", [""])[0] or "").strip() or None
                inc_vid = (qs.get("include_videos", ["1"])[0] != "0")
                lite_vid = (qs.get("lite_video", ["1"])[0] != "0")
                fnf_ver = (qs.get("fnf_version", ["0.8.0"])[0] or "0.8.0").strip()
                zip_path = None
                try:
                    zip_path, dl_name, stats = build_android_mod_zip(
                        song_id=sid,
                        include_videos=inc_vid,
                        lite_video=lite_vid,
                        fnf_version=fnf_ver,
                    )
                    file_size = os.path.getsize(zip_path)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                    self.send_header("Content-Length", str(file_size))
                    self.send_header("X-MiMusica-Songs", str(stats["songs"]))
                    self.send_header("X-MiMusica-SizeMB", str(stats["sizeMB"]))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with open(zip_path, "rb") as f:
                        while True:
                            chunk = f.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                except (FileNotFoundError, ValueError) as exc:
                    self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
                finally:
                    if zip_path and os.path.isfile(zip_path):
                        try:
                            os.remove(zip_path)
                        except OSError:
                            pass
                return

            if path == "/api/export-psych-zip":
                qs = parse_qs(parsed.query)
                sid = (qs.get("song_id", [""])[0] or "").strip() or None
                zip_path = None
                try:
                    zip_path, dl_name, stats = build_psych_mod_zip(song_id=sid)
                    file_size = os.path.getsize(zip_path)
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/zip")
                    self.send_header("Content-Disposition", f'attachment; filename="{dl_name}"')
                    self.send_header("Content-Length", str(file_size))
                    self.send_header("X-MiMusica-Songs", str(stats["songs"]))
                    self.send_header("X-MiMusica-SizeMB", str(stats["sizeMB"]))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    with open(zip_path, "rb") as f:
                        while True:
                            chunk = f.read(65536)
                            if not chunk:
                                break
                            self.wfile.write(chunk)
                except (FileNotFoundError, ValueError) as exc:
                    self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
                finally:
                    if zip_path and os.path.isfile(zip_path):
                        try:
                            os.remove(zip_path)
                        except OSError:
                            pass
                return

            if path == "/api/playlists":
                self._send_json({"ok": True, "playlists": load_playlists(), "modSongs": list_mod_songs()})
                return

            if path == "/api/mi-musica":
                self._send_json({"ok": True, "files": list_mi_musica_files()})
                return

            if path.startswith("/api/jobs/"):
                jid = path.split("/api/jobs/", 1)[1].strip("/")
                with JOBS_LOCK:
                    job = JOBS.get(jid)
                if not job:
                    self._send_error_json("Trabajo no encontrado", HTTPStatus.NOT_FOUND)
                else:
                    self._send_json({"ok": True, "job": job})
                return

            if path.startswith("/api/projects/") and path.endswith("/banner"):
                sid = path[len("/api/projects/"):-len("/banner")].strip("/")
                if "/" in sid or ".." in sid:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                p1 = os.path.join(MOD_DIR, "images", "freeplay", "albumRoll", f"mm-{sid}.png")
                p2 = os.path.join(PROJECTS_DIR, sid, "banner_preview.png")
                fpath = p1 if os.path.isfile(p1) else p2
                self._serve_file(fpath, content_type="image/png", allow_range=False)
                return

            if path.startswith("/api/projects/") and path.endswith("/video"):
                sid = path[len("/api/projects/"):-len("/video")].strip("/")
                if "/" in sid or ".." in sid:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                candidates = [
                    os.path.join(MOD_DIR, "videos", "videos", f"mm-{sid}.mp4"),
                    os.path.join(MOD_DIR, "videos", f"mm-{sid}.mp4"),
                    os.path.join(PROJECTS_DIR, sid, "source_video.mp4"),
                ]
                fpath = next((c for c in candidates if os.path.isfile(c)), "")
                if not fpath:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._serve_file(fpath, content_type="video/mp4", allow_range=True)
                return

            if path.startswith("/api/projects/"):
                sid = path.split("/api/projects/", 1)[1].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                proj = load_or_import_project(sid)
                self._send_json({"ok": True, "project": proj})
                return

            if path.startswith("/api/audio/"):
                parts = [p for p in path.split("/api/audio/", 1)[1].split("/") if p]
                if len(parts) != 2 or ".." in parts[0]:
                    self.send_error(HTTPStatus.BAD_REQUEST)
                    return
                sid, track = parts
                proj_dir = os.path.join(PROJECTS_DIR, sid)
                if track == "vocals":
                    fpath = os.path.join(proj_dir, "preview_vocals.ogg")
                elif track == "inst":
                    fpath = os.path.join(proj_dir, "preview_inst.ogg")
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return
                self._serve_file(fpath, content_type="audio/ogg", allow_range=True)
                return

            # Static web UI
            rel = "index.html" if path in ("", "/") else path.lstrip("/")
            if ".." in rel:
                self.send_error(HTTPStatus.FORBIDDEN)
                return
            full = os.path.join(WEB_DIR, rel)
            self._serve_file(full)
        except (ConnectionAbortedError, ConnectionResetError, BrokenPipeError):
            pass
        except FileNotFoundError as exc:
            self._send_error_json(str(exc), HTTPStatus.NOT_FOUND)
        except Exception as exc:
            traceback.print_exc()
            self._send_error_json(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_POST(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)

        try:
            if path == "/api/custom-sprites/create":
                import base64 as _b64
                body = self._read_json_body()
                def _dec_b64(val):
                    if not val:
                        return None
                    s = str(val)
                    if "," in s and s.lstrip().startswith("data:"):
                        s = s.split(",", 1)[1]
                    return _b64.b64decode(s)

                pose_map = None
                if isinstance(body.get("poseFiles"), dict):
                    pose_map = {k: _dec_b64(v) for k, v in body["poseFiles"].items() if v}

                entry = create_custom_character(
                    name=str(body.get("name") or "").strip(),
                    role=str(body.get("role") or "opponent").strip(),
                    mode=str(body.get("mode") or "template").strip(),
                    image_bytes=_dec_b64(body.get("imageBase64")),
                    xml_bytes=_dec_b64(body.get("xmlBase64")),
                    icon_bytes=_dec_b64(body.get("iconBase64")),
                    scale=float(body.get("scale", 1.0) or 1.0),
                    is_pixel=bool(body.get("isPixel", False)),
                    flip_x=body.get("flipX") if "flipX" in body else None,
                    icon_color=str(body.get("iconColor") or "#38bdf8"),
                    pose_files=pose_map,
                )
                self._send_json({
                    "ok": True,
                    "character": entry,
                    "customCharacters": load_custom_characters_registry(),
                    "characters": get_characters_with_custom_mods(),
                })
                return

            if path == "/api/custom-sprites/convert-psych":
                import base64 as _b64
                body = self._read_json_body()
                def _dec_b64_p(val):
                    if not val:
                        return None
                    s = str(val)
                    if "," in s and s.lstrip().startswith("data:"):
                        s = s.split(",", 1)[1]
                    return _b64.b64decode(s)

                entry = convert_psych_character_to_vslice(
                    psych_json_bytes=_dec_b64_p(body.get("psychJsonBase64")),
                    image_bytes=_dec_b64_p(body.get("imageBase64")),
                    xml_bytes=_dec_b64_p(body.get("xmlBase64")),
                    name=str(body.get("name") or "").strip(),
                    role=str(body.get("role") or "opponent").strip(),
                    icon_bytes=_dec_b64_p(body.get("iconBase64")),
                    scale_override=float(body["scale"]) if body.get("scale") is not None else None,
                    flip_x_override=bool(body["flipX"]) if "flipX" in body else None,
                    is_pixel_override=bool(body["isPixel"]) if "isPixel" in body else None,
                )
                self._send_json({
                    "ok": True,
                    "character": entry,
                    "customCharacters": load_custom_characters_registry(),
                    "characters": get_characters_with_custom_mods(),
                })
                return

            if path == "/api/custom-sprites/delete":
                body = self._read_json_body()
                cid = str(body.get("id") or "").strip()
                deleted = delete_custom_character(cid)
                self._send_json({
                    "ok": True,
                    "deleted": deleted,
                    "customCharacters": load_custom_characters_registry(),
                    "characters": get_characters_with_custom_mods(),
                })
                return

            if path == "/api/bf-mix/upload-chromatic":
                fname = os.path.basename(unquote(self.headers.get("X-Filename", "chromatic.wav")))
                cname = unquote(self.headers.get("X-Chromatic-Name", "")).strip()
                crole = re.sub(r"[^a-z]", "", (self.headers.get("X-Chromatic-Role", "any") or "any").lower())
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 350 * 1024 * 1024:
                    self._send_error_json("Archivo RVC / SoundFont / Chromatic inválido (máximo 350 MB).")
                    return
                raw_audio = self.rfile.read(length)
                entry = install_custom_chromatic(cname, raw_audio, orig_filename=fname, role=crole)
                self._send_json({
                    "ok": True,
                    "chromatic": entry,
                    "chromatics": list_custom_chromatics(),
                })
                return

            if path == "/api/assistant/chat":
                body = self._read_json_body()
                msg = str(body.get("message") or "").strip()
                diff = str(body.get("diff") or "hard").strip().lower()
                cur_sec = float(body.get("curSec") or 0.0)
                proj_payload = body.get("project") if isinstance(body.get("project"), dict) else None
                sid = str(body.get("songId") or "").strip()
                if proj_payload is None and sid and "/" not in sid and ".." not in sid:
                    try:
                        proj_payload = load_or_import_project(sid)
                    except Exception:
                        proj_payload = None
                res = handle_assistant_message(msg, project=proj_payload, diff=diff, cur_sec=cur_sec)
                self._send_json({"ok": True, **res})
                return

            if path == "/api/upload":
                fname = unquote(self.headers.get("X-Filename", "cancion.mp3"))
                fname = os.path.basename(fname)
                ext = os.path.splitext(fname)[1].lower()
                if ext not in AUDIO_EXTS:
                    self._send_error_json(f"Formato no soportado ({ext}). Usa MP3, WAV, OGG, FLAC o M4A.")
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 250 * 1024 * 1024:
                    self._send_error_json("Tamaño de archivo inválido.")
                    return
                os.makedirs(MI_MUSICA_DIR, exist_ok=True)
                dst = os.path.join(MI_MUSICA_DIR, fname)
                with open(dst, "wb") as out:
                    rem = length
                    while rem > 0:
                        chunk = self.rfile.read(min(65536, rem))
                        if not chunk:
                            break
                        out.write(chunk)
                        rem -= len(chunk)
                self._send_json({"ok": True, "filename": fname, "path": dst})
                return

            if path == "/api/import-mod-zip":
                import tempfile as _tf
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 850 * 1024 * 1024:
                    self._send_error_json("Tamaño de archivo ZIP inválido (máximo 850 MB).")
                    return
                tmp_fd, tmp_zip = _tf.mkstemp(prefix="mimusica_restore_", suffix=".zip")
                os.close(tmp_fd)
                try:
                    with open(tmp_zip, "wb") as out:
                        rem = length
                        while rem > 0:
                            chunk = self.rfile.read(min(131072, rem))
                            if not chunk:
                                break
                            out.write(chunk)
                            rem -= len(chunk)
                    stats = import_existing_android_zip(tmp_zip)
                    self._send_json({"ok": True, "stats": stats})
                finally:
                    try:
                        if os.path.isfile(tmp_zip):
                            os.remove(tmp_zip)
                    except OSError:
                        pass
                return

            if path == "/api/url/probe":
                body = self._read_json_body()
                url = body.get("url", "")
                info = probe_media_url(url)
                self._send_json({"ok": True, "info": info})
                return

            if path == "/api/jobs/process-url":
                body = self._read_json_body()
                url = str(body.get("url") or "").strip()
                if not url:
                    self._send_error_json("Pega una URL de YouTube o de audio válida.")
                    return
                title = str(body.get("title") or "").strip()
                artist = str(body.get("artist") or "").strip()
                settings = body.get("settings") or {}
                download_only = bool(body.get("downloadOnly", False))
                download_video = bool(body.get("downloadVideo", True))
                jid = start_url_process_job(url, title, artist, settings, download_only=download_only, download_video=download_video)
                self._send_json({"ok": True, "jobId": jid})
                return

            if path == "/api/modder/upload-stem":
                fname = os.path.basename(unquote(self.headers.get("X-Filename", "stem.ogg")))
                role = re.sub(r"[^a-z]", "", (self.headers.get("X-Stem-Role", "bf") or "bf").lower())
                token = re.sub(r"[^a-zA-Z0-9_-]", "", (self.headers.get("X-Modder-Token", "") or "")) or uuid.uuid4().hex[:10]
                if role not in ("inst", "bf", "opp"):
                    self._send_error_json("Rol de pista inválido (usa inst, bf u opp).")
                    return
                ext = os.path.splitext(fname)[1].lower()
                if ext not in AUDIO_EXTS:
                    self._send_error_json(f"Formato no soportado ({ext}). Usa MP3, WAV, OGG, FLAC o M4A.")
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 250 * 1024 * 1024:
                    self._send_error_json("Tamaño de archivo inválido.")
                    return
                stage_dir = os.path.join(PROJECTS_DIR, "_modder_staging", token)
                os.makedirs(stage_dir, exist_ok=True)
                dst = os.path.join(stage_dir, f"{role}{ext}")
                with open(dst, "wb") as out:
                    rem = length
                    while rem > 0:
                        chunk = self.rfile.read(min(65536, rem))
                        if not chunk:
                            break
                        out.write(chunk)
                        rem -= len(chunk)
                self._send_json({"ok": True, "token": token, "role": role, "filename": fname, "path": dst})
                return

            if path == "/api/jobs/process-modder":
                body = self._read_json_body()
                token = re.sub(r"[^a-zA-Z0-9_-]", "", str(body.get("token") or ""))
                if not token:
                    self._send_error_json("Sube primero tus pistas separadas (Voz BF y/o Voz Rival).")
                    return
                stage_dir = os.path.join(PROJECTS_DIR, "_modder_staging", token)
                if not os.path.isdir(stage_dir):
                    self._send_error_json("Sesión de pistas Modder no encontrada. Vuelve a subir los audios.")
                    return
                def _find_role(rname):
                    for fn in os.listdir(stage_dir):
                        if os.path.splitext(fn)[0] == rname:
                            return os.path.join(stage_dir, fn)
                    return None
                inst_p = _find_role("inst")
                bf_p = _find_role("bf")
                opp_p = _find_role("opp")
                if not bf_p and not opp_p:
                    self._send_error_json("Necesitas subir al menos la pista de Voz Boyfriend o Voz Rival.")
                    return
                title = str(body.get("title") or "Mi Mod FNF").strip() or "Mi Mod FNF"
                artist = str(body.get("artist") or "FNF Modder").strip() or "FNF Modder"
                settings = body.get("settings") or {}
                jid = start_modder_process_job(inst_p, bf_p, opp_p, title, artist, settings)
                self._send_json({"ok": True, "jobId": jid})
                return

            if path == "/api/jobs/process":
                body = self._read_json_body()
                filename = body.get("filename")
                if not filename:
                    self._send_error_json("Falta el nombre del archivo de audio.")
                    return
                safe_name = os.path.basename(filename)
                src_path = os.path.join(MI_MUSICA_DIR, safe_name)
                if not os.path.isfile(src_path):
                    self._send_error_json(f"Archivo no encontrado en Mi Musica: {safe_name}")
                    return
                title = body.get("title") or os.path.splitext(safe_name)[0]
                artist = body.get("artist") or "Mi Música"
                settings = body.get("settings") or {}
                jid = start_process_job(src_path, title, artist, settings)
                self._send_json({"ok": True, "jobId": jid})
                return

            if path == "/api/jobs/reanalyze":
                body = self._read_json_body()
                sid = body.get("songId")
                if not sid or "/" in sid or ".." in sid:
                    self._send_error_json("ID de canción inválido.")
                    return
                jid = start_reanalyze_job(sid, body)
                self._send_json({"ok": True, "jobId": jid})
                return

            if path == "/api/jobs/rebuild":
                body = self._read_json_body()
                sid = str(body.get("songId") or "").strip()
                if not sid or "/" in sid or ".." in sid:
                    self._send_error_json("ID de canción inválido.")
                    return
                jid = start_rebuild_job(sid, body)
                self._send_json({"ok": True, "jobId": jid})
                return

            if path.startswith("/api/projects/") and path.endswith("/rebuild"):
                sid = path[len("/api/projects/"):-len("/rebuild")].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                body = self._read_json_body()
                qs = parse_qs(parsed.query)
                chart_only = (qs.get("chartOnly", ["0"])[0] == "1") or bool(body.get("chartOnly", False))
                proj = rebuild_project(sid, body, chart_only=chart_only)
                self._send_json({"ok": True, "project": proj})
                return

            if path == "/api/export-zip/start":
                body = self._read_json_body()
                kind = str(body.get("kind") or "android").strip().lower()
                job_id = start_zip_export_job(kind, body)
                self._send_json({"ok": True, "jobId": job_id})
                return

            if path.startswith("/api/projects/") and path.endswith("/banner/upload"):
                sid = path[len("/api/projects/"):-len("/banner/upload")].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 25 * 1024 * 1024:
                    self._send_error_json("Imagen demasiado grande (máx 25 MB).")
                    return
                proj_dir = os.path.join(PROJECTS_DIR, sid)
                proj_path = os.path.join(proj_dir, "project.json")
                if not os.path.isfile(proj_path):
                    self._send_error_json("Proyecto no encontrado", HTTPStatus.NOT_FOUND)
                    return
                raw_img = self.rfile.read(length)
                tmp_in = os.path.join(proj_dir, "_banner_upload.bin")
                with open(tmp_in, "wb") as f:
                    f.write(raw_img)
                from PIL import Image
                im = Image.open(tmp_in).convert("RGBA")
                im.save(os.path.join(proj_dir, "banner_source.png"), "PNG")
                try:
                    os.remove(tmp_in)
                except OSError:
                    pass
                proj = json.load(open(proj_path, "r", encoding="utf-8"))
                bcfg = dict(proj.get("banner") or {})
                bcfg["customColors"] = False  # Re-extract dominant colors from uploaded image!
                binfo = generate_song_album_assets(sid, proj.get("title", sid), proj.get("artist", "Mi Música"), banner_cfg=bcfg)
                proj["banner"] = binfo
                with open(proj_path, "w", encoding="utf-8") as f:
                    json.dump(proj, f, indent=2, ensure_ascii=False)
                self._send_json({"ok": True, "banner": binfo})
                return

            if path.startswith("/api/projects/") and path.endswith("/banner/update"):
                sid = path[len("/api/projects/"):-len("/banner/update")].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                body = self._read_json_body()
                proj_dir = os.path.join(PROJECTS_DIR, sid)
                proj_path = os.path.join(proj_dir, "project.json")
                if not os.path.isfile(proj_path):
                    self._send_error_json("Proyecto no encontrado", HTTPStatus.NOT_FOUND)
                    return
                proj = json.load(open(proj_path, "r", encoding="utf-8"))
                bcfg = dict(proj.get("banner") or {})
                bcfg.update({
                    "title": str(body.get("title") or proj.get("title") or sid).strip(),
                    "subtitle": str(body.get("subtitle") or proj.get("artist") or "MI MÚSICA").strip(),
                    "primaryColor": body.get("primaryColor") or bcfg.get("primaryColor"),
                    "secondaryColor": body.get("secondaryColor") or bcfg.get("secondaryColor"),
                    "bgColor": body.get("bgColor") or bcfg.get("bgColor"),
                    "customColors": bool(body.get("customColors", True)),
                })
                binfo = generate_song_album_assets(sid, proj.get("title", sid), proj.get("artist", "Mi Música"), banner_cfg=bcfg)
                proj["banner"] = binfo
                with open(proj_path, "w", encoding="utf-8") as f:
                    json.dump(proj, f, indent=2, ensure_ascii=False)
                self._send_json({"ok": True, "banner": binfo})
                return

            if path.startswith("/api/projects/") and path.endswith("/lyrics/fetch"):
                sid = path[len("/api/projects/"):-len("/lyrics/fetch")].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                body = self._read_json_body()
                proj_dir = os.path.join(PROJECTS_DIR, sid)
                proj_path = os.path.join(proj_dir, "project.json")
                if not os.path.isfile(proj_path):
                    self._send_error_json("Proyecto no encontrado", HTTPStatus.NOT_FOUND)
                    return
                proj = json.load(open(proj_path, "r", encoding="utf-8"))
                q_title = str(body.get("title") or proj.get("rawTitle") or proj.get("title") or sid).strip()
                q_artist = str(body.get("artist") or proj.get("artist") or "").strip()
                # Load vocal env if cached for precision offset alignment!
                voc_env = None
                w_words = None
                ref_npz = os.path.join(proj_dir, "refiner_v4.npz")
                v3_meta = os.path.join(proj_dir, "neural_cache_v3.json")
                if os.path.isfile(ref_npz):
                    import numpy as np
                    z4 = np.load(ref_npz)
                    if "ref_p_voice" in z4:
                        voc_env = z4["ref_p_voice"]
                if os.path.isfile(v3_meta):
                    w_words = (json.load(open(v3_meta, "r", encoding="utf-8")) or {}).get("whisper_words")
                res = fetch_exact_lyrics(
                    title=q_title,
                    artist=q_artist,
                    duration_s=float(proj.get("totalDuration", proj.get("duration", 180.0))),
                    vocal_env_100=voc_env,
                    whisper_words=w_words,
                    trim_start=float(proj.get("trimStart", 0.0)),
                    dur_s=float(proj.get("duration", 180.0)),
                )
                lines = res.get("lines") or []
                if lines:
                    proj["syncedLyrics"] = lines
                    proj["lyricsSource"] = res.get("source", "lrclib_synced")
                    proj["lrcText"] = res.get("lrcText") or lines_to_lrc_text(lines)
                    export_synced_lyrics_json(sid, lines, proj.get("sections") or [])
                    chart = load_merged_chart(sid)
                    if chart:
                        export_mod_package(
                            sid, proj.get("title", sid), proj.get("artist", "Mi Música"),
                            float(proj.get("bpm", 120.0)), chart, proj.get("sections") or [],
                            proj.get("settings") or {}, fast_bursts=proj.get("fastBursts"),
                            synced_lyrics=lines, banner_cfg=proj.get("banner"),
                        )
                    with open(proj_path, "w", encoding="utf-8") as f:
                        json.dump(proj, f, indent=2, ensure_ascii=False)
                self._send_json({"ok": True, **res})
                return

            if path.startswith("/api/projects/") and (path.endswith("/lyrics/save") or path.endswith("/lyrics/import-url")):
                is_url_import = path.endswith("/lyrics/import-url")
                suffix = "/lyrics/import-url" if is_url_import else "/lyrics/save"
                sid = path[len("/api/projects/"):-len(suffix)].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                body = self._read_json_body()
                proj_dir = os.path.join(PROJECTS_DIR, sid)
                proj_path = os.path.join(proj_dir, "project.json")
                if not os.path.isfile(proj_path):
                    self._send_error_json("Proyecto no encontrado", HTTPStatus.NOT_FOUND)
                    return
                proj = json.load(open(proj_path, "r", encoding="utf-8"))
                if is_url_import:
                    url = str(body.get("url") or "").strip()
                    raw_txt = fetch_lyrics_from_url(url)
                    force_realign = True
                else:
                    raw_txt = str(body.get("lrcText") or "")
                    force_realign = bool(body.get("forceRealign", False))

                voc_env = None
                w_words = None
                ref_npz = os.path.join(proj_dir, "refiner_v4.npz")
                v3_meta = os.path.join(proj_dir, "neural_cache_v3.json")
                if os.path.isfile(ref_npz):
                    import numpy as np
                    z4 = np.load(ref_npz)
                    if "ref_p_voice" in z4:
                        voc_env = z4["ref_p_voice"]
                if os.path.isfile(v3_meta):
                    w_words = (json.load(open(v3_meta, "r", encoding="utf-8")) or {}).get("whisper_words")

                lines, matched_anchors = parse_or_align_user_lyrics(
                    raw_txt,
                    vocal_env_100=voc_env,
                    whisper_words=w_words,
                    dur_s=float(proj.get("duration", 180.0)),
                    force_realign=force_realign,
                )
                proj["syncedLyrics"] = lines
                proj["lyricsSource"] = "url_aligned" if is_url_import else "manual"
                proj["lrcText"] = lines_to_lrc_text(lines)
                with open(proj_path, "w", encoding="utf-8") as f:
                    json.dump(proj, f, indent=2, ensure_ascii=False)

                apply_turns = bool(body.get("applyTurns", False))
                has_sp_tags = any(bool(ln.get("speaker")) for ln in lines)
                is_rap_proj = bool((proj.get("analysisInfo") or {}).get("rapBattleMode", False))
                sections_updated = False
                updated_proj = None
                if apply_turns and (has_sp_tags or is_rap_proj) and lines and os.path.isfile(os.path.join(proj_dir, "stems", "vocals.wav")):
                    try:
                        updated_proj = rebuild_project(sid, {
                            "title": proj.get("title", sid),
                            "artist": proj.get("artist", "Mi Música"),
                            "bpm": proj.get("bpm", 120.0),
                            "settings": proj.get("settings") or {},
                            "trimStart": proj.get("trimStart", 0.0),
                            "trimEnd": proj.get("trimEnd", proj.get("duration", 180.0)),
                            "reanalyzeSections": True,
                        }, chart_only=False)
                        sections_updated = True
                    except Exception as exc_rb:
                        print(f"[Lyrics->Turns] Aviso re-analizando turnos: {exc_rb}")

                if not sections_updated:
                    export_synced_lyrics_json(sid, lines, proj.get("sections") or [])
                    chart = load_merged_chart(sid)
                    if chart:
                        export_mod_package(
                            sid, proj.get("title", sid), proj.get("artist", "Mi Música"),
                            float(proj.get("bpm", 120.0)), chart, proj.get("sections") or [],
                            proj.get("settings") or {}, fast_bursts=proj.get("fastBursts"),
                            synced_lyrics=lines, banner_cfg=proj.get("banner"),
                        )

                self._send_json({
                    "ok": True,
                    "count": len(lines),
                    "matchedAnchors": int(matched_anchors),
                    "lines": lines,
                    "lrcText": proj["lrcText"],
                    "sectionsUpdated": sections_updated,
                    "project": updated_proj,
                })
                return

            if path.startswith("/api/projects/") and path.endswith("/video/attach-url"):
                sid = path[len("/api/projects/"):-len("/video/attach-url")].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                body = self._read_json_body()
                url = str(body.get("url") or "").strip()
                if not url:
                    self._send_error_json("Pega una URL de YouTube válida.")
                    return
                jid = start_video_attach_job(sid, url)
                self._send_json({"ok": True, "jobId": jid})
                return

            if path.startswith("/api/projects/") and path.endswith("/video/upload"):
                sid = path[len("/api/projects/"):-len("/video/upload")].strip("/")
                if "/" in sid or ".." in sid:
                    self._send_error_json("ID inválido")
                    return
                length = int(self.headers.get("Content-Length", "0") or "0")
                if length <= 0 or length > 300 * 1024 * 1024:
                    self._send_error_json("Video inválido o mayor a 300 MB.")
                    return
                proj_dir = os.path.join(PROJECTS_DIR, sid)
                proj_path = os.path.join(proj_dir, "project.json")
                if not os.path.isfile(proj_path):
                    self._send_error_json("Proyecto no encontrado", HTTPStatus.NOT_FOUND)
                    return
                raw_vid = os.path.join(proj_dir, "source_video.mp4")
                with open(raw_vid, "wb") as out_f:
                    rem = length
                    while rem > 0:
                        chunk = self.rfile.read(min(65536, rem))
                        if not chunk:
                            break
                        out_f.write(chunk)
                        rem -= len(chunk)
                proj = json.load(open(proj_path, "r", encoding="utf-8"))
                t0 = float(proj.get("trimStart", 0.0))
                t1 = float(proj.get("trimEnd", proj.get("totalDuration", 0.0)))
                transcode_video_for_tvhead(raw_vid, sid, trim_start=t0, trim_end=t1)
                cfg = dict(proj.get("settings") or {})
                cfg["tvHeadEnabled"] = True
                proj["settings"] = cfg
                proj["hasVideo"] = True
                chart = load_merged_chart(sid)
                if chart:
                    export_mod_package(
                        sid, proj.get("title", sid), proj.get("artist", "Mi Música"),
                        float(proj.get("bpm", 120.0)), chart, proj.get("sections") or [],
                        cfg, fast_bursts=proj.get("fastBursts"),
                        synced_lyrics=proj.get("syncedLyrics"), banner_cfg=proj.get("banner"),
                    )
                with open(proj_path, "w", encoding="utf-8") as f:
                    json.dump(proj, f, indent=2, ensure_ascii=False)
                self._send_json({"ok": True, "hasVideo": True})
                return

            if path == "/api/playlists":
                body = self._read_json_body()
                pl, all_pls = upsert_playlist(body)
                self._send_json({"ok": True, "playlist": pl, "playlists": all_pls})
                return

            if path == "/api/playlists/reorder":
                body = self._read_json_body()
                order = body.get("ids") or []
                all_pls = reorder_playlists(order)
                self._send_json({"ok": True, "playlists": all_pls})
                return

            if path == "/api/mod/reorder":
                body = self._read_json_body()
                songs = body.get("songs", [])
                if not isinstance(songs, list):
                    self._send_error_json("Lista inválida")
                    return
                write_level_songs(songs)
                self._send_json({"ok": True, "modSongs": list_mod_songs()})
                return

            self._send_error_json("Ruta no encontrada", HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            self._send_error_json(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)

    def do_DELETE(self):
        parsed = urlparse(self.path)
        path = unquote(parsed.path)
        try:
            if path.startswith("/api/projects/") and path.endswith("/video"):
                sid = path[len("/api/projects/"):-len("/video")].strip("/")
                if "/" in sid or ".." in sid or not sid:
                    self._send_error_json("ID inválido")
                    return
                for vp in (
                    os.path.join(MOD_DIR, "videos", "videos", f"mm-{sid}.mp4"),
                    os.path.join(MOD_DIR, "videos", f"mm-{sid}.mp4"),
                    os.path.join(PROJECTS_DIR, sid, "source_video.mp4"),
                ):
                    if os.path.isfile(vp):
                        try:
                            os.remove(vp)
                        except OSError:
                            pass
                proj_path = os.path.join(PROJECTS_DIR, sid, "project.json")
                if os.path.isfile(proj_path):
                    proj = json.load(open(proj_path, "r", encoding="utf-8"))
                    proj["hasVideo"] = False
                    chart = load_merged_chart(sid)
                    if chart:
                        export_mod_package(
                            sid, proj.get("title", sid), proj.get("artist", "Mi Música"),
                            float(proj.get("bpm", 120.0)), chart, proj.get("sections") or [],
                            proj.get("settings") or {}, fast_bursts=proj.get("fastBursts"),
                            synced_lyrics=proj.get("syncedLyrics"), banner_cfg=proj.get("banner"),
                        )
                    with open(proj_path, "w", encoding="utf-8") as f:
                        json.dump(proj, f, indent=2, ensure_ascii=False)
                self._send_json({"ok": True, "hasVideo": False})
                return

            if path.startswith("/api/playlists/"):
                pid = path.split("/api/playlists/", 1)[1].strip("/")
                if "/" in pid or ".." in pid or not pid:
                    self._send_error_json("ID de playlist inválido")
                    return
                all_pls = delete_playlist(pid)
                self._send_json({"ok": True, "playlists": all_pls})
                return

            if path.startswith("/api/mod/songs/"):
                sid = path.split("/api/mod/songs/", 1)[1].strip("/")
                if "/" in sid or ".." in sid or not sid:
                    self._send_error_json("ID inválido")
                    return
                qs = parse_qs(parsed.query)
                del_proj = qs.get("deleteProject", ["0"])[0] == "1"
                delete_mod_song(sid, delete_project=del_proj)
                self._send_json({"ok": True, "modSongs": list_mod_songs()})
                return
            self._send_error_json("Ruta no encontrada", HTTPStatus.NOT_FOUND)
        except ValueError as exc:
            self._send_error_json(str(exc), HTTPStatus.BAD_REQUEST)
        except Exception as exc:
            traceback.print_exc()
            self._send_error_json(str(exc), HTTPStatus.INTERNAL_SERVER_ERROR)


class ReusableThreadingHTTPServer(ThreadingHTTPServer):
    allow_reuse_address = True


def find_free_port(preferred: int = 8765, host: str = "127.0.0.1") -> int:
    for port in range(preferred, preferred + 15):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return port
            except OSError:
                continue
    return preferred


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser(description="FNF MiMusica Studio Local / Cloud Server")
    parser.add_argument("--host", type=str, default="", help="Host bind (ej. 127.0.0.1 o 0.0.0.0)")
    parser.add_argument("--port", type=int, default=int(os.environ.get("FNF_PORT", "8765")))
    parser.add_argument("--open", action="store_true", help="Abrir navegador automáticamente")
    parser.add_argument("--cloud", action="store_true", help="Modo Nube / Google Colab (escucha en 0.0.0.0)")
    args = parser.parse_args()

    if args.cloud:
        os.environ["FNF_CLOUD_MODE"] = "1"
    bind_host = args.host.strip() or ("0.0.0.0" if args.cloud else os.environ.get("FNF_HOST", "127.0.0.1"))

    port = find_free_port(args.port, host=bind_host)
    url = f"http://127.0.0.1:{port}"
    server = ReusableThreadingHTTPServer((bind_host, port), StudioHandler)
    rt = get_runtime_info()
    print(f"====================================================")
    print(f"  FNF MiMusica Studio v10.0 activo en: {url} (bind {bind_host}:{port})")
    print(f"  Motor IA:          {rt['device']}")
    print(f"  Modo Nube/Móvil:   {'SI (Google Colab / Cloud)' if (args.cloud or rt['isCloud']) else 'PC Local'}")
    print(f"  Carpeta de musica: {MI_MUSICA_DIR}")
    print(f"  Mod destino:       {MOD_DIR}")
    print(f"  (Deja esta ventana abierta mientras usas el editor)")
    print(f"====================================================")
    sys.stdout.flush()

    if args.open and not args.cloud:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando FNF MiMusica Studio...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
