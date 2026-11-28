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
from urllib.parse import urlparse, parse_qs, unquote

from engine.config import (
    MI_MUSICA_DIR,
    MOD_DIR,
    PROJECTS_DIR,
    WEB_DIR,
    STAGES,
    AUDIO_EXTS,
    ensure_dirs,
)
from engine.mod_manager import (
    list_mi_musica_files,
    list_mod_songs,
    write_level_songs,
    delete_mod_song,
    load_or_import_project,
)
from engine.pipeline import process_new_song, rebuild_project
from engine.url_importer import probe_media_url, download_audio_from_url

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


def start_url_process_job(url: str, title: str, artist: str, settings: dict, download_only: bool = False):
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

            mp3_path, det_title, det_artist = download_audio_from_url(
                url, preferred_title=title, progress_cb=on_dl_prog
            )
            final_title = (title or "").strip() or det_title
            final_artist = (artist or "").strip() or det_artist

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
                # Map AI pipeline 0..100 into 18..100 cleanly after download!
                scaled = 18 + int(float(pct) * 0.82)
                update_job(job_id, percent=min(99, scaled), stage=str(msg))

            proj = process_new_song(
                src_path=mp3_path,
                title=final_title,
                artist=final_artist,
                settings=settings,
                progress_cb=on_ai_prog,
            )
            update_job(
                job_id,
                status="done",
                percent=100,
                stage="¡Descargada e integrada en FNF (Easy → Nightmare)!",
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


def start_reanalyze_job(song_id: str, payload: dict):
    job_id = uuid.uuid4().hex[:10]
    with JOBS_LOCK:
        JOBS[job_id] = {
            "id": job_id,
            "status": "running",
            "percent": 5,
            "stage": "Iniciando análisis neuronal IA v5 (5 dificultades)...",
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
                stage="¡Re-analizado con IA v5 (Easy → Nightmare) y guardado en el mod!",
                songId=proj["id"],
            )
        except Exception as exc:
            traceback.print_exc()
            update_job(
                job_id,
                status="error",
                stage="Error al re-analizar con IA v5",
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
                    "stages": STAGES,
                    "miMusica": list_mi_musica_files(),
                    "modSongs": list_mod_songs(),
                    "activeJobs": active,
                })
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
                jid = start_url_process_job(url, title, artist, settings, download_only=download_only)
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


def find_free_port(preferred: int = 8765) -> int:
    for port in range(preferred, preferred + 15):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                continue
    return preferred


def main():
    ensure_dirs()
    parser = argparse.ArgumentParser(description="FNF MiMusica Studio Local Server")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--open", action="store_true", help="Abrir navegador automáticamente")
    args = parser.parse_args()

    port = find_free_port(args.port)
    url = f"http://127.0.0.1:{port}"
    server = ThreadingHTTPServer(("127.0.0.1", port), StudioHandler)
    print(f"====================================================")
    print(f"  FNF MiMusica Studio activo en: {url}")
    print(f"  Carpeta de musica: {MI_MUSICA_DIR}")
    print(f"  Mod destino:       {MOD_DIR}")
    print(f"  (Deja esta ventana abierta mientras usas el editor)")
    print(f"====================================================")
    sys.stdout.flush()

    if args.open:
        threading.Timer(0.7, lambda: webbrowser.open(url)).start()

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nCerrando FNF MiMusica Studio...")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
