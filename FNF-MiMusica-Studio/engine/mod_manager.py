import json
import os
import shutil
import subprocess
import numpy as np
import soundfile as sf

from .config import MOD_DIR, PROJECTS_DIR, MI_MUSICA_DIR, AUDIO_EXTS, DEFAULT_SETTINGS, SR
from .analyzer import build_waveform_peaks


def list_mi_musica_files():
    os.makedirs(MI_MUSICA_DIR, exist_ok=True)
    items = []
    for fn in sorted(os.listdir(MI_MUSICA_DIR)):
        ext = os.path.splitext(fn)[1].lower()
        if ext in AUDIO_EXTS:
            full = os.path.join(MI_MUSICA_DIR, fn)
            items.append({
                "filename": fn,
                "size_mb": round(os.path.getsize(full) / (1024 * 1024), 2),
                "path": full,
            })
    return items


def read_level_songs():
    level_path = os.path.join(MOD_DIR, "data", "levels", "mimusica.json")
    if not os.path.exists(level_path):
        return []
    data = json.load(open(level_path, "r", encoding="utf-8"))
    return list(data.get("songs", []))


def write_level_songs(song_ids: list):
    level_path = os.path.join(MOD_DIR, "data", "levels", "mimusica.json")
    if not os.path.exists(level_path):
        return
    data = json.load(open(level_path, "r", encoding="utf-8"))
    data["songs"] = list(song_ids)
    with open(level_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def list_mod_songs():
    level_order = read_level_songs()
    songs_data_root = os.path.join(MOD_DIR, "data", "songs")
    found = set(level_order)
    if os.path.isdir(songs_data_root):
        for name in os.listdir(songs_data_root):
            if os.path.isdir(os.path.join(songs_data_root, name)):
                found.add(name)

    ordered = [s for s in level_order if s in found] + sorted(found - set(level_order))
    result = []
    for sid in ordered:
        meta_p = os.path.join(songs_data_root, sid, f"{sid}-metadata.json")
        chart_p = os.path.join(songs_data_root, sid, f"{sid}-chart.json")
        erect_chart_p = os.path.join(songs_data_root, sid, f"{sid}-chart-erect.json")
        if not os.path.exists(meta_p):
            continue
        meta = json.load(open(meta_p, "r", encoding="utf-8"))
        bpm = 120.0
        tc = meta.get("timeChanges", [])
        if tc:
            bpm = float(tc[0].get("bpm", 120.0))
        hard_count = 0
        if os.path.exists(chart_p):
            ch = json.load(open(chart_p, "r", encoding="utf-8"))
            hard_count = len(ch.get("notes", {}).get("hard", []))
        erect_count = 0
        nightmare_count = 0
        has_erect = os.path.exists(erect_chart_p)
        if has_erect:
            ech = json.load(open(erect_chart_p, "r", encoding="utf-8"))
            erect_count = len(ech.get("notes", {}).get("erect", []))
            nightmare_count = len(ech.get("notes", {}).get("nightmare", []))

        proj_dir = os.path.join(PROJECTS_DIR, sid)
        proj_json_p = os.path.join(proj_dir, "project.json")
        dur_s = 0.0
        if os.path.isfile(proj_json_p):
            try:
                pj = json.load(open(proj_json_p, "r", encoding="utf-8"))
                dur_s = float(pj.get("duration") or pj.get("totalDuration") or 0.0)
            except Exception:
                dur_s = 0.0
        if dur_s <= 0.0 and os.path.exists(chart_p):
            try:
                h_arr = ch.get("notes", {}).get("hard", [])
                if h_arr:
                    dur_s = max(float(n.get("t", 0.0)) + float(n.get("l", 0.0)) for n in h_arr) / 1000.0 + 3.0
            except Exception:
                dur_s = 0.0

        has_stems = (
            os.path.exists(os.path.join(proj_dir, "stems", "vocals.wav"))
            and os.path.exists(os.path.join(proj_dir, "stems", "no_vocals.wav"))
        )
        has_video = os.path.isfile(os.path.join(MOD_DIR, "videos", "videos", f"mm-{sid}.mp4"))
        has_banner = os.path.isfile(os.path.join(MOD_DIR, "images", "freeplay", "albumRoll", f"mm-{sid}.png"))
        result.append({
            "id": sid,
            "title": meta.get("songName", sid),
            "artist": meta.get("artist", ""),
            "bpm": bpm,
            "duration": round(dur_s, 1),
            "stage": meta.get("playData", {}).get("stage", "mainStageErect"),
            "inWeek": sid in level_order,
            "hardNotes": hard_count,
            "erectNotes": erect_count,
            "nightmareNotes": nightmare_count,
            "hasErect": has_erect,
            "hasVideo": has_video,
            "hasBanner": has_banner,
            "editableStems": has_stems,
        })
    return result


def delete_mod_song(song_id: str, delete_project: bool = False):
    songs = [s for s in read_level_songs() if s != song_id]
    write_level_songs(songs)

    for rel in [
        os.path.join("data", "songs", song_id),
        os.path.join("songs", song_id),
    ]:
        p = os.path.join(MOD_DIR, rel)
        if os.path.isdir(p):
            shutil.rmtree(p, ignore_errors=True)

    hxc = os.path.join(MOD_DIR, "scripts", "songs", f"{song_id}.hxc")
    if os.path.exists(hxc):
        try:
            os.remove(hxc)
        except OSError:
            pass

    if delete_project:
        proj = os.path.join(PROJECTS_DIR, song_id)
        if os.path.isdir(proj):
            shutil.rmtree(proj, ignore_errors=True)


def _infer_sections_from_chart(chart_json: dict, dur_s: float):
    """Build visual section blocks for an existing mod song from its Hard notes."""
    hard = chart_json.get("notes", {}).get("hard", [])
    if not hard:
        return [{"id": "sec_1", "t0": 0.0, "t1": round(dur_s, 2), "type": "silence", "intensity": 0}]

    step = 0.5
    n_bins = max(2, int(np.ceil(dur_s / step)))
    bf_cnt = np.zeros(n_bins, dtype=int)
    op_cnt = np.zeros(n_bins, dtype=int)
    for n in hard:
        b = min(n_bins - 1, max(0, int(float(n["t"]) / 1000.0 / step)))
        if n["d"] < 4:
            bf_cnt[b] += 1
        else:
            op_cnt[b] += 1

    # Classify each 0.5s bin
    labels = []
    for k in range(n_bins):
        b, o = bf_cnt[k], op_cnt[k]
        if b > 0 and o > 0:
            labels.append("duet")
        elif b > 0:
            labels.append("bf")
        elif o > 0:
            labels.append("opp")
        else:
            labels.append("silence")

    # Fill 1-bin (0.5s) gaps inside active singing
    for k in range(1, n_bins - 1):
        if labels[k] == "silence" and labels[k - 1] != "silence" and labels[k - 1] == labels[k + 1]:
            labels[k] = labels[k - 1]

    blocks = []
    cur = labels[0]
    s0 = 0
    for k in range(1, n_bins):
        if labels[k] != cur:
            t0 = round(s0 * step, 2)
            t1 = round(min(dur_s, k * step), 2)
            blocks.append({"t0": t0, "t1": t1, "type": cur, "intensity": 3 if cur == "duet" else (0 if cur == "silence" else 2)})
            s0 = k
            cur = labels[k]
    blocks.append({"t0": round(s0 * step, 2), "t1": round(dur_s, 2), "type": cur, "intensity": 3 if cur == "duet" else (0 if cur == "silence" else 2)})

    # Long non-vocal gaps >= 6s in middle -> mark as disco preview
    for b in blocks:
        if b["type"] == "silence" and b["t0"] >= 15.0 and (b["t1"] - b["t0"]) >= 6.0 and b["t1"] < dur_s - 4.0:
            b["type"] = "disco"
            b["intensity"] = 3

    for i, b in enumerate(blocks):
        b["id"] = f"sec_{i + 1}"
    return blocks


def load_merged_chart(song_id: str):
    """Load base chart (easy/normal/hard) and merge erect variation chart (erect/nightmare) if present."""
    song_dir = os.path.join(MOD_DIR, "data", "songs", song_id)
    chart_path = os.path.join(song_dir, f"{song_id}-chart.json")
    erect_path = os.path.join(song_dir, f"{song_id}-chart-erect.json")
    if not os.path.exists(chart_path):
        return None
    chart_json = json.load(open(chart_path, "r", encoding="utf-8"))
    if os.path.exists(erect_path):
        ech = json.load(open(erect_path, "r", encoding="utf-8"))
        notes = dict(chart_json.get("notes") or {})
        enotes = ech.get("notes") or {}
        if "erect" in enotes:
            notes["erect"] = enotes["erect"]
        if "nightmare" in enotes:
            notes["nightmare"] = enotes["nightmare"]
        chart_json["notes"] = notes

        sp = dict(chart_json.get("scrollSpeed") or {})
        esp = ech.get("scrollSpeed") or {}
        if "erect" in esp:
            sp["erect"] = esp["erect"]
        if "nightmare" in esp:
            sp["nightmare"] = esp["nightmare"]
        chart_json["scrollSpeed"] = sp
    return chart_json


def load_or_import_project(song_id: str):
    """Load full project data for the Studio UI; auto-wraps already-installed mod songs too!"""
    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    proj_json_path = os.path.join(proj_dir, "project.json")
    meta_path = os.path.join(MOD_DIR, "data", "songs", song_id, f"{song_id}-metadata.json")
    mod_audio_dir = os.path.join(MOD_DIR, "songs", song_id)

    chart_json = load_merged_chart(song_id)
    meta_json = json.load(open(meta_path, "r", encoding="utf-8")) if os.path.exists(meta_path) else None

    if os.path.exists(proj_json_path):
        proj = json.load(open(proj_json_path, "r", encoding="utf-8"))
        proj["editableStems"] = (
            os.path.exists(os.path.join(proj_dir, "stems", "vocals.wav"))
            and os.path.exists(os.path.join(proj_dir, "stems", "no_vocals.wav"))
        )
        proj["hasVideo"] = os.path.isfile(os.path.join(MOD_DIR, "videos", "videos", f"mm-{song_id}.mp4"))
        proj["chart"] = chart_json
        return proj

    # Auto-create lightweight viewer/wrapper for pre-existing mod songs (e.g. i-cant-fix-you)
    if not meta_json or not chart_json:
        raise FileNotFoundError(f"Canción no encontrada: {song_id}")

    os.makedirs(proj_dir, exist_ok=True)
    inst_ogg = os.path.join(mod_audio_dir, "Inst.ogg")
    bf_ogg = os.path.join(mod_audio_dir, "Voices-bf.ogg")
    dad_ogg = os.path.join(mod_audio_dir, "Voices-dad.ogg")

    prev_inst = os.path.join(proj_dir, "preview_inst.ogg")
    prev_voc = os.path.join(proj_dir, "preview_vocals.ogg")

    if os.path.exists(inst_ogg) and not os.path.exists(prev_inst):
        shutil.copy2(inst_ogg, prev_inst)

    if os.path.exists(bf_ogg) and os.path.exists(dad_ogg) and not os.path.exists(prev_voc):
        subprocess.run(
            [
                "ffmpeg", "-y", "-v", "error",
                "-i", bf_ogg, "-i", dad_ogg,
                "-filter_complex", "amix=inputs=2:duration=longest:normalize=0",
                "-c:a", "libvorbis", "-q:a", "5",
                prev_voc,
            ],
            check=True,
        )

    # Decode quick peaks from preview_inst & preview_voc
    def decode_quick(path):
        wav_tmp = path + ".tmp.wav"
        subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", path, "-ar", "11025", "-ac", "2", wav_tmp], check=True)
        arr, sr = sf.read(wav_tmp, dtype="float32")
        os.remove(wav_tmp)
        return arr, sr

    inst_arr, sr_q = decode_quick(prev_inst)
    voc_arr, _ = decode_quick(prev_voc)
    dur_s = round(len(inst_arr) / sr_q, 3)
    peaks = build_waveform_peaks(voc_arr, inst_arr, n_bins=1200)
    bpm = float(meta_json.get("timeChanges", [{"bpm": 120.0}])[0].get("bpm", 120.0))
    sections = _infer_sections_from_chart(chart_json, dur_s)

    settings = dict(DEFAULT_SETTINGS)
    play_data = meta_json.get("playData", {}) or {}
    chars_m = play_data.get("characters", {}) or {}
    settings["stage"] = play_data.get("stage", "mainStageErect")
    settings["playerChar"] = str(chars_m.get("player") or "bf")
    settings["opponentChar"] = str(chars_m.get("opponent") or "dad")
    settings["gfChar"] = str(chars_m.get("girlfriend") or "gf")
    settings["scrollSpeed"] = chart_json.get("scrollSpeed", DEFAULT_SETTINGS["scrollSpeed"])

    proj = {
        "id": song_id,
        "title": meta_json.get("songName", song_id),
        "artist": meta_json.get("artist", ""),
        "bpm": bpm,
        "totalDuration": dur_s,
        "duration": dur_s,
        "trimStart": 0.0,
        "trimEnd": dur_s,
        "sections": sections,
        "settings": settings,
        "peaks": peaks,
        "editableStems": False,
        "importedFromMod": True,
    }
    with open(proj_json_path, "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=2, ensure_ascii=False)
    proj["chart"] = chart_json
    return proj
