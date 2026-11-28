import json
import os
import shutil

from .config import MOD_DIR, PROJECTS_DIR, DEFAULT_SETTINGS, ALL_DIFFS, SR, slugify_song_id
from .mod_manager import load_merged_chart
from .analyzer import (
    separate_stems,
    load_stems,
    slice_stems,
    build_waveform_peaks,
    detect_auto_trim,
    extract_neural_features_cached,
)
from .diarizer import analyze_structure_v35
from .charter import generate_chart
from .exporter import export_audio_stems, export_mod_package
from .ai_director import DEFAULT_AI_DIRECTIVES, resolve_ai_directives, apply_section_directives


def normalize_sections(sections: list, dur_s: float) -> list:
    valid_types = {"opp", "bf", "duet", "disco", "strobe", "silence", "melody"}
    cleaned = []
    for s in sections or []:
        t0 = max(0.0, min(dur_s, float(s.get("t0", 0.0))))
        t1 = max(0.0, min(dur_s, float(s.get("t1", dur_s))))
        if t1 <= t0 + 0.05:
            continue
        st = s.get("type", "silence")
        if st not in valid_types:
            st = "silence"
        inten = int(max(0, min(3, int(s.get("intensity", 1)))))
        cleaned.append({"t0": round(t0, 2), "t1": round(t1, 2), "type": st, "intensity": inten})

    cleaned.sort(key=lambda x: x["t0"])
    if not cleaned:
        cleaned = [{"t0": 0.0, "t1": round(dur_s, 2), "type": "bf", "intensity": 1}]

    cleaned[0]["t0"] = 0.0
    for i in range(1, len(cleaned)):
        if cleaned[i]["t0"] < cleaned[i - 1]["t1"]:
            cleaned[i]["t0"] = cleaned[i - 1]["t1"]
        elif cleaned[i]["t0"] > cleaned[i - 1]["t1"] + 0.02:
            cleaned[i - 1]["t1"] = cleaned[i]["t0"]

    cleaned = [s for s in cleaned if s["t1"] > s["t0"] + 0.05]
    if not cleaned:
        cleaned = [{"t0": 0.0, "t1": round(dur_s, 2), "type": "bf", "intensity": 1}]
    cleaned[0]["t0"] = 0.0
    cleaned[-1]["t1"] = round(dur_s, 2)
    for i, s in enumerate(cleaned):
        s["id"] = f"sec_{i + 1}"
    return cleaned


def _sanitize_custom_notes(notes_dict: dict, dur_s: float) -> dict:
    """Validate user's manually edited notes from the Piano-Roll Note Editor across all 5 difficulties."""
    out = {}
    max_ms = dur_s * 1000.0
    for diff in ALL_DIFFS:
        if diff not in notes_dict:
            continue
        arr = notes_dict.get(diff) or []
        seen = set()
        clean = []
        for n in arr:
            try:
                t = round(max(0.0, min(max_ms, float(n["t"]))), 2)
                d = int(n["d"])
                if d < 0 or d > 7:
                    continue
                k = (t, d)
                if k in seen:
                    continue
                seen.add(k)
                obj = {"t": t, "d": d}
                if "l" in n and n["l"] is not None:
                    lv = round(float(n["l"]), 2)
                    if lv >= 80.0:
                        obj["l"] = lv
                clean.append(obj)
            except Exception:
                continue
        clean.sort(key=lambda x: (x["t"], x["d"]))
        out[diff] = clean
    return out


def process_new_song(
    src_path: str,
    title: str = None,
    artist: str = "Mi Música",
    song_id: str = None,
    settings: dict = None,
    progress_cb=None,
):
    """Full Neural v2 pipeline: HTDemucs -> Beat This! -> Whisper -> Basic Pitch -> Musical Chart -> FNF Mod."""
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"No existe el archivo de audio: {src_path}")

    base_name = os.path.splitext(os.path.basename(src_path))[0]
    display_title = (title or base_name).strip() or base_name
    sid = slugify_song_id(song_id or display_title)

    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)
        if "scrollSpeed" in settings and isinstance(settings["scrollSpeed"], dict):
            sp = dict(DEFAULT_SETTINGS["scrollSpeed"])
            sp.update(settings["scrollSpeed"])
            cfg["scrollSpeed"] = sp

    proj_dir = os.path.join(PROJECTS_DIR, sid)
    stems_dir = os.path.join(proj_dir, "stems")
    os.makedirs(stems_dir, exist_ok=True)

    src_ext = os.path.splitext(src_path)[1].lower()
    src_copy = os.path.join(proj_dir, f"source{src_ext}")
    if os.path.abspath(src_path) != os.path.abspath(src_copy):
        shutil.copy2(src_path, src_copy)

    separate_stems(src_copy, stems_dir, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(50, "Cargando pistas separadas...")

    voc_full, inst_full = load_stems(stems_dir)
    total_dur = round(len(inst_full) / SR, 3)

    t_start, t_end = detect_auto_trim(voc_full, inst_full)
    voc_tr, inst_tr, t_start, t_end = slice_stems(voc_full, inst_full, t_start, t_end)
    dur_s = round(len(inst_tr) / SR, 3)

    feats = extract_neural_features_cached(proj_dir, voc_tr, inst_tr, t_start, t_end, progress_cb=progress_cb)
    bpm = float(feats.get("bpm_detected", 120.0))

    if progress_cb:
        progress_cb(78, "Analizando voces (1 vs 2+), duetos, estilo electrónico y drops disco...")

    sections, eff_source, analysis_info = analyze_structure_v35(
        voc_tr, inst_tr, feats, bpm,
        voice_mode=cfg.get("voiceMode", "auto"),
        chart_source=cfg.get("chartSource", "auto"),
    )
    base_sections = [dict(s) for s in sections]
    ai_dir, applied_dirs = resolve_ai_directives(cfg)
    if ai_dir.get("overrideDiscoLights") is not None:
        cfg["discoLights"] = bool(ai_dir["overrideDiscoLights"])
    if ai_dir.get("overrideDuetMirror") is not None:
        cfg["duetMirror"] = bool(ai_dir["overrideDuetMirror"])
    sections = apply_section_directives(base_sections, dur_s, ai_dir)

    peaks = build_waveform_peaks(voc_tr, inst_tr, n_bins=1200)
    chart_json, stats, lyrics, fast_bursts = generate_chart(feats, sections, bpm, cfg, eff_source=eff_source)

    out_song_dir = os.path.join(MOD_DIR, "songs", sid)
    export_audio_stems(voc_tr, inst_tr, sections, out_song_dir, proj_dir, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(96, "Instalando chart, luces disco (.hxc) y registrando en el mod...")

    export_mod_package(sid, display_title, artist, bpm, chart_json, sections, cfg, fast_bursts=fast_bursts)

    proj = {
        "id": sid,
        "title": display_title,
        "artist": artist,
        "sourceFile": os.path.basename(src_path),
        "bpm": bpm,
        "engineVersion": 6,
        "someActive": bool(feats.get("some_vocals")),
        "refinerActive": bool(feats.get("refiner_active")),
        "effectiveSource": eff_source,
        "analysisInfo": analysis_info,
        "appliedDirectives": applied_dirs,
        "fastBursts": fast_bursts,
        "totalDuration": total_dur,
        "duration": dur_s,
        "trimStart": round(t_start, 3),
        "trimEnd": round(t_end, 3),
        "beats": feats.get("beats") or [],
        "downbeats": feats.get("downbeats") or [],
        "lyrics": lyrics,
        "whisperLang": feats.get("whisper_lang", "en"),
        "baseSections": base_sections,
        "sections": sections,
        "settings": cfg,
        "peaks": peaks,
        "stats": stats,
        "editableStems": True,
    }
    with open(os.path.join(proj_dir, "project.json"), "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=2, ensure_ascii=False)

    if progress_cb:
        progress_cb(100, "¡Canción procesada con IA v5 (5 dificultades: Easy → Nightmare) y lista para jugar!")

    proj["chart"] = chart_json
    return proj


def rebuild_project(song_id: str, payload: dict, chart_only: bool = False, progress_cb=None):
    """
    Fast rebuild using cached Demucs stems + Neural v2 cache:
    - Re-analyze with Neural IA v2 (Beat This! + Whisper + Basic Pitch) in ~12-15s once, then <0.3s cached!
    - Also supports saving manual note edits (`customNotes`) directly to FNF!
    """
    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    proj_path = os.path.join(proj_dir, "project.json")
    stems_dir = os.path.join(proj_dir, "stems")

    if not os.path.exists(proj_path):
        raise FileNotFoundError(f"Proyecto no encontrado: {song_id}")

    proj = json.load(open(proj_path, "r", encoding="utf-8"))
    title = str(payload.get("title", proj.get("title", song_id))).strip() or song_id
    artist = str(payload.get("artist", proj.get("artist", "Mi Música"))).strip()

    cfg = dict(DEFAULT_SETTINGS)
    cfg.update(proj.get("settings") or {})
    if isinstance(payload.get("settings"), dict):
        cfg.update(payload["settings"])
        if isinstance(payload["settings"].get("scrollSpeed"), dict):
            sp = dict(cfg.get("scrollSpeed") or DEFAULT_SETTINGS["scrollSpeed"])
            sp.update(payload["settings"]["scrollSpeed"])
            cfg["scrollSpeed"] = sp
        if isinstance(payload["settings"].get("aiDirectives"), dict):
            ad = dict(DEFAULT_AI_DIRECTIVES)
            if isinstance((proj.get("settings") or {}).get("aiDirectives"), dict):
                ad.update(proj["settings"]["aiDirectives"])
            ad.update(payload["settings"]["aiDirectives"])
            cfg["aiDirectives"] = ad

    has_stems = (
        os.path.exists(os.path.join(stems_dir, "vocals.wav"))
        and os.path.exists(os.path.join(stems_dir, "no_vocals.wav"))
    )

    # Fast path: saving manual note edits without re-charting!
    if payload.get("saveCustomNotesOnly") and isinstance(payload.get("customNotes"), dict):
        dur_s = float(proj.get("duration", 10.0))
        bpm = float(payload.get("bpm", proj.get("bpm", 120.0)))
        sections = normalize_sections(payload.get("sections", proj.get("sections", [])), dur_s)
        existing_chart = load_merged_chart(song_id) or {
            "version": "2.0.0",
            "events": [],
            "notes": {d: [] for d in ALL_DIFFS},
            "generatedBy": "Friday Night Funkin' - v0.8.5",
        }
        sanitized = _sanitize_custom_notes(payload["customNotes"], dur_s)
        merged_notes = dict(existing_chart.get("notes") or {})
        merged_notes.update(sanitized)
        existing_chart["notes"] = merged_notes
        sp = cfg.get("scrollSpeed") or DEFAULT_SETTINGS["scrollSpeed"]
        existing_chart["scrollSpeed"] = {
            "easy": round(float(sp.get("easy", 1.9)), 2),
            "normal": round(float(sp.get("normal", 2.4)), 2),
            "hard": round(float(sp.get("hard", 3.15)), 2),
            "erect": round(float(sp.get("erect", 3.45)), 2),
            "nightmare": round(float(sp.get("nightmare", 3.75)), 2),
        }
        existing_chart["generatedBy"] = "Friday Night Funkin' - v0.8.5"
        export_mod_package(song_id, title, artist, bpm, existing_chart, sections, cfg, fast_bursts=proj.get("fastBursts"))
        proj.update({"title": title, "artist": artist, "bpm": bpm, "sections": sections, "settings": cfg})
        with open(proj_path, "w", encoding="utf-8") as f:
            json.dump(proj, f, indent=2, ensure_ascii=False)
        proj["chart"] = existing_chart
        proj["savedToMod"] = True
        proj["audioReloaded"] = False
        return proj

    if not has_stems:
        raise RuntimeError("Esta canción no tiene stems separados en caché. Impórtala desde 'Mi Musica' para re-analizarla.")

    voc_full, inst_full = load_stems(stems_dir)
    total_dur = round(len(inst_full) / SR, 3)

    old_t0 = float(proj.get("trimStart", 0.0))
    old_t1 = float(proj.get("trimEnd", total_dur))
    new_t0 = float(payload.get("trimStart", old_t0))
    new_t1 = float(payload.get("trimEnd", old_t1))
    trim_changed = (abs(new_t0 - old_t0) > 0.02) or (abs(new_t1 - old_t1) > 0.02)

    voc_tr, inst_tr, new_t0, new_t1 = slice_stems(voc_full, inst_full, new_t0, new_t1)
    dur_s = round(len(inst_tr) / SR, 3)

    feats = extract_neural_features_cached(proj_dir, voc_tr, inst_tr, new_t0, new_t1, progress_cb=progress_cb)

    reanalyze = bool(payload.get("reanalyzeSections", False))
    apply_dir_flag = bool(payload.get("applyDirectives", False))
    ai_dir, applied_dirs = resolve_ai_directives(cfg)
    if ai_dir.get("overrideDiscoLights") is not None:
        cfg["discoLights"] = bool(ai_dir["overrideDiscoLights"])
    if ai_dir.get("overrideDuetMirror") is not None:
        cfg["duetMirror"] = bool(ai_dir["overrideDuetMirror"])

    analysis_info = proj.get("analysisInfo") or {}
    base_sections = proj.get("baseSections")
    if reanalyze:
        bpm = float(feats.get("bpm_detected", payload.get("bpm", proj.get("bpm", 120.0))))
        raw_detected, eff_source, analysis_info = analyze_structure_v35(
            voc_tr, inst_tr, feats, bpm,
            voice_mode=cfg.get("voiceMode", "auto"),
            chart_source=cfg.get("chartSource", "auto"),
        )
        base_sections = [dict(s) for s in raw_detected]
        sections = apply_section_directives(base_sections, dur_s, ai_dir)
    else:
        bpm = float(payload.get("bpm", proj.get("bpm", feats.get("bpm_detected", 120.0))))
        bpm = max(40.0, min(260.0, bpm))
        raw_secs = payload.get("sections", proj.get("sections", []))
        if not base_sections:
            base_sections = [dict(s) for s in (proj.get("sections") or raw_secs)]
        if trim_changed and not payload.get("sectionsAlreadyShifted", False):
            delta = new_t0 - old_t0
            raw_secs = [
                {
                    "t0": float(s["t0"]) - delta,
                    "t1": float(s["t1"]) - delta,
                    "type": s["type"],
                    "intensity": s.get("intensity", 1),
                }
                for s in raw_secs
            ]
            base_sections = [dict(s) for s in raw_secs]
        if apply_dir_flag:
            sections = apply_section_directives(normalize_sections(base_sections, dur_s), dur_s, ai_dir)
        else:
            sections = normalize_sections(raw_secs, dur_s)
        cs = cfg.get("chartSource", "auto")
        eff_source = proj.get("effectiveSource", "vocals") if cs == "auto" else cs

    peaks = build_waveform_peaks(voc_tr, inst_tr, n_bins=1200) if (trim_changed or not proj.get("peaks")) else proj["peaks"]
    chart_json, stats, lyrics, fast_bursts = generate_chart(feats, sections, bpm, cfg, eff_source=eff_source)

    if not chart_only or trim_changed:
        out_song_dir = os.path.join(MOD_DIR, "songs", song_id)
        export_audio_stems(voc_tr, inst_tr, sections, out_song_dir, proj_dir, progress_cb=progress_cb)

    if not chart_only:
        export_mod_package(song_id, title, artist, bpm, chart_json, sections, cfg, fast_bursts=fast_bursts)

    proj.update({
        "title": title,
        "artist": artist,
        "bpm": bpm,
        "engineVersion": 6,
        "someActive": bool(feats.get("some_vocals")),
        "refinerActive": bool(feats.get("refiner_active")),
        "effectiveSource": eff_source,
        "analysisInfo": analysis_info,
        "appliedDirectives": applied_dirs,
        "fastBursts": fast_bursts,
        "totalDuration": total_dur,
        "duration": dur_s,
        "trimStart": round(new_t0, 3),
        "trimEnd": round(new_t1, 3),
        "beats": feats.get("beats") or [],
        "downbeats": feats.get("downbeats") or [],
        "lyrics": lyrics,
        "whisperLang": feats.get("whisper_lang", "en"),
        "baseSections": base_sections,
        "sections": sections,
        "settings": cfg,
        "peaks": peaks,
        "stats": stats,
        "editableStems": True,
    })
    with open(proj_path, "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=2, ensure_ascii=False)

    proj["chart"] = chart_json
    proj["savedToMod"] = not chart_only
    proj["audioReloaded"] = (not chart_only) or trim_changed
    return proj
