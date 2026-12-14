import json
import os
import shutil

from .config import MOD_DIR, PROJECTS_DIR, DEFAULT_SETTINGS, ALL_DIFFS, SR, slugify_song_id, clean_fnf_display_title
from .mod_manager import load_merged_chart
from .analyzer import (
    separate_stems,
    load_stems,
    slice_stems,
    build_waveform_peaks,
    detect_auto_trim,
    extract_neural_features_cached,
    ensure_inst_melody_features,
)
from .diarizer import analyze_structure_v35
from .charter import generate_chart
from .exporter import export_audio_stems, export_mod_package, export_synced_lyrics_json
from .ai_director import DEFAULT_AI_DIRECTIVES, resolve_ai_directives, apply_section_directives
from .lyrics_fetcher import fetch_exact_lyrics, lines_to_lrc_text, build_lines_from_whisper
from .url_importer import download_video_for_tvhead, transcode_video_for_tvhead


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
    source_url: str = None,
    thumb_url: str = None,
    download_video: bool = False,
):
    """Full Neural v6 pipeline: HTDemucs -> Beat This! -> Whisper -> SOME -> CAM++ Rap/Duet Diarizer -> Exact Lyrics -> Custom Banner & TV-Head -> FNF Mod."""
    if not os.path.exists(src_path):
        raise FileNotFoundError(f"No existe el archivo de audio: {src_path}")

    base_name = os.path.splitext(os.path.basename(src_path))[0]
    raw_title = (title or base_name).strip() or base_name
    display_title, clean_artist = clean_fnf_display_title(raw_title, artist or "Mi Música", max_len=24)
    sid = slugify_song_id(song_id or raw_title)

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
        progress_cb(74, "Buscando letra exacta sincronizada (LRCLIB)...")
    lyr_res = fetch_exact_lyrics(
        title=raw_title,
        artist=clean_artist,
        duration_s=total_dur,
        vocal_env_100=feats.get("ref_p_voice"),
        whisper_words=feats.get("whisper_words"),
        trim_start=t_start,
        dur_s=dur_s,
    )
    synced_lyrics = lyr_res.get("lines") or []
    lyrics_source = lyr_res.get("source", "none")

    if progress_cb:
        progress_cb(79, "Analizando voces (1v1 Rap / Duetos / Drops) con CAM++ v7...")

    sections, eff_source, analysis_info = analyze_structure_v35(
        voc_tr, inst_tr, feats, bpm,
        voice_mode=cfg.get("voiceMode", "auto"),
        chart_source=cfg.get("chartSource", "auto"),
        song_title=raw_title,
        synced_lyrics=synced_lyrics,
    )
    base_sections = [dict(s) for s in sections]
    ai_dir, applied_dirs = resolve_ai_directives(cfg)
    if ai_dir.get("overrideDiscoLights") is not None:
        cfg["discoLights"] = bool(ai_dir["overrideDiscoLights"])
    if ai_dir.get("overrideDuetMirror") is not None:
        cfg["duetMirror"] = bool(ai_dir["overrideDuetMirror"])
    sections = apply_section_directives(base_sections, dur_s, ai_dir)

    if (
        eff_source == "melody"
        or cfg.get("chartSource") in ("melody", "hybrid")
        or any(s.get("type") == "melody" for s in sections)
    ) and "inst_sf_full_100" not in feats:
        sig_v3 = f"v3_{round(t_start, 3)}_{round(t_end, 3)}_{len(inst_tr)}"
        feats = ensure_inst_melody_features(proj_dir, voc_tr, inst_tr, sig_v3, feats, force=True, progress_cb=progress_cb)

    peaks = build_waveform_peaks(voc_tr, inst_tr, n_bins=1200)
    chart_json, stats, lyrics, fast_bursts = generate_chart(feats, sections, bpm, cfg, eff_source=eff_source)

    has_video = False
    if source_url and download_video and cfg.get("tvHeadEnabled", True):
        try:
            download_video_for_tvhead(source_url, sid, trim_start=t_start, trim_end=t_end, progress_cb=progress_cb)
            has_video = True
        except Exception as exc:
            print(f"[TV-Head] Aviso descargando video: {exc}")

    out_song_dir = os.path.join(MOD_DIR, "songs", sid)
    export_audio_stems(voc_tr, inst_tr, sections, out_song_dir, proj_dir, progress_cb=progress_cb)

    if progress_cb:
        progress_cb(95, "Generando banner personalizado, HUD, subtítulos y mod FNF...")

    exp_info = export_mod_package(
        sid, display_title, clean_artist, bpm, chart_json, sections, cfg,
        fast_bursts=fast_bursts,
        synced_lyrics=synced_lyrics,
        banner_cfg=cfg.get("banner"),
        src_audio_path=src_copy,
        thumb_url=thumb_url,
        source_url=source_url,
    )
    banner_info = exp_info.get("banner") or {}
    has_video = bool(exp_info.get("hasVideo", has_video))

    proj = {
        "id": sid,
        "title": display_title,
        "rawTitle": raw_title,
        "artist": clean_artist,
        "sourceFile": os.path.basename(src_path),
        "sourceUrl": source_url or "",
        "bpm": bpm,
        "engineVersion": 7,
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
        "syncedLyrics": synced_lyrics,
        "lyricsSource": lyrics_source,
        "lrcText": lines_to_lrc_text(synced_lyrics),
        "banner": banner_info,
        "hasVideo": has_video,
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
        progress_cb(100, "¡Canción procesada con IA v6 (5 dificultades + banner + letra exacta)!")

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
        existing_chart["generatedBy"] = "Friday Night Funkin' - v0.8.6"
        exp_info = export_mod_package(
            song_id, title, artist, bpm, existing_chart, sections, cfg,
            fast_bursts=proj.get("fastBursts"),
            synced_lyrics=proj.get("syncedLyrics"),
            banner_cfg=payload.get("banner") or proj.get("banner"),
        )
        proj.update({
            "title": title, "artist": artist, "bpm": bpm, "sections": sections, "settings": cfg,
            "banner": exp_info.get("banner") or proj.get("banner"),
            "hasVideo": bool(exp_info.get("hasVideo", proj.get("hasVideo", False))),
        })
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

    # Load/refresh exact synced lyrics BEFORE diarization so 1v1 Rap Battles use exact line boundaries!
    synced_lyrics = proj.get("syncedLyrics")
    lyrics_source = proj.get("lyricsSource", "none")
    if (reanalyze and (not synced_lyrics or lyrics_source in ("none", "whisper_fallback"))) or payload.get("fetchExactLyrics"):
        lyr_res = fetch_exact_lyrics(
            title=proj.get("rawTitle") or title,
            artist=artist,
            duration_s=total_dur,
            vocal_env_100=feats.get("ref_p_voice"),
            whisper_words=feats.get("whisper_words"),
            trim_start=new_t0,
            dur_s=dur_s,
        )
        if lyr_res.get("lines"):
            synced_lyrics = lyr_res["lines"]
            lyrics_source = lyr_res.get("source", "whisper_fallback")
    elif not synced_lyrics and feats.get("whisper_words"):
        synced_lyrics = build_lines_from_whisper(feats.get("whisper_words"))
        lyrics_source = "whisper_fallback"

    analysis_info = proj.get("analysisInfo") or {}
    base_sections = proj.get("baseSections")
    if reanalyze:
        bpm = float(feats.get("bpm_detected", payload.get("bpm", proj.get("bpm", 120.0))))
        raw_title_hint = proj.get("rawTitle") or proj.get("sourceFile") or title
        raw_detected, eff_source, analysis_info = analyze_structure_v35(
            voc_tr, inst_tr, feats, bpm,
            voice_mode=cfg.get("voiceMode", "auto"),
            chart_source=cfg.get("chartSource", "auto"),
            song_title=raw_title_hint,
            synced_lyrics=synced_lyrics,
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

    if (
        eff_source == "melody"
        or cfg.get("chartSource") in ("melody", "hybrid")
        or any(s.get("type") == "melody" for s in sections)
    ) and "inst_sf_full_100" not in feats:
        sig_v3 = f"v3_{round(new_t0, 3)}_{round(new_t1, 3)}_{len(inst_tr)}"
        feats = ensure_inst_melody_features(proj_dir, voc_tr, inst_tr, sig_v3, feats, force=True, progress_cb=progress_cb)

    peaks = build_waveform_peaks(voc_tr, inst_tr, n_bins=1200) if (trim_changed or not proj.get("peaks")) else proj["peaks"]
    chart_json, stats, lyrics, fast_bursts = generate_chart(feats, sections, bpm, cfg, eff_source=eff_source)

    def _vocal_mask_sig(secs):
        return [
            (round(float(s.get("t0", 0.0)), 3), round(float(s.get("t1", 0.0)), 3), str(s.get("type", "")))
            for s in (secs or [])
            if s.get("type") in ("bf", "opp", "duet")
        ]

    audio_rewritten = False
    if not chart_only or trim_changed:
        out_song_dir = os.path.join(MOD_DIR, "songs", song_id)
        mod_audio_ok = all(
            os.path.isfile(os.path.join(out_song_dir, fn)) and os.path.getsize(os.path.join(out_song_dir, fn)) > 512
            for fn in ("Inst.ogg", "Voices-bf.ogg", "Voices-dad.ogg", "Inst-erect.ogg", "Voices-bf-erect.ogg", "Voices-dad-erect.ogg")
        )
        preview_audio_ok = all(
            os.path.isfile(os.path.join(proj_dir, fn)) and os.path.getsize(os.path.join(proj_dir, fn)) > 512
            for fn in ("preview_vocals.ogg", "preview_inst.ogg")
        )
        sections_mask_changed = _vocal_mask_sig(sections) != _vocal_mask_sig(proj.get("sections"))
        need_stems = trim_changed or sections_mask_changed or (not mod_audio_ok) or (not preview_audio_ok)
        if need_stems:
            export_audio_stems(
                voc_tr, inst_tr, sections, out_song_dir, proj_dir,
                progress_cb=progress_cb,
                skip_preview=(not trim_changed and preview_audio_ok),
            )
            audio_rewritten = True
        # Re-trim TV-Head video if source_video.mp4 exists and trim changed!
        raw_vid = os.path.join(proj_dir, "source_video.mp4")
        if trim_changed and os.path.isfile(raw_vid):
            try:
                transcode_video_for_tvhead(raw_vid, song_id, trim_start=new_t0, trim_end=new_t1)
            except Exception:
                pass

    banner_info = payload.get("banner") or proj.get("banner")
    has_video = bool(proj.get("hasVideo", False))
    if not chart_only:
        src_audio = None
        for ext in (".mp3", ".wav", ".flac", ".m4a", ".ogg"):
            cand = os.path.join(proj_dir, f"source{ext}")
            if os.path.isfile(cand):
                src_audio = cand
                break
        exp_info = export_mod_package(
            song_id, title, artist, bpm, chart_json, sections, cfg,
            fast_bursts=fast_bursts,
            synced_lyrics=synced_lyrics,
            banner_cfg=banner_info,
            src_audio_path=src_audio,
            source_url=proj.get("sourceUrl"),
        )
        banner_info = exp_info.get("banner") or banner_info
        has_video = bool(exp_info.get("hasVideo", has_video))

    proj.update({
        "title": title,
        "artist": artist,
        "bpm": bpm,
        "engineVersion": 7,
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
        "syncedLyrics": synced_lyrics or [],
        "lyricsSource": lyrics_source,
        "lrcText": lines_to_lrc_text(synced_lyrics or []),
        "banner": banner_info or {},
        "hasVideo": has_video,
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
    proj["audioReloaded"] = audio_rewritten
    return proj
