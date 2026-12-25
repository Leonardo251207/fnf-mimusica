import json
import os
import shutil

from .config import MOD_DIR, PROJECTS_DIR, DEFAULT_SETTINGS, ALL_DIFFS, SR, slugify_song_id, clean_fnf_display_title
from .mod_manager import load_merged_chart
from .analyzer import (
    convert_to_stereo_44k_wav,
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
from .exporter import export_audio_stems, export_mod_package, export_synced_lyrics_json, resolve_vocal_char_ids
from .ai_director import DEFAULT_AI_DIRECTIVES, resolve_ai_directives, apply_section_directives
from .lyrics_fetcher import fetch_exact_lyrics, lines_to_lrc_text, build_lines_from_whisper
from .url_importer import download_video_for_tvhead, transcode_video_for_tvhead
from .bf_voice_synth import synthesize_bf_mix_tracks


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
        item = {"t0": round(t0, 2), "t1": round(t1, 2), "type": st, "intensity": inten}
        if s.get("fnfChromatic"):
            item["fnfChromatic"] = True
        if s.get("stemSource"):
            item["stemSource"] = s["stemSource"]
        cleaned.append(item)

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

    fast_mode = str(cfg.get("processingMode") or "balanced").strip().lower() == "fast"
    separate_stems(src_copy, stems_dir, progress_cb=progress_cb, fast_mode=fast_mode)

    if progress_cb:
        progress_cb(50, "Cargando pistas separadas...")

    voc_full, inst_full = load_stems(stems_dir)
    total_dur = round(len(inst_full) / SR, 3)

    t_start, t_end = detect_auto_trim(voc_full, inst_full)
    voc_tr, inst_tr, t_start, t_end = slice_stems(voc_full, inst_full, t_start, t_end)
    dur_s = round(len(inst_tr) / SR, 3)

    feats = extract_neural_features_cached(
        proj_dir, voc_tr, inst_tr, t_start, t_end, progress_cb=progress_cb, fast_mode=fast_mode
    )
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
        song_artist=clean_artist,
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
    feats["_fnfChromatic"] = bool(analysis_info.get("fnfChromaticMode"))
    chart_json, stats, lyrics, fast_bursts = generate_chart(feats, sections, bpm, cfg, eff_source=eff_source)
    if feats.get("_bpmClean"):
        bpm = float(feats["_bpmClean"])
    if feats.get("_masterBeats"):
        feats["beats"] = feats["_masterBeats"]
        feats["downbeats"] = feats.get("_masterDownbeats") or feats.get("downbeats") or []

    has_video = False
    if source_url and download_video and cfg.get("tvHeadEnabled", True):
        try:
            download_video_for_tvhead(source_url, sid, trim_start=t_start, trim_end=t_end, progress_cb=progress_cb)
            has_video = True
        except Exception as exc:
            print(f"[TV-Head] Aviso descargando video: {exc}")

    out_song_dir = os.path.join(MOD_DIR, "songs", sid)
    vmix = str(cfg.get("voiceMixMode", "original") or "original").strip().lower()
    if vmix in ("bf_full", "duet_bf", "fnf_classic"):
        inst_mix, bf_mix, opp_mix = synthesize_bf_mix_tracks(
            voc_tr, inst_tr,
            chart_notes=(chart_json.get("notes") or {}).get("hard") or [],
            feats=feats,
            sections=sections,
            voice_mix_mode=vmix,
            eff_source=eff_source,
            bf_chromatic_id=cfg.get("bfChromaticId", "rvc_bf_kits"),
            rival_chromatic_id=cfg.get("rivalChromaticId", "auto_rival"),
            opp_char=cfg.get("opponentChar", "dad"),
            player_char=cfg.get("playerChar", "bf"),
            rvc_pitch_shift=cfg.get("rvcPitchShift", "auto"),
            progress_cb=progress_cb,
        )
        export_audio_stems(
            voc_tr, inst_mix, sections, out_song_dir, proj_dir,
            progress_cb=progress_cb,
            player_char=cfg.get("playerChar", "bf"),
            opp_char=cfg.get("opponentChar", "dad"),
            bf_voc_direct=bf_mix,
            opp_voc_direct=opp_mix,
        )
    else:
        export_audio_stems(
            voc_tr, inst_tr, sections, out_song_dir, proj_dir,
            progress_cb=progress_cb,
            player_char=cfg.get("playerChar", "bf"),
            opp_char=cfg.get("opponentChar", "dad"),
        )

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
        "engineVersion": 10,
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
        progress_cb(100, "¡Canción procesada con IA v10.0 (Viterbi 4K nivel humano + 5 dificultades)!")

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
        raw_artist_hint = proj.get("artist") or artist or ""
        raw_detected, eff_source, analysis_info = analyze_structure_v35(
            voc_tr, inst_tr, feats, bpm,
            voice_mode=cfg.get("voiceMode", "auto"),
            chart_source=cfg.get("chartSource", "auto"),
            song_title=raw_title_hint,
            song_artist=raw_artist_hint,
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
        bf_ratio_changed = str(cfg.get("bfVocalRatio", "auto")) != str((proj.get("settings") or {}).get("bfVocalRatio", "auto"))
        if apply_dir_flag or bf_ratio_changed:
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
    feats["_fnfChromatic"] = bool(analysis_info.get("fnfChromaticMode"))
    chart_json, stats, lyrics, fast_bursts = generate_chart(feats, sections, bpm, cfg, eff_source=eff_source)
    if reanalyze and feats.get("_bpmClean"):
        bpm = float(feats["_bpmClean"])
    if reanalyze and feats.get("_masterBeats"):
        feats["beats"] = feats["_masterBeats"]
        feats["downbeats"] = feats.get("_masterDownbeats") or feats.get("downbeats") or []

    def _vocal_mask_sig(secs):
        return [
            (round(float(s.get("t0", 0.0)), 3), round(float(s.get("t1", 0.0)), 3), str(s.get("type", "")))
            for s in (secs or [])
            if s.get("type") in ("bf", "opp", "duet")
        ]

    audio_rewritten = False
    if not chart_only or trim_changed:
        out_song_dir = os.path.join(MOD_DIR, "songs", song_id)
        p_vox, o_vox = resolve_vocal_char_ids(cfg.get("playerChar", "bf"), cfg.get("opponentChar", "dad"))
        req_audio_files = {
            "Inst.ogg", "Voices-bf.ogg", "Voices-dad.ogg",
            f"Voices-{p_vox}.ogg", f"Voices-{o_vox}.ogg",
            "Inst-erect.ogg", f"Voices-{p_vox}-erect.ogg", f"Voices-{o_vox}-erect.ogg",
        }
        mod_audio_ok = all(
            os.path.isfile(os.path.join(out_song_dir, fn)) and os.path.getsize(os.path.join(out_song_dir, fn)) > 512
            for fn in req_audio_files
        )
        preview_audio_ok = all(
            os.path.isfile(os.path.join(proj_dir, fn)) and os.path.getsize(os.path.join(proj_dir, fn)) > 512
            for fn in ("preview_vocals.ogg", "preview_inst.ogg")
        )
        sections_mask_changed = _vocal_mask_sig(sections) != _vocal_mask_sig(proj.get("sections"))
        old_cfg = proj.get("settings") or {}
        vmix_new = str(cfg.get("voiceMixMode", "original") or "original").strip().lower()
        vmix_old = str(old_cfg.get("voiceMixMode", "original") or "original").strip().lower()
        vmix_changed = (
            vmix_new != vmix_old
            or str(cfg.get("bfChromaticId", "rvc_bf_kits")) != str(old_cfg.get("bfChromaticId", "rvc_bf_kits"))
            or str(cfg.get("rivalChromaticId", "auto_rival")) != str(old_cfg.get("rivalChromaticId", "auto_rival"))
            or str(cfg.get("rvcPitchShift", "auto")) != str(old_cfg.get("rvcPitchShift", "auto"))
            or (vmix_new == "fnf_classic" and str(cfg.get("opponentChar", "dad")) != str(old_cfg.get("opponentChar", "dad")))
            or (vmix_new != "original" and (reanalyze or apply_dir_flag or bf_ratio_changed))
        )
        need_stems = trim_changed or sections_mask_changed or vmix_changed or (not mod_audio_ok) or (not preview_audio_ok)
        if need_stems:
            bf_direct_p = os.path.join(stems_dir, "vocals_bf.wav")
            opp_direct_p = os.path.join(stems_dir, "vocals_opp.wav")
            bf_direct_tr = None
            opp_direct_tr = None
            inst_for_export = inst_tr
            if vmix_new in ("bf_full", "duet_bf", "fnf_classic"):
                inst_for_export, bf_direct_tr, opp_direct_tr = synthesize_bf_mix_tracks(
                    voc_tr, inst_tr,
                    chart_notes=(chart_json.get("notes") or {}).get("hard") or [],
                    feats=feats,
                    sections=sections,
                    voice_mix_mode=vmix_new,
                    eff_source=eff_source,
                    bf_chromatic_id=cfg.get("bfChromaticId", "rvc_bf_kits"),
                    rival_chromatic_id=cfg.get("rivalChromaticId", "auto_rival"),
                    opp_char=cfg.get("opponentChar", "dad"),
                    player_char=cfg.get("playerChar", "bf"),
                    rvc_pitch_shift=cfg.get("rvcPitchShift", "auto"),
                    progress_cb=progress_cb,
                )
            elif os.path.isfile(bf_direct_p) or os.path.isfile(opp_direct_p):
                import soundfile as sf
                import numpy as np
                s0 = int(round(new_t0 * SR))
                s1 = int(round(new_t1 * SR))
                if os.path.isfile(bf_direct_p):
                    a, _ = sf.read(bf_direct_p, dtype="float32")
                    if a.ndim == 1:
                        a = np.stack([a, a], axis=-1)
                    bf_direct_tr = a[s0:s1]
                if os.path.isfile(opp_direct_p):
                    a, _ = sf.read(opp_direct_p, dtype="float32")
                    if a.ndim == 1:
                        a = np.stack([a, a], axis=-1)
                    opp_direct_tr = a[s0:s1]
            export_audio_stems(
                voc_tr, inst_for_export, sections, out_song_dir, proj_dir,
                progress_cb=progress_cb,
                skip_preview=(not trim_changed and not vmix_changed and preview_audio_ok),
                player_char=cfg.get("playerChar", "bf"),
                opp_char=cfg.get("opponentChar", "dad"),
                bf_voc_direct=bf_direct_tr,
                opp_voc_direct=opp_direct_tr,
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
        "engineVersion": 10,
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


def _load_or_silence_stem(src_path: str, tmp_wav: str):
    """Convert any audio format to 44.1 kHz stereo float32 NumPy array (or None if not provided)."""
    import numpy as np
    import soundfile as sf
    if not src_path or not os.path.isfile(src_path):
        return None
    convert_to_stereo_44k_wav(src_path, tmp_wav)
    arr, _ = sf.read(tmp_wav, dtype="float32")
    if arr.ndim == 1:
        arr = np.stack([arr, arr], axis=-1)
    return arr.astype(np.float32)


def _pad_or_trim_stereo(arr, target_len: int):
    import numpy as np
    if arr is None:
        return np.zeros((target_len, 2), dtype=np.float32)
    if len(arr) >= target_len:
        return arr[:target_len].copy()
    out = np.zeros((target_len, 2), dtype=np.float32)
    out[:len(arr)] = arr
    return out


def _build_modder_stem_sections(bf_st, opp_st, inst_st, dur_s: float) -> tuple[list, list, list]:
    """
    Build exact frame-aligned sections from isolated Modder BF & Rival vocal tracks!
    Returns `(combined_sections, bf_only_sections, opp_only_sections)`.
    """
    import numpy as np
    from scipy.ndimage import binary_closing, binary_opening

    step_s = 0.25
    n_grid = max(2, int(np.ceil(dur_s / step_s)))
    step_44 = int(round(step_s * SR))

    def _rms_curve(st):
        m = st.mean(axis=1)
        out = np.zeros(n_grid, dtype=np.float32)
        for k in range(n_grid):
            a, b = k * step_44, min(len(m), (k + 1) * step_44)
            if b > a:
                out[k] = float(np.sqrt(np.mean(m[a:b] ** 2)))
        return out

    bf_rms = _rms_curve(bf_st)
    op_rms = _rms_curve(opp_st)
    in_rms = _rms_curve(inst_st)

    bf_peak = float(np.percentile(bf_rms, 92)) if np.any(bf_rms > 0) else 0.0
    op_peak = float(np.percentile(op_rms, 92)) if np.any(op_rms > 0) else 0.0
    in_peak = float(np.percentile(in_rms, 88)) if np.any(in_rms > 0) else 0.0

    bf_act = (bf_rms >= max(0.010, bf_peak * 0.14)) if bf_peak > 0.004 else np.zeros(n_grid, dtype=bool)
    op_act = (op_rms >= max(0.010, op_peak * 0.14)) if op_peak > 0.004 else np.zeros(n_grid, dtype=bool)

    if np.any(bf_act):
        bf_act = binary_closing(bf_act, structure=np.ones(4))
        bf_act = binary_opening(bf_act, structure=np.ones(2))
    if np.any(op_act):
        op_act = binary_closing(op_act, structure=np.ones(4))
        op_act = binary_opening(op_act, structure=np.ones(2))

    def _runs_to_secs(labels):
        secs = []
        cur = labels[0]
        s0 = 0
        for k in range(1, n_grid):
            if labels[k] != cur:
                t0 = round(s0 * step_s, 2)
                t1 = round(min(dur_s, k * step_s), 2)
                e_val = float(np.mean(in_rms[s0:k])) / (in_peak + 1e-5)
                inten = 3 if cur == "duet" else (0 if cur == "silence" else (2 if e_val >= 0.55 else 1))
                secs.append({"t0": t0, "t1": t1, "type": cur, "intensity": inten})
                s0 = k
                cur = labels[k]
        t0 = round(s0 * step_s, 2)
        secs.append({"t0": t0, "t1": round(dur_s, 2), "type": cur, "intensity": 3 if cur == "duet" else (0 if cur == "silence" else 2)})
        return normalize_sections(secs, dur_s)

    comb_labels = []
    bf_labels = []
    op_labels = []
    for k in range(n_grid):
        b, o = bool(bf_act[k]), bool(op_act[k])
        if b and o:
            comb_labels.append("duet")
        elif b:
            comb_labels.append("bf")
        elif o:
            comb_labels.append("opp")
        elif in_peak > 0.01 and in_rms[k] >= in_peak * 0.55:
            comb_labels.append("disco")
        else:
            comb_labels.append("silence")
        bf_labels.append("bf" if b else "silence")
        op_labels.append("opp" if o else "silence")

    return _runs_to_secs(comb_labels), _runs_to_secs(bf_labels), _runs_to_secs(op_labels)


def process_modder_stems(
    inst_path: str = None,
    bf_path: str = None,
    opp_path: str = None,
    title: str = "Mi Mod FNF",
    artist: str = "FNF Modder",
    song_id: str = None,
    settings: dict = None,
    progress_cb=None,
):
    """
    Modder Multi-Stem Auto-Charter Pipeline (v8.5):
    Accepts separate `Inst` + `Voices-BF` + `Voices-Rival` stems directly!
    - SKIPS Demucs completely (5x–10x faster, ZERO vocal bleed!).
    - Charts Boyfriend's arrows (d=0..3) directly from `Voices-BF` and Rival's arrows (d=4..7)
      directly from `Voices-Rival`, supporting true simultaneous counterpoint duets AND solo mods!
    - Exports untouched modder stems matching exact selected character skins (`Voices-<char>.ogg`).
    """
    import numpy as np
    import soundfile as sf

    if not bf_path and not opp_path:
        raise ValueError("Sube al menos la pista de voz de Boyfriend o la pista de voz del Rival.")

    raw_title = (title or "Mi Mod FNF").strip() or "Mi Mod FNF"
    display_title, clean_artist = clean_fnf_display_title(raw_title, artist or "FNF Modder", max_len=24)
    sid = slugify_song_id(song_id or raw_title)

    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)
        if "scrollSpeed" in settings and isinstance(settings["scrollSpeed"], dict):
            sp = dict(DEFAULT_SETTINGS["scrollSpeed"])
            sp.update(settings["scrollSpeed"])
            cfg["scrollSpeed"] = sp
    fast_mode = str(cfg.get("processingMode") or "balanced").strip().lower() == "fast"

    proj_dir = os.path.join(PROJECTS_DIR, sid)
    stems_dir = os.path.join(proj_dir, "stems")
    os.makedirs(stems_dir, exist_ok=True)

    if progress_cb:
        progress_cb(10, "Modo Modder: convirtiendo pistas separadas a 44.1 kHz estéreo...")

    inst_raw = _load_or_silence_stem(inst_path, os.path.join(stems_dir, "_in_inst.wav"))
    bf_raw = _load_or_silence_stem(bf_path, os.path.join(stems_dir, "_in_bf.wav"))
    opp_raw = _load_or_silence_stem(opp_path, os.path.join(stems_dir, "_in_opp.wav"))

    # Cleanup temp conversion wavs
    for fn in ("_in_inst.wav", "_in_bf.wav", "_in_opp.wav"):
        fp = os.path.join(stems_dir, fn)
        if os.path.isfile(fp):
            try:
                os.remove(fp)
            except OSError:
                pass

    valid_lens = [len(a) for a in (inst_raw, bf_raw, opp_raw) if a is not None and len(a) > 0]
    if not valid_lens:
        raise ValueError("No se pudo leer ninguna pista de audio válida.")
    target_len = max(valid_lens)

    inst_full = _pad_or_trim_stereo(inst_raw, target_len)
    bf_full = _pad_or_trim_stereo(bf_raw, target_len)
    opp_full = _pad_or_trim_stereo(opp_raw, target_len)
    voc_full = np.clip(bf_full + opp_full, -0.98, 0.98).astype(np.float32)

    sf.write(os.path.join(stems_dir, "no_vocals.wav"), inst_full, SR)
    sf.write(os.path.join(stems_dir, "vocals_bf.wav"), bf_full, SR)
    sf.write(os.path.join(stems_dir, "vocals_opp.wav"), opp_full, SR)
    sf.write(os.path.join(stems_dir, "vocals.wav"), voc_full, SR)

    dur_s = round(target_len / SR, 3)

    if progress_cb:
        progress_cb(28, "Modo Modder: detectando turnos exactos (BF / Rival / Duetos)...")

    sections, bf_secs, opp_secs = _build_modder_stem_sections(bf_full, opp_full, inst_full, dur_s)
    has_bf = bf_raw is not None and float(np.max(np.abs(bf_full))) > 0.004
    has_opp = opp_raw is not None and float(np.max(np.abs(opp_full))) > 0.004

    # Extract shared beat grid & combined features on full mix
    if progress_cb:
        progress_cb(40, "Modo Modder: analizando ritmo, BPM y melodía base...")
    feats_main = extract_neural_features_cached(
        proj_dir, voc_full, inst_full, 0.0, dur_s, progress_cb=progress_cb, fast_mode=fast_mode
    )
    bpm = float(feats_main.get("bpm_detected", 120.0))

    # Extract isolated per-character charts cleanly so BF & Rival NEVER bleed into each other!
    notes_merged = {d: [] for d in ALL_DIFFS}
    fast_bursts = []
    lyrics = []

    if has_bf:
        if progress_cb:
            progress_cb(60, "Modo Modder: creando flechas exactas de Boyfriend (pista BF)...")
        bf_cache_dir = os.path.join(proj_dir, "modder_bf_cache")
        os.makedirs(bf_cache_dir, exist_ok=True)
        feats_bf = extract_neural_features_cached(
            bf_cache_dir, bf_full, inst_full, 0.0, dur_s, progress_cb=None, fast_mode=fast_mode
        )
        # Lock BF beats to main mix beat grid for 100% tight alignment!
        feats_bf["beats"] = feats_main.get("beats") or feats_bf.get("beats")
        feats_bf["downbeats"] = feats_main.get("downbeats") or feats_bf.get("downbeats")
        ch_bf, _, lyr_bf, fb_bf = generate_chart(feats_bf, bf_secs, bpm, cfg, eff_source="vocals")
        for d in ALL_DIFFS:
            for n in (ch_bf.get("notes", {}).get(d) or []):
                if int(n.get("d", 0)) < 4:
                    notes_merged[d].append(n)
        fast_bursts.extend(fb_bf or [])
        lyrics.extend(lyr_bf or [])

    if has_opp:
        if progress_cb:
            progress_cb(72, "Modo Modder: creando flechas exactas del Rival (pista Rival)...")
        opp_cache_dir = os.path.join(proj_dir, "modder_opp_cache")
        os.makedirs(opp_cache_dir, exist_ok=True)
        feats_opp = extract_neural_features_cached(
            opp_cache_dir, opp_full, inst_full, 0.0, dur_s, progress_cb=None, fast_mode=fast_mode
        )
        feats_opp["beats"] = feats_main.get("beats") or feats_opp.get("beats")
        feats_opp["downbeats"] = feats_main.get("downbeats") or feats_opp.get("downbeats")
        ch_opp, _, lyr_opp, fb_opp = generate_chart(feats_opp, opp_secs, bpm, cfg, eff_source="vocals")
        for d in ALL_DIFFS:
            for n in (ch_opp.get("notes", {}).get(d) or []):
                if int(n.get("d", 0)) >= 4:
                    notes_merged[d].append(n)
        fast_bursts.extend(fb_opp or [])
        lyrics.extend(lyr_opp or [])

    # Sort & deduplicate merged notes + build camera events from combined sections!
    sp = cfg.get("scrollSpeed") or DEFAULT_SETTINGS["scrollSpeed"]
    events = []
    last_char = -1
    for sec in sections:
        st = sec["type"]
        ch_val = 0 if st == "bf" else (1 if st == "opp" else (2 if st == "duet" else -1))
        if ch_val >= 0 and ch_val != last_char:
            events.append({"t": round(float(sec["t0"]) * 1000.0, 2), "e": "FocusCamera", "v": {"char": ch_val}})
            last_char = ch_val

    stats = {}
    for d in ALL_DIFFS:
        arr = sorted(notes_merged[d], key=lambda x: (float(x["t"]), int(x["d"])))
        seen = set()
        dedup = []
        for n in arr:
            k = (round(float(n["t"]), 1), int(n["d"]))
            if k not in seen:
                seen.add(k)
                dedup.append(n)
        notes_merged[d] = dedup
        bf_c = sum(1 for n in dedup if int(n["d"]) < 4)
        op_c = len(dedup) - bf_c
        h_c = sum(1 for n in dedup if float(n.get("l") or 0) >= 80)
        stats[d] = {"total": len(dedup), "bf": bf_c, "opp": op_c, "holds": h_c, "duets": 0, "chords": 0}

    chart_json = {
        "version": "2.0.0",
        "scrollSpeed": {
            "easy": round(float(sp.get("easy", 1.9)), 2),
            "normal": round(float(sp.get("normal", 2.4)), 2),
            "hard": round(float(sp.get("hard", 3.15)), 2),
            "erect": round(float(sp.get("erect", 3.45)), 2),
            "nightmare": round(float(sp.get("nightmare", 3.75)), 2),
        },
        "events": events,
        "notes": notes_merged,
        "generatedBy": "Friday Night Funkin' - v0.8.6",
    }

    peaks = build_waveform_peaks(voc_full, inst_full, n_bins=1200)
    out_song_dir = os.path.join(MOD_DIR, "songs", sid)
    export_audio_stems(
        voc_full, inst_full, sections, out_song_dir, proj_dir,
        progress_cb=progress_cb,
        player_char=cfg.get("playerChar", "bf"),
        opp_char=cfg.get("opponentChar", "dad"),
        bf_voc_direct=bf_full,
        opp_voc_direct=opp_full,
    )

    if progress_cb:
        progress_cb(95, "Generando banner, partículas y paquete FNF Modder...")

    exp_info = export_mod_package(
        sid, display_title, clean_artist, bpm, chart_json, sections, cfg,
        fast_bursts=fast_bursts,
        synced_lyrics=[],
        banner_cfg=cfg.get("banner"),
    )

    proj = {
        "id": sid,
        "title": display_title,
        "rawTitle": raw_title,
        "artist": clean_artist,
        "sourceFile": "Pistas Modder (Inst + BF + Rival)",
        "sourceUrl": "",
        "modderMultiStem": True,
        "bpm": bpm,
        "engineVersion": 10,
        "someActive": bool(feats_main.get("some_vocals")),
        "refinerActive": bool(feats_main.get("refiner_active")),
        "effectiveSource": "vocals",
        "analysisInfo": {"mode": "modder_multistem", "hasBf": has_bf, "hasOpp": has_opp},
        "appliedDirectives": ["Modo Modder (Pistas separadas)"],
        "fastBursts": fast_bursts,
        "totalDuration": dur_s,
        "duration": dur_s,
        "trimStart": 0.0,
        "trimEnd": dur_s,
        "beats": feats_main.get("beats") or [],
        "downbeats": feats_main.get("downbeats") or [],
        "lyrics": lyrics,
        "syncedLyrics": [],
        "lyricsSource": "none",
        "lrcText": "",
        "banner": exp_info.get("banner") or {},
        "hasVideo": False,
        "whisperLang": feats_main.get("whisper_lang", "en"),
        "baseSections": [dict(s) for s in sections],
        "sections": sections,
        "settings": cfg,
        "peaks": peaks,
        "stats": stats,
        "editableStems": True,
    }
    with open(os.path.join(proj_dir, "project.json"), "w", encoding="utf-8") as f:
        json.dump(proj, f, indent=2, ensure_ascii=False)

    if progress_cb:
        progress_cb(100, "¡Mod multi-pista generado al 100% (Easy → Nightmare)!")

    proj["chart"] = chart_json
    return proj
