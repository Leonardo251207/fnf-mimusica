"""
FNF MiMusica Studio v5.5 — AI Director (Structured & Natural-Language Chart Customization)
Parses user-friendly structured controls + specific Spanish/English orders like:
  - "Haz dueto de 1:10 a 1:45"
  - "Sin notas en 0:50-1:05, pon estrobo"
  - "Boyfriend canta 0:30 a 0:55, mas acordes, sin holds"
  - "Toda la cancion dueto en espejo con escaleras rapidas"
  - "Mas dificil de 1:20 a 1:50"
and applies them deterministically to section structure and 5-difficulty chart generation!
"""
import re
import unicodedata


DEFAULT_AI_DIRECTIVES = {
    "prompt": "",
    "duetFrequency": "auto",    # auto | none | more | all
    "leadSinger": "auto",       # auto | opp_first | bf_first | bf_only | opp_only
    "noteDensity": 1.0,         # 0.65 .. 1.50
    "chordDensity": "normal",   # none | normal | high | extreme
    "holdStyle": "auto",        # auto | long | short | none
    "patternStyle": "official", # official | technical | stairs | trills | mirror | jacks
}


def _norm(text: str) -> str:
    s = unicodedata.normalize("NFKD", str(text or "")).encode("ascii", "ignore").decode("ascii")
    return s.lower().strip()


def _parse_timestamp(tok: str) -> float:
    """Parse '1:25.5', '1:25', '85s', or '85.5' into seconds."""
    tok = tok.strip().lower().rstrip("s")
    if ":" in tok:
        parts = tok.split(":")
        try:
            mins = int(parts[0])
            secs = float(parts[1])
            return max(0.0, mins * 60.0 + secs)
        except ValueError:
            return -1.0
    try:
        return max(0.0, float(tok))
    except ValueError:
        return -1.0


def _fmt_ts(sec: float) -> str:
    s = max(0.0, float(sec))
    m = int(s // 60)
    r = s - m * 60
    if abs(r - round(r)) < 0.05:
        return f"{m}:{int(round(r)):02d}"
    return f"{m}:{r:04.1f}"


# Match time ranges like "1:10 a 1:45", "0:50-1:05", "desde 1:10 hasta 1:45", "50s a 75s", "del 0:30 al 0:50"
_RANGE_RE = re.compile(
    r"(?:(?:desde|del|de|entre|from|en|at)\s+)?"
    r"(?:el\s+minuto\s+|minuto\s+|min\s+)?"
    r"(\d{1,2}:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?s)"
    r"\s*(?:a|al|hasta|to|-|–|—|~|y|and)\s*"
    r"(?:el\s+minuto\s+|minuto\s+|min\s+)?"
    r"(\d{1,2}:\d{2}(?:\.\d+)?|\d+(?:\.\d+)?s)",
    re.IGNORECASE,
)


def resolve_ai_directives(cfg: dict):
    """
    Combine structured `settings.aiDirectives` + free-text `prompt` orders into:
      - `resolved`: dict of effective directives + `timeRules` list
      - `summary`: list of short human-readable Spanish strings confirming each applied rule
    """
    raw_dir = {}
    if isinstance(cfg, dict) and isinstance(cfg.get("aiDirectives"), dict):
        raw_dir = cfg["aiDirectives"]

    d = dict(DEFAULT_AI_DIRECTIVES)
    for k in DEFAULT_AI_DIRECTIVES:
        if k in raw_dir and raw_dir[k] is not None:
            d[k] = raw_dir[k]

    try:
        d["noteDensity"] = round(max(0.65, min(1.50, float(d["noteDensity"]))), 2)
    except Exception:
        d["noteDensity"] = 1.0

    d["timeRules"] = []
    d["overrideDiscoLights"] = None
    d["overrideDuetMirror"] = None
    d["bfVocalRatio"] = str((cfg or {}).get("bfVocalRatio", "auto") if isinstance(cfg, dict) else "auto").strip().lower()
    summary = []

    # Record non-default structured settings first
    duet_labels = {"none": "Sin duetos", "more": "Más duetos (coros)", "all": "Dueto casi total"}
    lead_labels = {
        "opp_first": "Empieza Rival",
        "bf_first": "Empieza Boyfriend",
        "bf_only": "Solo Boyfriend (100%)",
        "opp_only": "Solo Rival",
    }
    chord_labels = {"none": "Acordes: 0%", "high": "Acordes: Alto (Pro)", "extreme": "Acordes: Extremo"}
    hold_labels = {"long": "Holds: Largos", "short": "Holds: Cortos", "none": "Sin holds (Tap)"}
    pat_labels = {
        "technical": "Patrón: Técnico Pro (Jumpstreams + Crossovers)",
        "stairs": "Patrón: Escaleras/Rolls",
        "trills": "Patrón: Trinos",
        "mirror": "Patrón: Simétrico",
        "jacks": "Patrón: Jacks",
    }

    prompt_raw = str(d.get("prompt") or "").strip()
    if prompt_raw:
        # Split on newlines, semicolons, periods (not decimal points!), or commas
        clauses = [c.strip() for c in re.split(r"[\n;,]+|(?<!\d)\.(?!\d)", prompt_raw) if c.strip()]
        for clause in clauses:
            nc = _norm(clause)
            m = _RANGE_RE.search(nc)
            if m:
                t0 = _parse_timestamp(m.group(1))
                t1 = _parse_timestamp(m.group(2))
                if t0 >= 0 and t1 > t0 + 0.15:
                    # Determine action for this exact time range
                    if any(w in nc for w in ("dueto", "duet", "ambos", "los dos", "juntos", "2 jugadores")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": "duet", "intensity": 3})
                        summary.append(f"Dueto [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("estrobo", "strobe", "parpadeo", "doble tiempo")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": "strobe", "intensity": 3})
                        summary.append(f"Estrobo [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("disco", "luces", "drop", "puro drom", "solo musica")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": "disco", "intensity": 3})
                        summary.append(f"Drop Disco [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("sin notas", "sin flechas", "quitar notas", "borrar notas", "silencio", "vacio", "no notes", "silence")):
                        st = "disco" if any(w in nc for w in ("luz", "luces", "disco")) else "silence"
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": st, "intensity": 3 if st == "disco" else 0})
                        summary.append(f"Sin notas [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("melodia", "melody", "synth", "solo guitarra", "instrumental")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": "melody", "intensity": 3})
                        summary.append(f"Melodía [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("mas dificil", "dificil", "acordes", "jumps", "extremo", "rapido", "boost", "harder")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "boost", "intensity": 3})
                        summary.append(f"Boost dificultad [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("mas facil", "suave", "balada", "lento", "chill", "easier")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "chill", "intensity": 0})
                        summary.append(f"Suave [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("boyfriend", " bf", "bf ", "jugador", "yo canto", "player")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": "bf", "intensity": 2})
                        summary.append(f"Boyfriend [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                    elif any(w in nc for w in ("rival", "oponente", "dad", "enemigo", "opponent")):
                        d["timeRules"].append({"t0": round(t0, 2), "t1": round(t1, 2), "action": "section", "type": "opp", "intensity": 2})
                        summary.append(f"Rival [{_fmt_ts(t0)}–{_fmt_ts(t1)}]")
                continue

            # Global natural-language orders
            if any(w in nc for w in ("toda la cancion dueto", "todo dueto", "siempre dueto", "dueto total", "all duet", "full duet")):
                d["duetFrequency"] = "all"
            elif any(w in nc for w in ("sin duetos", "sin dueto", "cero duetos", "no duets", "no duet")):
                d["duetFrequency"] = "none"
            elif any(w in nc for w in ("mas duetos", "muchos duetos", "dueto en coros", "more duets", "duetos")):
                d["duetFrequency"] = "more"

            if any(w in nc for w in ("solo boyfriend", "solo bf", "bf only", "solo jugador", "toda bf")):
                d["leadSinger"] = "bf_only"
            elif any(w in nc for w in ("solo rival", "solo oponente", "opp only")):
                d["leadSinger"] = "opp_only"
            elif any(w in nc for w in ("empieza boyfriend", "empieza bf", "bf primero", "boyfriend primero", "bf first")):
                d["leadSinger"] = "bf_first"
            elif any(w in nc for w in ("empieza rival", "rival primero", "empieza oponente", "opp first")):
                d["leadSinger"] = "opp_first"

            if any(w in nc for w in ("sin acordes", "cero acordes", "no chords", "sin jumps")):
                d["chordDensity"] = "none"
            elif any(w in nc for w in ("muchos acordes", "extremo acordes", "jumpstream", "full jumps", "super dificil")):
                d["chordDensity"] = "extreme"
                d["noteDensity"] = max(d["noteDensity"], 1.25)
            elif any(w in nc for w in ("mas acordes", "mas jumps", "mas dificil", "sube la dificultad", "subir dificultad", "harder")):
                d["chordDensity"] = "high"
                d["noteDensity"] = max(d["noteDensity"], 1.18)

            if any(w in nc for w in ("menos notas", "mas facil", "mas suave", "easier", "chill")):
                d["noteDensity"] = min(d["noteDensity"], 0.78)
            elif any(w in nc for w in ("mas notas", "mas rapido", "mas denso", "more notes")):
                d["noteDensity"] = max(d["noteDensity"], 1.25)

            if any(w in nc for w in ("sin holds", "sin notas largas", "no holds", "quitar holds")):
                d["holdStyle"] = "none"
            elif any(w in nc for w in ("mas holds", "notas largas", "holds largos", "long holds")):
                d["holdStyle"] = "long"
            elif any(w in nc for w in ("holds cortos", "notas cortas", "staccato")):
                d["holdStyle"] = "short"

            if any(w in nc for w in ("tecnico", "technical", "jumpstream", "crossover", "anclas", "desafiante", "patrones pro", "pro 4k")):
                d["patternStyle"] = "technical"
            elif any(w in nc for w in ("escaleras", "escalon", "stairs", "rolls", "streams")):
                d["patternStyle"] = "stairs"
            elif any(w in nc for w in ("trinos", "trills", "alternado")):
                d["patternStyle"] = "trills"
            elif any(w in nc for w in ("espejo", "simetrico", "mirror")):
                d["patternStyle"] = "mirror"
                d["overrideDuetMirror"] = True
            elif "jacks" in nc:
                d["patternStyle"] = "jacks"

            if any(w in nc for w in ("sin luces", "sin disco", "quitar luces", "no disco")):
                d["overrideDiscoLights"] = False
            elif any(w in nc for w in ("mas luces", "con luces", "luces disco")):
                d["overrideDiscoLights"] = True

    if d["duetFrequency"] in duet_labels:
        summary.append(duet_labels[d["duetFrequency"]])
    if d["leadSinger"] in lead_labels:
        summary.append(lead_labels[d["leadSinger"]])
    if abs(d["noteDensity"] - 1.0) >= 0.05:
        summary.append(f"Densidad {d['noteDensity']:.2f}x")
    if d["chordDensity"] in chord_labels:
        summary.append(chord_labels[d["chordDensity"]])
    if d["holdStyle"] in hold_labels:
        summary.append(hold_labels[d["holdStyle"]])
    if d["patternStyle"] in pat_labels:
        summary.append(pat_labels[d["patternStyle"]])
    if d["overrideDiscoLights"] is False:
        summary.append("Luces disco: OFF")
    elif d["overrideDiscoLights"] is True:
        summary.append("Luces disco: ON")
    bvr = str(d.get("bfVocalRatio") or "auto")
    if bvr == "100":
        summary.append("Turno: 100% Boyfriend")
    elif bvr == "duet":
        summary.append("Turno: Dueto total")
    elif bvr not in ("", "auto"):
        try:
            pct_v = int(float(bvr))
            summary.append(f"Turno: {pct_v}% BF / {100 - pct_v}% Rival")
        except Exception:
            pass

    return d, summary


def _split_and_stamp(sections: list, r_t0: float, r_t1: float, new_type: str, new_intensity: int, dur_s: float) -> list:
    """Precisely split existing sections at [r_t0, r_t1] and stamp the user's requested type."""
    a = max(0.0, min(dur_s, float(r_t0)))
    b = max(0.0, min(dur_s, float(r_t1)))
    if b <= a + 0.10:
        return sections

    out = []
    inserted = False
    for s in sections:
        st0, st1 = float(s["t0"]), float(s["t1"])
        if st1 <= a + 0.02 or st0 >= b - 0.02:
            out.append(dict(s))
            continue
        if st0 < a - 0.05:
            left = dict(s)
            left["t1"] = round(a, 2)
            out.append(left)
        if not inserted:
            out.append({"t0": round(a, 2), "t1": round(b, 2), "type": new_type, "intensity": int(new_intensity)})
            inserted = True
        if st1 > b + 0.05:
            right = dict(s)
            right["t0"] = round(b, 2)
            out.append(right)

    if not inserted:
        out.append({"t0": round(a, 2), "t1": round(b, 2), "type": new_type, "intensity": int(new_intensity)})
        out.sort(key=lambda x: x["t0"])
    return out


def apply_section_directives(sections: list, dur_s: float, directives: dict) -> list:
    """Apply global duet/lead directives + exact time-range section overrides cleanly."""
    secs = [dict(s) for s in (sections or [])]
    if not secs or not directives:
        return secs

    duet_freq = directives.get("duetFrequency", "auto")
    lead = directives.get("leadSinger", "auto")

    # 1. Global Duet Frequency directive
    if duet_freq == "none":
        tog = 0
        for s in secs:
            if s["type"] == "duet":
                s["type"] = "bf" if (tog % 2 == 0) else "opp"
                tog += 1
    elif duet_freq == "more":
        for s in secs:
            if s["type"] in ("bf", "opp") and int(s.get("intensity", 1)) >= 2:
                s["type"] = "duet"
                s["intensity"] = 3
    elif duet_freq == "all":
        for s in secs:
            if s["type"] in ("bf", "opp"):
                s["type"] = "duet"
                s["intensity"] = max(2, int(s.get("intensity", 2)))

    # 2. Global Lead Singer / Turn ownership directive
    if lead == "bf_only":
        for s in secs:
            if s["type"] in ("opp", "duet"):
                s["type"] = "bf"
    elif lead == "opp_only":
        for s in secs:
            if s["type"] in ("bf", "duet"):
                s["type"] = "opp"
    elif lead in ("bf_first", "opp_first"):
        want = "bf" if lead == "bf_first" else "opp"
        first_solo = next((s["type"] for s in secs if s["type"] in ("bf", "opp")), None)
        if first_solo and first_solo != want:
            for s in secs:
                if s["type"] == "bf":
                    s["type"] = "opp"
                elif s["type"] == "opp":
                    s["type"] = "bf"

    # 2.5. Explicit "Who Sings" BF Vocal Ratio (Auto | 100% BF | 80% BF | 50/50 | Duet | Custom 0..100%)
    bf_ratio_raw = str(directives.get("bfVocalRatio") or "auto").strip().lower()
    if bf_ratio_raw and bf_ratio_raw != "auto":
        sing_indices = [i for i, s in enumerate(secs) if s["type"] in ("bf", "opp", "duet", "melody")]
        if sing_indices:
            if bf_ratio_raw == "duet":
                for i in sing_indices:
                    secs[i]["type"] = "duet"
                    secs[i]["intensity"] = max(2, int(secs[i].get("intensity", 2)))
            else:
                try:
                    target_pct = max(0.0, min(100.0, float(bf_ratio_raw)))
                except ValueError:
                    target_pct = -1.0
                if target_pct >= 0.0:
                    if target_pct >= 98.0:
                        for i in sing_indices:
                            secs[i]["type"] = "bf"
                    elif target_pct <= 2.0:
                        for i in sing_indices:
                            secs[i]["type"] = "opp"
                    else:
                        # Distribute singing blocks cleanly by duration: Rival opens short/calm verses,
                        # Boyfriend takes the target percentage (prioritizing climaxes, choruses & later turns!)
                        total_sing_dur = sum(max(0.1, float(secs[i]["t1"]) - float(secs[i]["t0"])) for i in sing_indices)
                        want_bf_dur = total_sing_dur * (target_pct / 100.0)
                        # Score each block for BF priority: higher intensity + mid/late song + longer sections
                        scored = []
                        n_s = max(1, len(sing_indices))
                        for rank, i in enumerate(sing_indices):
                            sdur = max(0.1, float(secs[i]["t1"]) - float(secs[i]["t0"]))
                            inten = int(secs[i].get("intensity", 1))
                            # Slightly prefer Rival on the very first verse (classic FNF call-and-response!)
                            intro_pen = -1.2 if (rank == 0 and n_s >= 3 and target_pct < 90.0) else 0.0
                            score = inten * 1.4 + (rank / float(n_s)) * 0.9 + min(sdur, 20.0) * 0.05 + intro_pen
                            scored.append((score, i, sdur))
                        scored.sort(key=lambda x: x[0], reverse=True)
                        acc = 0.0
                        bf_chosen = set()
                        for _, i, sdur in scored:
                            if acc < want_bf_dur or not bf_chosen:
                                bf_chosen.add(i)
                                acc += sdur
                        for i in sing_indices:
                            secs[i]["type"] = "bf" if i in bf_chosen else "opp"

    # 3. Exact Time-Range Section Directives (highest priority!)
    for rule in (directives.get("timeRules") or []):
        if rule.get("action") == "section":
            secs = _split_and_stamp(
                secs, rule["t0"], rule["t1"], rule["type"], rule.get("intensity", 2), dur_s
            )

    # 4. Normalize boundaries & merge touching identical non-turn blocks
    secs = [s for s in secs if float(s["t1"]) > float(s["t0"]) + 0.05]
    secs.sort(key=lambda x: float(x["t0"]))
    if not secs:
        secs = [{"t0": 0.0, "t1": round(dur_s, 2), "type": "bf", "intensity": 1}]
    secs[0]["t0"] = 0.0
    for i in range(1, len(secs)):
        secs[i]["t0"] = secs[i - 1]["t1"]
    secs[-1]["t1"] = round(dur_s, 2)
    for i, s in enumerate(secs):
        s["id"] = f"sec_{i + 1}"
    return secs
