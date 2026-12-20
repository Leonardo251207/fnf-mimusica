"""
FNF MiMusica Studio v8.6 — Interactive Director IA Co-Pilot (100% Local & Instant)

Three integrated superpowers:
  1. Smart Q&A & Error Troubleshooter (explains features, solves Android/PC/YouTube/Psych/voice issues).
  2. Live Song Diagnostics (audits active chart balance, vocals, lyrics, TV-Head, skins & performance).
  3. Natural-Language Time-Based Chart & Note Editing (places exact arrows/holds/patterns by timestamp,
     erases ranges, converts Rival <-> BF <-> Duet turns, and applies quick settings live!).
"""

import re
import unicodedata


def _norm(s: str) -> str:
    txt = str(s or "").strip().lower()
    txt = "".join(c for c in unicodedata.normalize("NFD", txt) if unicodedata.category(c) != "Mn")
    return re.sub(r"\s+", " ", txt)


def _fmt_sec(sec: float) -> str:
    s = max(0.0, float(sec or 0.0))
    m = int(s // 60)
    rem = s - m * 60
    if abs(rem - round(rem)) < 0.05:
        return f"{m}:{int(round(rem)):02d}"
    return f"{m}:{rem:05.2f}"


def _parse_time_token(tok: str) -> float | None:
    s = str(tok or "").strip().lower().replace(",", ".")
    m_col = re.fullmatch(r"(\d{1,2}):(\d{1,2}(?:\.\d+)?)", s)
    if m_col:
        return int(m_col.group(1)) * 60.0 + float(m_col.group(2))
    m_sec = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:s|seg|segs|segundo|segundos)?", s)
    if m_sec:
        return float(m_sec.group(1))
    return None


def _extract_range_and_points(norm_txt: str, cur_sec: float, dur_s: float):
    """
    Extract either a time range `(t0, t1)` or a list of explicit point timestamps `[t1, t2, ...]`.
    Supports:
      - `de 0:30 a 0:38`, `0:30-0:38`, `entre 1:05 y 1:15`, `desde 20s hasta 30s`
      - `en 0:15, 0:16.5, 0:18`, `minuto 1:02`, `segundo 45`
      - `aqui` / `cursor` / `ahora` -> uses `cur_sec`
    """
    dur = max(1.0, float(dur_s or 180.0))

    # 1. Explicit range
    m_rng = re.search(
        r"(?:de|desde|entre|en)?\s*(\d{1,2}:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|seg|segs))\s*"
        r"(?:a|al|hasta|y|-|–|—)\s*"
        r"(\d{1,2}:\d{1,2}(?:\.\d+)?|\d+(?:\.\d+)?\s*(?:s|seg|segs)?)",
        norm_txt,
    )
    if m_rng:
        t0 = _parse_time_token(m_rng.group(1))
        t1 = _parse_time_token(m_rng.group(2))
        if t0 is not None and t1 is not None:
            if t1 < t0:
                t0, t1 = t1, t0
            t0 = max(0.0, min(dur, t0))
            t1 = max(t0 + 0.1, min(dur, t1))
            return (t0, t1), []

    # 2. Explicit timestamp list (mm:ss(.xx) or `segundo X` / `Xs`)
    pts = []
    for m in re.finditer(r"\b(\d{1,2}:\d{1,2}(?:\.\d+)?)\b", norm_txt):
        v = _parse_time_token(m.group(1))
        if v is not None and 0.0 <= v <= dur:
            pts.append(v)
    if not pts:
        for m in re.finditer(r"(?:segundo|seg|en el|en)\s+(\d+(?:\.\d+)?)\b|\b(\d+(?:\.\d+)?)\s*(?:s|seg|segs)\b", norm_txt):
            raw = m.group(1) or m.group(2)
            # Avoid picking up hold duration ("de 1s" / "duracion 2s") or BPM/percent
            start_pos = max(0, m.start() - 14)
            ctx = norm_txt[start_pos : m.start()]
            if any(w in ctx for w in ("hold", "cola", "larga", "duracion", "bpm", "%")):
                continue
            v = _parse_time_token(raw)
            if v is not None and 0.0 <= v <= dur:
                pts.append(v)

    if pts:
        # Remove duplicates keeping order
        uniq = []
        for p in pts:
            if all(abs(p - u) > 0.01 for u in uniq):
                uniq.append(p)
        return None, uniq

    # 3. Relative to playhead (`aqui`, `cursor`, `ahora`, `este compas`)
    if any(w in norm_txt for w in ("aqui", "cursor", "ahora", "este punto", "este compas", "esta parte")):
        t = max(0.0, min(dur, float(cur_sec or 0.0)))
        return None, [t]

    return None, []


def _parse_hold_ms(norm_txt: str) -> float:
    m_ms = re.search(r"(?:hold|cola|larga|sostenida)[^\d]{0,12}(\d+(?:\.\d+)?)\s*ms", norm_txt)
    if m_ms:
        return max(0.0, min(4000.0, float(m_ms.group(1))))
    m_s = re.search(r"(?:hold|cola|larga|sostenida)[^\d]{0,12}(\d+(?:\.\d+)?)\s*(?:s|seg|segs|segundo|segundos)\b", norm_txt)
    if m_s:
        return max(0.0, min(4000.0, float(m_s.group(1)) * 1000.0))
    if any(w in norm_txt for w in ("nota larga", "con hold", "pon un hold", "pon hold", "agrega hold")):
        return 450.0
    return 0.0


def _detect_side(norm_txt: str) -> str:
    if any(w in norm_txt for w in ("dueto", "ambos", "los dos", "juntos", "espejo")):
        return "duet"
    if any(w in norm_txt for w in ("rival", "dad", "oponente", "enemigo", "contrincante")):
        return "opp"
    if any(w in norm_txt for w in ("bf", "boyfriend", "jugador", "para mi", "mio", "mia")):
        return "bf"
    return "bf"


def _detect_lanes_4k(norm_txt: str) -> list[int]:
    lanes = []
    if any(w in norm_txt for w in ("izquierda", "izq", "left", "←")):
        lanes.append(0)
    if any(w in norm_txt for w in ("abajo", "down", "↓")):
        lanes.append(1)
    if any(w in norm_txt for w in ("arriba", "up", "↑")):
        lanes.append(2)
    if any(w in norm_txt for w in ("derecha", "der", "right", "→")):
        lanes.append(3)
    return lanes


def _dedupe_sort(notes: list) -> list:
    notes.sort(key=lambda n: (float(n.get("t", 0.0)), int(n.get("d", 0))))
    seen = set()
    out = []
    for n in notes:
        key = (int(round(float(n.get("t", 0.0)))), int(n.get("d", 0)))
        if key not in seen:
            seen.add(key)
            out.append(n)
    return out


# =============================================================================
# 1. LIVE SONG DIAGNOSTICS
# =============================================================================
def _diagnose_project(project: dict | None, diff: str = "hard") -> dict:
    if not project:
        return {
            "reply": (
                "Aún no tienes ninguna canción abierta.\n\n"
                "• **Sube un MP3/WAV** o pega un **enlace de YouTube** en la barra izquierda.\n"
                "• Si eres modder con pistas separadas (`Inst + Voz BF + Voz Rival`), usa **Modo Modder**.\n"
                "En cuanto abras una canción, puedo diagnosticarla completa y colocar notas por tiempo contigo."
            ),
            "quickReplies": ["¿Cómo instalar en Android?", "¿Por qué falla YouTube?", "¿Cómo usar Modo Modder?"],
        }

    title = project.get("title") or project.get("id") or "Tu canción"
    bpm = float(project.get("bpm") or 120.0)
    dur = float(project.get("duration") or 0.0)
    cfg = project.get("settings") or {}
    notes_map = (project.get("chart") or {}).get("notes") or {}
    notes = notes_map.get(diff) or notes_map.get("hard") or []
    bf_n = sum(1 for n in notes if int(n.get("d", 0)) < 4)
    opp_n = sum(1 for n in notes if int(n.get("d", 0)) >= 4)
    tot = len(notes)
    bf_pct = int(round((bf_n / max(1, tot)) * 100)) if tot else 0
    nps = round(bf_n / max(1.0, dur), 2)
    lyrics_cnt = len(project.get("syncedLyrics") or [])
    has_vid = bool(project.get("hasVideo"))
    opp_char = cfg.get("opponentChar") or "dad"
    perf = cfg.get("perfMode") or "full"

    tips = []
    if tot < 20:
        tips.append("⚠️ Hay muy pocas notas en esta dificultad. Prueba **Fuente de flechas → Puro Ritmo** o sube sensibilidad a **Detallada**.")
    if tot >= 20 and bf_pct < 38:
        tips.append(f"⚠️ Boyfriend solo canta el **{bf_pct}%** de las notas. Puedes decirme **\"Haz que Boyfriend cante 70%\"** para equilibrarlo.")
    if lyrics_cnt == 0 and project.get("effectiveSource") != "melody":
        tips.append("📝 No hay letra sincronizada aún: ve a **Letra → Buscar letra exacta** para mostrar subtítulos en batalla.")
    if has_vid and opp_char != "dad":
        tips.append(f"📺 Tienes TV-Head activo sobre **{opp_char}**: la calibración automática v8.6 ya lo ajusta, y puedes afinarlo visualmente en **Portada & TV → Calibrar TV**.")
    if not tips:
        tips.append("✅ ¡Todo se ve muy bien balanceado! Ya está listo para jugar en PC, Android ZIP o Psych ZIP.")

    reply = (
        f"🩺 **Diagnóstico de «{title}» ({diff.upper()})**\n"
        f"• **Ritmo:** `{bpm:.1f} BPM` · **Duración:** `{_fmt_sec(dur)}` · **Velocidad BF:** `{nps} notas/seg`\n"
        f"• **Reparto:** `{tot}` notas totales (**BF {bf_pct}%** / Rival {100 - bf_pct}%)\n"
        f"• **Extras:** Subtítulos `{lyrics_cnt}` líneas · TV-Head `{'Activo' if has_vid else 'Sin video'}` · Rendimiento `{perf}`\n\n"
        + "\n".join(tips)
    )
    return {
        "reply": reply,
        "quickReplies": [
            "Haz que Boyfriend cante 75%",
            "Pon una escalera de BF aquí",
            "Activa modo ligero",
            "¿Cómo mejorar la precisión?",
        ],
    }


# =============================================================================
# 2. KNOWLEDGE BASE & ERROR TROUBLESHOOTER (PLAIN SPANISH)
# =============================================================================
_FAQ_RULES = [
    (
        ("no se oye", "no se escucha", "rival mudo", "sin voz", "solo se escucha", "sin voces", "soundtrack sin voz", "mudo"),
        "🔊 **Solución: Rival mudo o canción sin voces**\n"
        "1. En **v8.5+**, el Studio genera automáticamente `Voices-<tu_skin>.ogg` y `Voices-<rival>.ogg` exactos y en Psych Engine mezcla ambas voces sin pérdida.\n"
        "2. Si esta canción la creaste en una versión anterior, solo pulsa **Guardar en FNF** (en PC) o vuelve a descargar **Android ZIP / Psych ZIP**: regenerará las pistas vocales al instante.\n"
        "3. Verifica arriba en la vista previa que esté seleccionado **Mezcla** (no *Solo Inst*).",
        ["Diagnosticar esta canción", "¿Cómo exportar para Android?", "¿Cómo exportar para Psych Engine?"],
    ),
    (
        ("youtube", "anti-bot", "bot", "sign in", "inicia sesion", "cookies", "bloquea", "no descarga"),
        "▶️ **Solución: Error anti-bot / bloqueo al importar de YouTube**\n"
        "• YouTube a veces bloquea descargas si no detecta una sesión iniciada.\n"
        "• **En PC:** Abre YouTube en Chrome o Edge con tu cuenta iniciada y vuelve a pegar el enlace.\n"
        "• **Alternativa 100% infalible (PC y Móvil):** Descarga el audio `.mp3` desde tu navegador y súbelo con **Subir 1 o varios audios** (siempre funciona sin bloqueos).",
        ["¿Cómo usar Modo Modder?", "¿Cómo poner video TV-Head?", "¿Cómo hacer que procese más rápido?"],
    ),
    (
        ("android", "celular", "telefono", "movil", "play store", "zip", "instalar en celular", "colab"),
        "📱 **Cómo jugar en Android (FNF Mobile oficial 0.8.6–0.8.9+)**\n"
        "1. Instala **Friday Night Funkin' Mobile** oficial (Google Play) y ábrelo una vez.\n"
        "2. En el Studio toca **Android ZIP**, marca las canciones que quieras (puedes activar **⚡ Modo Ligero** si tu cel es gama baja) y descárgalo.\n"
        "3. Abre FNF Mobile → **Options → Open Data Folder → `mods/`** y copia **`MiMusica.zip` directo SIN descomprimir**.\n"
        "4. Reinicia el juego, entra a **Freeplay** y juega. *(Si usas Colab otro día, carga tu `MiMusica.zip` anterior para no perder canciones ni playlists.)*",
        ["¿Se traba en celular gama baja?", "¿Cómo usar Psych Engine?", "¿Cómo usar Playlists en el juego?"],
    ),
    (
        ("psych", "psych engine", "0.7.3", "0.6.3", "1.0"),
        "🟣 **Cómo usar tu mod en Psych Engine (PC o Android)**\n"
        "1. Toca el botón morado **Psych ZIP**, elige las canciones que quieres incluir y descárgalo.\n"
        "2. Extrae la carpeta **`MiMusica-Psych/`** dentro de `PsychEngine/mods/`.\n"
        "3. Abre Psych Engine → menú **Mods** → activa **Mi Musica Mod Pack** → entra a **Freeplay**.\n"
        "*(Incluye 5 dificultades, `Inst.ogg` + `Voices.ogg` mezcladas para BF y Rival, y subtítulos en Lua.)*",
        ["¿Cómo instalar en Android?", "Diagnosticar esta canción"],
    ),
    (
        ("lento", "tarda", "horas", "traba", "lag", "calienta", "gama baja", "ligero", "rendimiento", "optimizar", "fps"),
        "⚡ **Optimizar rendimiento (PC lenta o Celular gama baja)**\n"
        "• **Para procesar canciones 5x más rápido en PC modesta:** Al importar elige **Velocidad de IA → ⚡ Rápido CPU (~15s)**.\n"
        "• **Para jugar a 60 FPS sin lag ni sobrecalentamiento:** En **Avanzado** elige **⚡ Ligero** (quita luces, confeti, cámara y TV-Head) o marca **⚡ Modo Ligero** dentro de **Android ZIP**.\n"
        "• También puedes decirme aquí mismo **\"Activa modo ligero\"** y lo configuro por ti.",
        ["Activa modo ligero", "Diagnosticar esta canción"],
    ),
    (
        ("tv", "tele", "television", "pantalla", "cabeza", "chueca", "desalineada", "flotando", "flota", "suelo", "piso"),
        "📺 **TV-Head y posición de personajes (Suelo)**\n"
        "• Desde **v8.6**, el Studio mide automáticamente los pies y la cabeza real de los **37 personajes** (y de cualquier skin personalizada en `mods/`) para que **no floten** y la TV encaje en su cabeza.\n"
        "• ¿Quieres ajustar la TV al milímetro? Ve a la pestaña **Portada & TV → Calibración manual de TV-Head** y mueve **X, Y y Tamaño** viendo la vista previa en vivo sobre tu Rival.\n"
        "• Recuerda pulsar **Guardar en FNF** después de ajustar para que el juego use la nueva posición.",
        ["¿Cómo poner mi propia skin?", "Diagnosticar esta canción"],
    ),
    (
        ("skin", "personaje", "custom", "propia skin", "cambiar personaje", "gf", "rival"),
        "🎭 **Cambiar skins y agregar tu propia skin personalizada**\n"
        "• En la pestaña **Canción**, toca **👁️ Catálogo visual** para elegir entre las **37 skins reales** viendo su sprite oficial.\n"
        "• **¿Tienes una skin personalizada?** Coloca su carpeta mod dentro de `funkin-windows-64bit/mods/` (con `data/characters/<tu_skin>.json` y sus sprites Sparrow/AnimateAtlas). El Studio la detecta **automáticamente**, muestra su imagen real y calibra suelo y TV-Head al 100%.",
        ["TV-Head y personajes flotando", "Diagnosticar esta canción"],
    ),
    (
        ("modder", "pistas separadas", "stems", "inst", "voices-bf", "mi mod", "dos audios"),
        "🎛️ **Cómo usar el Modo Modder (Pistas separadas)**\n"
        "1. Pulsa **🎛️ Modo Modder** en el menú izquierdo.\n"
        "2. Sube por separado **Instrumental (`Inst`)**, **Voz Boyfriend** y **Voz Rival** (puedes subir solo una voz o las dos).\n"
        "3. La IA omite Demucs (5x más rápido), genera las flechas de BF solo desde `Voz BF`, las del Rival solo desde `Voz Rival`, respeta duetos simultáneos y conserva tus audios intactos.",
        ["Diagnosticar esta canción", "¿Cómo exportar para Psych Engine?"],
    ),
    (
        ("division de voces", "rap 1v1", "1v1", "solista", "dueto", "quien canta", "porcentaje", "turnos"),
        "🎤 **Cómo funciona División de Voces y ¿Quién canta?**\n"
        "• **Auto:** Detecta si hay 1 cantante, colaboración o batalla 1v1.\n"
        "• **Batalla Rap 1v1:** Mantiene al personaje 1 en el Rival y al personaje 2 en Boyfriend sin mezclarlos.\n"
        "• **Solista:** Divide 1 sola voz en turnos clásicos FNF (Rival ↔ BF).\n"
        "• **¿Quién canta? (`% BF`):** Fuerza cuánto cantas tú (`100% BF`, `80%`, `50/50` o personalizado). También puedes escribirme **\"Haz que Boyfriend cante 80%\"**.",
        ["Haz que Boyfriend cante 80%", "Haz dueto de 0:30 a 0:45", "Diagnosticar esta canción"],
    ),
    (
        ("subtitulo", "subtitulos", "letra", "lyrics", "lrclib", "no coincide la letra"),
        "📝 **Subtítulos exactos y corrección en móvil**\n"
        "• En la pestaña **Letra**, pulsa **Buscar letra exacta** o pega la letra oficial (o su URL de Letras.com/Genius) y pulsa **Sincronizar y guardar** — la IA alinea cada renglón con la voz real sin modificar tu texto.\n"
        "• En **v8.6**, los subtítulos en juego se ajustan automáticamente al ancho de `camHUD` (máx. 68% y 2 líneas compactas) para que **nunca se corten ni estorben en móvil**.",
        ["Diagnosticar esta canción"],
    ),
    (
        ("desfas", "sincron", "adelant", "atras", "bpm", "puro ritmo", "sin voz", "instrumental"),
        "🎯 **Mejorar sincronía y canciones sin voz**\n"
        "• **Si las flechas van ligeramente antes o después:** En la pestaña **Canción** ajusta **Sincronía (ms)** (`-150` a `+150 ms`) y prueba con **Solo Voz + Clic**.\n"
        "• **Si tu canción es puro instrumental / electrónica sin voz:** Elige **Fuente de flechas → Puro Ritmo** y pulsa **Re-analizar IA**.\n"
        "• **Para corregir un segundo puntual:** Dime aquí mismo *\"Pon una escalera de BF de 0:30 a 0:34\"* o *\"Borra las notas de 0:50 a 0:55\"*.",
        ["Pon una escalera de BF aquí", "Diagnosticar esta canción"],
    ),
    (
        ("playlist", "spotify", "cola", "siguiente cancion", "f8"),
        "♫ **Playlists tipo Spotify en FNF**\n"
        "1. Entra a la vista **Playlists** arriba, crea tu lista y pulsa **Guardar en FNF**.\n"
        "2. Dentro de FNF Freeplay pulsa **`P`** (o el botón táctil **PLAYLISTS** en móvil) y dale Enter para jugar canción tras canción.\n"
        "3. Pulsa **`Q`** sobre una canción en Freeplay para sumarla a tu Cola Rápida, y **`F8`** en batalla para saltar a la siguiente.",
        ["¿Cómo instalar en Android?", "Diagnosticar esta canción"],
    ),
    (
        ("confeti", "particula", "particulas", "rosas", "elementos"),
        "🎉 **Confeti / Partículas temáticas en clímax**\n"
        "• En drops y partes intensas caen figuras relacionadas a tu canción (*Elementos químicos*, *Notas musicales*, *Fuego*, *Terror/Glitch*, *Neón*, *Estrellas*, o *Rosas* como genérico).\n"
        "• Puedes cambiarlo en **Avanzado → Confeti temático** o decirme aquí mismo **\"Pon confeti de rosas\"** o **\"Quita el confeti\"**.",
        ["Pon confeti de notas musicales", "Pon confeti de rosas", "Activa modo ligero"],
    ),
    (
        ("que puedes hacer", "ayuda", "como funcionas", "comandos", "ejemplos", "hola", "buenas"),
        "🤖 **¡Hola! Soy tu Director IA.** Puedo ayudarte de 3 formas al instante:\n\n"
        "1. **🎯 Colocar y editar flechas por tiempo:**\n"
        "   • *\"Pon flecha izquierda de BF en 0:30\"*\n"
        "   • *\"Pon un hold arriba de BF en 0:45 de 1s\"*\n"
        "   • *\"Pon una escalera de BF de 1:00 a 1:06\"*\n"
        "   • *\"Borra las notas de 0:50 a 1:00\"*\n"
        "   • *\"Haz dueto de 1:15 a 1:30\"*\n"
        "2. **🩺 Diagnosticar tu canción actual:** Reviso balance BF/Rival, velocidad, subtítulos y TV-Head.\n"
        "3. **❓ Resolver cualquier duda o error del mod:** Android, Psych Engine, YouTube anti-bot, voces, skins, TV-Head o lag.",
        ["Diagnosticar esta canción", "Pon una escalera de BF aquí", "¿Cómo instalar en Android?", "TV-Head y personajes flotando"],
    ),
]


# =============================================================================
# 3. NATURAL-LANGUAGE CHART / NOTE / SETTINGS COMMAND EXECUTOR
# =============================================================================
def _try_execute_chart_or_settings(norm_txt: str, project: dict | None, diff: str, cur_sec: float) -> dict | None:
    # A) Quick global settings commands (work whenever a project is loaded)
    if project:
        # 1. Performance preset command
        if any(w in norm_txt for w in ("modo ligero", "activar ligero", "activa ligero", "quitar efectos", "quita efectos", "optimiza para celular")):
            return {
                "reply": "⚡ **Modo Ligero activado** (sin luces, confeti, cámara ni TV-Head, escenario ligero `mainStage`).\nPulsa **Guardar en FNF** (o exporta **Android ZIP**) para aplicarlo al juego.",
                "settingsPatch": {"perfMode": "lite", "particlesEnabled": False, "particlesTheme": "off", "discoLights": False, "cameraDynamics": False, "tvHeadEnabled": False, "stage": "mainStage"},
                "quickReplies": ["Diagnosticar esta canción", "¿Cómo instalar en Android?"],
            }
        if any(w in norm_txt for w in ("modo completo", "activar todos los efectos", "activa efectos")):
            return {
                "reply": "✨ **Modo Completo activado** (luces disco, confeti, cámara dinámica y TV-Head).",
                "settingsPatch": {"perfMode": "full", "particlesEnabled": True, "particlesTheme": "auto", "discoLights": True, "cameraDynamics": True, "tvHeadEnabled": True},
                "quickReplies": ["Diagnosticar esta canción"],
            }

        # 2. Confetti / Particle theme command
        if any(w in norm_txt for w in ("confeti", "particula")):
            theme_map = [
                (("quita", "desactiva", "sin confeti", "apaga", "off"), "off", "Desactivado"),
                (("elemento", "quimic", "atomo"), "elements", "Elementos Químicos"),
                (("nota", "musica", "clasic"), "notes", "Notas Musicales"),
                (("fuego", "rayo", "rap"), "fire", "Fuego y Rayos"),
                (("terror", "fnaf", "glitch", "miedo"), "horror", "Terror y Glitch"),
                (("neon", "diamante", "edm", "electron"), "neon", "Neón y Diamantes"),
                (("estrella", "espacio", "retro"), "stars", "Estrellas y Destellos"),
                (("rosa", "petalo", "flor"), "roses", "Rosas y Pétalos"),
                (("auto",), "auto", "Auto"),
            ]
            for keys, val, lbl in theme_map:
                if any(k in norm_txt for k in keys):
                    return {
                        "reply": f"🎉 Confeti temático cambiado a **{lbl}**. Pulsa **Guardar en FNF** para verlo en batalla.",
                        "settingsPatch": {"particlesTheme": val, "particlesEnabled": (val != "off")},
                        "quickReplies": ["Diagnosticar esta canción"],
                    }

        # 3. Who sings (% Boyfriend) command
        m_pct = re.search(r"(?:boyfriend|bf|yo|jugador)[^%\d]{0,18}(\d{1,3})\s*%", norm_txt)
        if not m_pct:
            m_pct = re.search(r"(\d{1,3})\s*%\s*(?:de\s+)?(?:boyfriend|bf|jugador)", norm_txt)
        if m_pct or any(w in norm_txt for w in ("todo boyfriend", "solo boyfriend", "100% bf", "canta todo bf")):
            pct = 100 if not m_pct else max(0, min(100, int(m_pct.group(1))))
            return {
                "reply": f"🎤 Reparto actualizado a **{pct}% Boyfriend / {100 - pct}% Rival**.\nRecalculando la vista previa de turnos y flechas...",
                "settingsPatch": {"bfVocalRatio": str(pct)},
                "rebuildSuggested": True,
                "quickReplies": ["Diagnosticar esta canción", "Pon una escalera de BF aquí"],
            }

    # B) Direct time-based note / pattern / erase / turn edits
    is_place = any(w in norm_txt for w in ("pon ", "pone ", "ponme ", "coloca", "agrega", "anade", "crea ", "mete ", "inserta", "dibuja"))
    is_erase = any(w in norm_txt for w in ("borra", "elimina", "quita las notas", "quita notas", "quita flechas", "limpia las notas", "sin notas"))
    is_turn = any(w in norm_txt for w in ("haz dueto", "pon dueto", "cambia a boyfriend", "cambia a bf", "cambia a rival", "pasa a boyfriend", "pasa a bf", "pasa a rival", "turno de", "drop disco", "estrobo"))

    if not (is_place or is_erase or is_turn):
        return None

    if not project or not project.get("chart"):
        return {
            "reply": "Abre primero una canción en el menú izquierdo para que pueda colocar o editar sus notas.",
            "quickReplies": ["¿Qué puedes hacer?"],
        }

    dur_s = float(project.get("duration") or 180.0)
    bpm = max(40.0, float(project.get("bpm") or 120.0))
    step_s = (60.0 / bpm) / 2.0  # crisp 1/8 beat step by default
    if any(w in norm_txt for w in ("rapida", "rapido", "veloz", "1/16", "rafaga", "trino")):
        step_s = (60.0 / bpm) / 4.0  # 1/16 beat rapid flow
    elif any(w in norm_txt for w in ("lenta", "lento", "suave", "1/4")):
        step_s = 60.0 / bpm

    rng, pts = _extract_range_and_points(norm_txt, cur_sec, dur_s)
    if rng is None and not pts:
        # Helpful prompt teaching exact time syntax!
        return {
            "reply": (
                "Indícame el **tiempo exacto** donde quieres que edite las notas (o escribe **\"aquí\"** para usar el cursor actual `"
                f"{_fmt_sec(cur_sec)}`).\n\n"
                "**Ejemplos:**\n"
                "• *\"Pon flecha arriba de BF en 0:30\"*\n"
                "• *\"Pon una escalera de BF de 0:40 a 0:46\"*\n"
                "• *\"Borra las notas de 1:00 a 1:10\"*"
            ),
            "quickReplies": ["Pon una escalera de BF aquí", "Pon notas de BF aquí", "Haz dueto aquí"],
        }

    notes_map = project["chart"].get("notes") or {}
    notes = [dict(n) for n in (notes_map.get(diff) or [])]
    side = _detect_side(norm_txt)
    hold_ms = _parse_hold_ms(norm_txt)

    # --- 1) ERASE NOTES ---
    if is_erase:
        if rng:
            t0_ms, t1_ms = rng[0] * 1000.0, rng[1] * 1000.0
            span_lbl = f"{_fmt_sec(rng[0])} – {_fmt_sec(rng[1])}"
            seek_t = rng[0]
        else:
            t0_ms = (pts[0] - 0.18) * 1000.0
            t1_ms = (pts[-1] + 0.18) * 1000.0
            span_lbl = ", ".join(_fmt_sec(p) for p in pts)
            seek_t = pts[0]

        only_bf = ("bf" in norm_txt or "boyfriend" in norm_txt) and ("rival" not in norm_txt)
        only_opp = ("rival" in norm_txt or "dad" in norm_txt) and ("bf" not in norm_txt and "boyfriend" not in norm_txt)
        kept = []
        removed = 0
        for n in notes:
            in_win = (t0_ms <= float(n.get("t", 0.0)) <= t1_ms)
            if in_win:
                d_val = int(n.get("d", 0))
                if only_bf and d_val >= 4:
                    kept.append(n)
                    continue
                if only_opp and d_val < 4:
                    kept.append(n)
                    continue
                removed += 1
            else:
                kept.append(n)
        return {
            "reply": f"🗑 Listo: borré **{removed} nota(s)** en `{span_lbl}` (dificultad **{diff.upper()}**).\nPulsa **Espacio** para revisar o **Ctrl+Z** si quieres deshacer.",
            "notesModified": True,
            "chartNotes": kept,
            "seekToSec": seek_t,
            "quickReplies": ["Pon una escalera de BF aquí", "Diagnosticar esta canción"],
        }

    # --- 2) CONVERT RANGE TO DUET / BF / RIVAL / DISCO ---
    if is_turn and not any(w in norm_txt for w in ("escalera", "trino", "zig", "ola", "acorde", "flecha", "nota", "hold")):
        t0, t1 = rng if rng else (max(0.0, pts[0]), min(dur_s, pts[0] + (60.0 / bpm) * 8.0))
        t0_ms, t1_ms = t0 * 1000.0, t1 * 1000.0
        in_rng = [n for n in notes if t0_ms <= float(n.get("t", 0.0)) <= t1_ms]

        if "disco" in norm_txt or "estrobo" in norm_txt:
            kept = [n for n in notes if not (t0_ms <= float(n.get("t", 0.0)) <= t1_ms)]
            return {
                "reply": f"🪩 Drop sin notas aplicado en `{_fmt_sec(t0)} – {_fmt_sec(t1)}` (eliminadas {len(in_rng)} notas en **{diff.upper()}**).",
                "notesModified": True,
                "chartNotes": kept,
                "seekToSec": t0,
                "quickReplies": ["Diagnosticar esta canción"],
            }

        if side == "duet":
            added = 0
            for n in list(in_rng):
                d_val = int(n.get("d", 0))
                mirror_d = (4 + (3 - (d_val % 4))) if d_val < 4 else (3 - (d_val % 4))
                clone = {"t": n["t"], "d": mirror_d}
                if n.get("l"):
                    clone["l"] = n["l"]
                notes.append(clone)
                added += 1
            notes = _dedupe_sort(notes)
            return {
                "reply": f"👥 **Dueto espejo** creado en `{_fmt_sec(t0)} – {_fmt_sec(t1)}` (+**{added}** notas en **{diff.upper()}**). Pulsa **Espacio** para probarlo.",
                "notesModified": True,
                "chartNotes": notes,
                "seekToSec": t0,
                "quickReplies": ["Diagnosticar esta canción"],
            }

        # Convert existing notes in range to BF or Rival
        changed = 0
        for n in notes:
            if t0_ms <= float(n.get("t", 0.0)) <= t1_ms:
                lane4 = int(n.get("d", 0)) % 4
                new_d = lane4 if side == "bf" else (4 + lane4)
                if new_d != n["d"]:
                    n["d"] = new_d
                    changed += 1
        notes = _dedupe_sort(notes)
        who_lbl = "Boyfriend (Tú)" if side == "bf" else "Rival"
        return {
            "reply": f"🔁 Convertidas **{changed} notas** en `{_fmt_sec(t0)} – {_fmt_sec(t1)}` al lado de **{who_lbl}** (**{diff.upper()}**).",
            "notesModified": True,
            "chartNotes": notes,
            "seekToSec": t0,
            "quickReplies": ["Diagnosticar esta canción"],
        }

    # --- 3) PLACE PATTERNS OR EXACT NOTES BY TIMESTAMP ---
    is_stairs_down = ("escalera" in norm_txt and any(w in norm_txt for w in ("baja", "abajo", "desc", "reves")))
    is_stairs = "escalera" in norm_txt
    is_zigzag = any(w in norm_txt for w in ("zig", "ola", "pendulo"))
    is_trill = "trino" in norm_txt
    is_chords = any(w in norm_txt for w in ("acorde", "doble", "salto", "jump"))
    explicit_lanes = _detect_lanes_4k(norm_txt)

    def _emit_note(t_sec: float, lane4: int, h_ms: float = 0.0):
        t_ms = round(max(0.0, t_sec) * 1000.0, 2)
        bases = [0, 4] if side == "duet" else ([4] if side == "opp" else [0])
        for b in bases:
            d_val = b + (3 - lane4 if (side == "duet" and b == 4) else lane4)
            obj = {"t": t_ms, "d": d_val}
            if h_ms >= 100:
                obj["l"] = round(h_ms, 1)
            notes.append(obj)

    added_count = 0
    if rng or is_stairs or is_zigzag or is_trill or is_chords:
        if rng:
            t0, t1 = rng
        else:
            t0 = pts[0]
            t1 = min(dur_s, t0 + max(step_s * 8.0, (60.0 / bpm) * 4.0))

        # Pattern lane sequences
        if is_stairs_down:
            seq = [3, 2, 1, 0]
            pat_lbl = "Escalera descendente (→↑↓←)"
        elif is_stairs:
            seq = [0, 1, 2, 3]
            pat_lbl = "Escalera 4K (←↓↑→)"
        elif is_zigzag:
            seq = [0, 1, 2, 3, 2, 1]
            pat_lbl = "Ola Zig-Zag (←↓↑→↑↓)"
        elif is_trill:
            seq = [0, 3, 1, 2]
            pat_lbl = "Trino 2 manos"
        elif explicit_lanes:
            seq = explicit_lanes
            pat_lbl = "Notas personalizadas"
        else:
            seq = [0, 1, 2, 3]
            pat_lbl = "Acordes dobles" if is_chords else "Secuencia rítmica 4K"

        t_cur = t0
        idx = 0
        before_n = len(notes)
        while t_cur <= t1 + 0.015 and idx < 256:
            l4 = seq[idx % len(seq)]
            _emit_note(t_cur, l4, hold_ms)
            if is_chords:
                pair = {0: 3, 3: 0, 1: 2, 2: 1}[l4]
                _emit_note(t_cur, pair, hold_ms)
            t_cur += step_s
            idx += 1
        notes = _dedupe_sort(notes)
        added_count = max(0, len(notes) - before_n)
        who_lbl = "Dueto (Ambos)" if side == "duet" else ("Rival" if side == "opp" else "Boyfriend")
        return {
            "reply": (
                f"🎯 ¡Listo! Coloqué **{pat_lbl}** para **{who_lbl}** en `{_fmt_sec(t0)} – {_fmt_sec(t1)}` "
                f"(+**{added_count} notas** en **{diff.upper()}**).\n"
                f"Moví el cursor a `{_fmt_sec(t0)}` — pulsa **Espacio** para probarlo y **Guardar en FNF** cuando te guste."
            ),
            "notesModified": True,
            "chartNotes": notes,
            "seekToSec": t0,
            "quickReplies": ["Borra las notas de " + _fmt_sec(t0) + " a " + _fmt_sec(t1), "Diagnosticar esta canción"],
        }

    # Exact point placement (1 or more specific timestamps!)
    before_n = len(notes)
    lane_names = ["← Izquierda", "↓ Abajo", "↑ Arriba", "→ Derecha"]
    for i, t_pt in enumerate(pts):
        lanes_to_put = explicit_lanes if explicit_lanes else [i % 4]
        for l4 in lanes_to_put:
            _emit_note(t_pt, l4, hold_ms)
    notes = _dedupe_sort(notes)
    added_count = max(0, len(notes) - before_n)
    who_lbl = "Dueto" if side == "duet" else ("Rival" if side == "opp" else "Boyfriend")
    pts_lbl = ", ".join(_fmt_sec(p) for p in pts[:6]) + ("..." if len(pts) > 6 else "")
    dir_lbl = ", ".join(lane_names[l] for l in explicit_lanes) if explicit_lanes else "flujo 4K"
    hold_txt = f" con Hold `{int(round(hold_ms))} ms`" if hold_ms >= 100 else ""
    return {
        "reply": (
            f"✅ Coloqué **+{added_count} nota(s)** ({dir_lbl}{hold_txt}) para **{who_lbl}** en `{pts_lbl}` (**{diff.upper()}**).\n"
            f"Cursor posicionado en `{_fmt_sec(pts[0])}` — pulsa **Espacio** para verificar."
        ),
        "notesModified": True,
        "chartNotes": notes,
        "seekToSec": pts[0],
        "quickReplies": ["Pon una escalera de BF aquí", "Diagnosticar esta canción"],
    }


# =============================================================================
# MAIN ENTRYPOINT
# =============================================================================
def handle_assistant_message(
    message: str,
    project: dict | None = None,
    diff: str = "hard",
    cur_sec: float = 0.0,
) -> dict:
    """Process any user question, diagnostic request, or time-based chart command cleanly."""
    raw = str(message or "").strip()
    if not raw:
        return {
            "reply": "Escríbeme una duda sobre el mod, un error que te salió o indícame dónde colocar notas (ej. *\"Pon una escalera de BF de 0:30 a 0:35\"*).",
            "quickReplies": ["Diagnosticar esta canción", "Pon una escalera de BF aquí", "¿Qué puedes hacer?"],
        }

    norm = _norm(raw)

    # 1. Song diagnosis
    if any(w in norm for w in ("diagnostic", "revisa esta", "revisa la cancion", "revisa mi cancion", "que le falta", "como esta mi cancion", "estado de la cancion")):
        return _diagnose_project(project, diff=diff)

    # 2. Direct chart / note / settings commands
    cmd_res = _try_execute_chart_or_settings(norm, project, diff=diff, cur_sec=cur_sec)
    if cmd_res is not None:
        return cmd_res

    # 3. Knowledge base & error troubleshooting
    best_match = None
    best_score = 0
    for keywords, answer, qrs in _FAQ_RULES:
        score = sum(2 if len(k) > 5 else 1 for k in keywords if k in norm)
        if score > best_score:
            best_score = score
            best_match = (answer, qrs)
    if best_match:
        return {"reply": best_match[0], "quickReplies": best_match[1]}

    # 4. Smart helpful fallback explaining everything Director IA can do
    return {
        "reply": (
            "Puedo ayudarte con eso. Dime si quieres:\n"
            "• **Colocar notas por tiempo:** *\"Pon flecha arriba de BF en 0:30\"*, *\"Pon escalera de BF de 0:40 a 0:45\"* o *\"Borra notas de 1:00 a 1:05\"*\n"
            "• **Cambiar turnos o efectos:** *\"Haz que Boyfriend cante 80%\"*, *\"Activa modo ligero\"* o *\"Pon confeti de rosas\"*\n"
            "• **Resolver dudas o errores:** pregúntame sobre **Android**, **Psych Engine**, **YouTube anti-bot**, **voces mudas**, **TV-Head**, **skins personalizadas** o **lag**."
        ),
        "quickReplies": ["Diagnosticar esta canción", "Pon una escalera de BF aquí", "¿Cómo instalar en Android?", "TV-Head y personajes flotando"],
    }
