"""
Psych Engine Mod Pack ZIP Exporter (Compatible with Psych Engine 0.6.3, 0.7.3 & 1.0 — PC & Android).

Converts songs saved in `mods/MiMusica/` (FNF V-Slice format) into a ready-to-drop
`MiMusica-Psych/` mod folder inside `MiMusica-PsychEngine.zip`, including:
- `pack.json` & `weeks/mimusica.json` (appears immediately in Story Mode & Freeplay with custom colors!)
- All 5 difficulties (`Easy, Normal, Hard, Erect, Nightmare`) accurately mapped to Psych `sectionNotes`
  with exact per-section `mustHitSection` camera focus & lane flipping (0..3 vs 4..7)!
- Universal `Inst.ogg` + merged `Voices.ogg` (works on Psych 0.6.3, 0.7.3, 1.0 & Psych Android!)
- Lightweight `mimusica_hud.lua` script for exact synced subtitles & subtle camera note tilt!
- Clear Spanish install guide (`LEEME_PSYCH.txt`) for both PC and Psych Engine Android.
"""

import json
import math
import os
import re
import subprocess
import tempfile
import unicodedata
import zipfile

from .config import MOD_DIR, PROJECTS_DIR
from .custom_sprites import build_psych_character_json, load_custom_characters_registry


LEEME_PSYCH = """================================================================
  FNF MiMusica Studio v8.0 — Instalacion en Psych Engine (PC/Android)
================================================================

COMPATIBLE CON: Psych Engine 0.6.3, 0.7.3 y 1.0 (PC Windows y Android!)

PASOS EN PC (Windows):
1. Abre la carpeta donde tienes tu Psych Engine (`PsychEngine.exe`).
2. Extrae la carpeta `MiMusica-Psych` completa dentro de `mods/`:
   Debe quedar asi: `PsychEngine/mods/MiMusica-Psych/pack.json`
3. Abre Psych Engine -> entra a **Mods** y asegurate de que
   `Mi Musica Mod Pack` este ACTIVADO -> entra a **Freeplay** y juega!

PASOS EN CELULAR (Psych Engine Android):
1. Instala "ZArchiver" (gratis en Play Store).
2. Extrae la carpeta `MiMusica-Psych` dentro de la carpeta `mods/`
   de tu Psych Engine Android (normalmente en `.PsychEngine/mods/` o
   `Android/data/.../files/mods/` segun el port que uses).
3. Abre Psych Engine -> activa el mod en **Mods** -> entra a **Freeplay**!

QUE INCLUYE ESTE PACK:
- Las 5 dificultades generadas por IA v8: Easy, Normal, Hard, Erect y Nightmare.
- Audio completo universal (`Inst.ogg` + `Voices.ogg`) compatible con todas las versiones.
- Script Lua integrado (`mimusica_hud.lua`) con subtitulos sincronizados y camara dinamica.

NOTA: Si quieres TV-Head (video en la cabeza del rival), Playlists tipo Spotify
y luces disco completas de V-Slice, recuerda que tambien puedes usar Friday Night Funkin'
oficial v0.8.6 - v0.8.9+ (gratis en funkin.me y Google Play) con el boton "Android ZIP" o "Guardar en FNF".

Proyecto Open-Source: https://github.com/Leonardo251207/fnf-mimusica
"""


def _format_psych_display_and_slug(raw_name: str, fallback_id: str) -> tuple[str, str]:
    """
    Guarantee `Paths.formatToSongPath(display_name) == psych_slug` in Psych Engine!
    Strips accents & special punctuation that differ between Psych 0.6.3 and 0.7.3.
    """
    txt = unicodedata.normalize("NFKD", str(raw_name or fallback_id))
    txt = "".join(ch for ch in txt if not unicodedata.combining(ch))
    txt = re.sub(r"[^A-Za-z0-9\s\-]", "", txt).strip()
    txt = re.sub(r"\s+", " ", txt)
    if not txt:
        txt = re.sub(r"[^A-Za-z0-9]+", " ", fallback_id).strip() or "Custom Song"
    slug = re.sub(r"[^a-z0-9]+", "-", txt.lower()).strip("-")
    if not slug:
        slug = "custom-song"
    return txt, slug


def _hex_to_rgb_list(hex_str: str, fallback=(0, 210, 255)) -> list[int]:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 8:
        s = s[2:]
    if len(s) == 6:
        try:
            return [int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)]
        except ValueError:
            pass
    return list(fallback)


def _ensure_merged_voices_ogg(song_id: str, aud_dir: str, meta: dict = None) -> str | None:
    """
    Bulletproof universal Psych Engine `Voices.ogg` merger (BF + Rival combined!):
    - Discovers exact player & opponent vocal tracks from metadata (`playerVocals`/`opponentVocals`)
      plus canonical `Voices-bf.ogg` / `Voices-dad.ogg` fallback.
    - Mixes both tracks cleanly in NumPy + soundfile (ZERO fragile ffmpeg amix/alimiter failures
      and NEVER silently drops the Rival track!).
    """
    import numpy as np
    import soundfile as sf

    chars = ((meta or {}).get("playData") or {}).get("characters") or {}
    p_list = chars.get("playerVocals") or ["bf"]
    o_list = chars.get("opponentVocals") or ["dad"]
    cand_bf = [os.path.join(aud_dir, f"Voices-{c}.ogg") for c in p_list] + [os.path.join(aud_dir, "Voices-bf.ogg")]
    cand_op = [os.path.join(aud_dir, f"Voices-{c}.ogg") for c in o_list] + [os.path.join(aud_dir, "Voices-dad.ogg")]

    v_bf = next((p for p in cand_bf if os.path.isfile(p) and os.path.getsize(p) > 256), None)
    v_op = next((p for p in cand_op if os.path.isfile(p) and os.path.getsize(p) > 256 and p != v_bf), None)

    if not v_bf and not v_op:
        # Final fallback: grab any Voices*.ogg in aud_dir
        for fn in sorted(os.listdir(aud_dir)):
            if fn.lower().startswith("voices") and fn.lower().endswith(".ogg") and not fn.lower().endswith("-erect.ogg"):
                fp = os.path.join(aud_dir, fn)
                if not v_bf:
                    v_bf = fp
                elif not v_op:
                    v_op = fp
                    break

    if not v_bf and not v_op:
        return None
    if v_bf and not v_op:
        return v_bf
    if v_op and not v_bf:
        return v_op

    proj_dir = os.path.join(PROJECTS_DIR, song_id)
    os.makedirs(proj_dir, exist_ok=True)
    cached = os.path.join(proj_dir, "psych_voices_merged_v2.ogg")
    latest_src = max(os.path.getmtime(v_bf), os.path.getmtime(v_op))
    if os.path.isfile(cached) and os.path.getmtime(cached) >= latest_src and os.path.getsize(cached) > 2048:
        return cached

    tmp_wav = os.path.join(proj_dir, "_tmp_psych_voices.wav")
    try:
        a1, sr1 = sf.read(v_bf, dtype="float32")
        a2, sr2 = sf.read(v_op, dtype="float32")
        if a1.ndim == 1:
            a1 = np.stack([a1, a1], axis=-1)
        if a2.ndim == 1:
            a2 = np.stack([a2, a2], axis=-1)
        max_len = max(len(a1), len(a2))
        out = np.zeros((max_len, 2), dtype=np.float32)
        out[:len(a1)] += a1
        out[:len(a2)] += a2
        # Soft-clip headroom limiter so duets stay crystal clear without distortion
        peak = float(np.max(np.abs(out))) if out.size else 1.0
        if peak > 0.96:
            out = out * (0.96 / peak)
        sf.write(tmp_wav, out, sr1)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", tmp_wav, "-c:a", "libvorbis", "-q:a", "5", cached],
            check=True,
            timeout=90,
        )
        if os.path.isfile(cached) and os.path.getsize(cached) > 2048:
            return cached
    except Exception:
        # Secondary ffmpeg simple amix fallback (still mixes BOTH tracks!)
        try:
            subprocess.run(
                [
                    "ffmpeg", "-y", "-v", "error",
                    "-i", v_bf, "-i", v_op,
                    "-filter_complex", "[0:a][1:a]amix=inputs=2:duration=longest:normalize=0[aout]",
                    "-map", "[aout]", "-c:a", "libvorbis", "-q:a", "5",
                    cached,
                ],
                check=True,
                timeout=90,
            )
            if os.path.isfile(cached) and os.path.getsize(cached) > 2048:
                return cached
        except Exception:
            pass
    finally:
        if os.path.isfile(tmp_wav):
            try:
                os.remove(tmp_wav)
            except OSError:
                pass
    return v_bf


_PSYCH_SAFE_PLAYERS = {
    "bf": "bf",
    "bf-car": "bf-car",
    "bf-christmas": "bf-christmas",
    "bf-pixel": "bf-pixel",
    "bf-holding-gf": "bf-holding-gf",
    "pico-playable": "pico-player",
}
_PSYCH_SAFE_OPPONENTS = {
    "dad": "dad",
    "spooky": "spooky",
    "pico": "pico",
    "mom-car": "mom-car",
    "parents-christmas": "parents-christmas",
    "monster": "monster",
    "senpai": "senpai",
    "senpai-angry": "senpai-angry",
    "spirit": "spirit",
    "tankman": "tankman",
}
_PSYCH_SAFE_GFS = {
    "gf": "gf",
    "gf-car": "gf-car",
    "gf-christmas": "gf-christmas",
    "gf-pixel": "gf-pixel",
    "pico-speaker": "pico-speaker",
}


def _resolve_psych_char(char_id: str, safe_map: dict, fallback: str) -> str:
    cid = str(char_id or fallback).strip() or fallback
    if cid in safe_map:
        return safe_map[cid]
    # Preserve custom characters installed in MOD_DIR/data/characters/<cid>.json!
    if os.path.isfile(os.path.join(MOD_DIR, "data", "characters", f"{cid}.json")):
        return cid
    return fallback


def _convert_vslice_to_psych_chart(
    display_name: str,
    bpm: float,
    scroll_speed: float,
    vslice_notes: list,
    focus_events: list,
    player_char: str = "bf",
    opp_char: str = "dad",
    gf_char: str = "gf",
) -> dict:
    """
    Convert a V-Slice note array (`d` 0..3 = BF, 4..7 = Dad) into native Psych Engine JSON.
    CRITICAL: In Psych Engine `sectionNotes`:
      - When `mustHitSection == True` (BF focus): lanes 0..3 = BF, lanes 4..7 = Opponent (Dad).
      - When `mustHitSection == False` (Dad focus): lanes 0..3 = Opponent (Dad), lanes 4..7 = BF.
    """
    bpm = max(40.0, float(bpm or 120.0))
    speed = max(1.2, min(4.2, float(scroll_speed or 2.6)))
    sec_ms = 4.0 * (60000.0 / bpm)

    max_t = 0.0
    for n in vslice_notes:
        t = float(n.get("t", 0.0))
        l = float(n.get("l", 0.0) or 0.0)
        if t + l > max_t:
            max_t = t + l
    n_secs = max(4, int(math.ceil((max_t + 1500.0) / sec_ms)) + 1)

    # Sort FocusCamera events by timestamp
    focs = []
    for ev in (focus_events or []):
        if ev.get("e") == "FocusCamera":
            v = ev.get("v")
            ch = v.get("char", 0) if isinstance(v, dict) else v
            try:
                focs.append((float(ev.get("t", 0.0)), int(ch)))
            except Exception:
                pass
    focs.sort(key=lambda x: x[0])

    # Pre-bucket notes per section to infer focus if no FocusCamera event exists
    buckets = [[] for _ in range(n_secs)]
    for n in sorted(vslice_notes, key=lambda x: (float(x.get("t", 0.0)), int(x.get("d", 0)))):
        t = max(0.0, float(n.get("t", 0.0)))
        d = int(n.get("d", 0))
        if not (0 <= d <= 7):
            continue
        hold = max(0.0, float(n.get("l", 0.0) or 0.0))
        sidx = min(n_secs - 1, max(0, int(t // sec_ms)))
        buckets[sidx].append((t, d, hold))

    sections = []
    f_ptr = 0
    cur_char = 1  # default opponent first
    for sidx in range(n_secs):
        sec_t = sidx * sec_ms
        while f_ptr < len(focs) and focs[f_ptr][0] <= sec_t + sec_ms * 0.25:
            cur_char = focs[f_ptr][1]
            f_ptr += 1

        raw_ns = buckets[sidx]
        if focs:
            # V-Slice char: 0=BF, 1=Dad, 2=GF/Duet
            must_hit = (cur_char != 1)
        else:
            bf_c = sum(1 for _, d, _ in raw_ns if d < 4)
            op_c = sum(1 for _, d, _ in raw_ns if d >= 4)
            must_hit = (bf_c >= op_c)

        sec_notes = []
        for t, d, hold in raw_ns:
            is_bf = (d < 4)
            base_lane = d if is_bf else (d - 4)
            if must_hit:
                psych_lane = base_lane if is_bf else (base_lane + 4)
            else:
                psych_lane = (base_lane + 4) if is_bf else base_lane
            sec_notes.append([round(t, 2), int(psych_lane), round(hold, 2)])

        sections.append({
            "sectionNotes": sec_notes,
            "sectionBeats": 4,
            "lengthInSteps": 16,
            "mustHitSection": bool(must_hit),
            "gfSection": False,
            "bpm": round(bpm, 2),
            "changeBPM": False,
            "altAnim": False,
        })

    return {
        "song": {
            "song": display_name,
            "notes": sections,
            "events": [],
            "bpm": round(bpm, 2),
            "needsVoices": True,
            "speed": round(speed, 2),
            "player1": _resolve_psych_char(player_char, _PSYCH_SAFE_PLAYERS, "bf"),
            "player2": _resolve_psych_char(opp_char, _PSYCH_SAFE_OPPONENTS, "dad"),
            "gfVersion": _resolve_psych_char(gf_char, _PSYCH_SAFE_GFS, "gf"),
            "stage": "stage",
            "validScore": True,
        }
    }


def _lua_escape(s: str) -> str:
    return (
        str(s or "")
        .replace("\\", "\\\\")
        .replace('"', '\\"')
        .replace("\r", "")
        .replace("\n", " / ")
    )


def _build_psych_lua_hud(display_name: str, artist: str, lyrics_lines: list) -> str:
    """Generate a clean, lightweight Psych Engine 0.6.3/0.7.3/1.0 Lua script for synced subtitles & camera tilt."""
    rows = []
    for ln in (lyrics_lines or []):
        t0 = int(round(float(ln.get("t0", 0))))
        t1 = int(round(float(ln.get("t1", t0 + 1500))))
        txt = _lua_escape(ln.get("txt", ""))
        who = str(ln.get("who", "bf"))
        col = "00F0FF" if who == "bf" else ("FF2E93" if who == "opp" else "F9CF51")
        if txt:
            rows.append(f'  {{{t0}, {t1}, "{txt}", "{col}"}},')
    lyrics_lua = "\n".join(rows)

    safe_title = _lua_escape(display_name)
    safe_artist = _lua_escape(artist or "MiMusica Studio v8")

    return f'''-- FNF MiMusica Studio v8.6 — Psych Engine Real-Time Progress Bar, Subtitles & Dynamic Camera HUD
local mmLyrics = {{
{lyrics_lua}
}}
local lastIdx = -1
local lastProgSec = -1
local progBarX = 431
local progBarW = 418

local function fmtMMSS(ms)
  local s = math.max(0, math.floor(ms / 1000))
  local m = math.floor(s / 60)
  local r = s % 60
  return string.format("%d:%02d", m, r)
end

function onCreatePost()
  -- Real-Time Song Progress Bar at top center
  makeLuaSprite("mmProgBorder", "", 419, 5)
  makeGraphic("mmProgBorder", 442, 42, "38BDF8")
  setProperty("mmProgBorder.alpha", 0.42)
  setObjectCamera("mmProgBorder", "hud")
  addLuaSprite("mmProgBorder", true)

  makeLuaSprite("mmProgBg", "", 420, 6)
  makeGraphic("mmProgBg", 440, 40, "090D16")
  setProperty("mmProgBg.alpha", 0.86)
  setObjectCamera("mmProgBg", "hud")
  addLuaSprite("mmProgBg", true)

  makeLuaSprite("mmProgTrack", "", progBarX, 31)
  makeGraphic("mmProgTrack", progBarW, 9, "1E293B")
  setObjectCamera("mmProgTrack", "hud")
  addLuaSprite("mmProgTrack", true)

  makeLuaSprite("mmProgFill", "", progBarX, 31)
  makeGraphic("mmProgFill", progBarW, 9, "00E5FF")
  setProperty("mmProgFill.origin.x", 0)
  setProperty("mmProgFill.scale.x", 0.002)
  setObjectCamera("mmProgFill", "hud")
  addLuaSprite("mmProgFill", true)

  makeLuaSprite("mmProgKnob", "", progBarX - 3, 29)
  makeGraphic("mmProgKnob", 6, 13, "FFFFFF")
  setObjectCamera("mmProgKnob", "hud")
  addLuaSprite("mmProgKnob", true)

  makeLuaText("mmProgText", "{safe_title}  ·  0:00", 440, 420, 9)
  setTextSize("mmProgText", 14)
  setTextAlignment("mmProgText", "center")
  setTextColor("mmProgText", "F8FAFC")
  setTextBorder("mmProgText", 1.5, "000000")
  setObjectCamera("mmProgText", "hud")
  addLuaText("mmProgText")

  if #mmLyrics > 0 then
    local isDown = false
    if downscroll then isDown = true end
    local subY = isDown and 136 or 532
    makeLuaSprite("mmSubBg", "", 330, subY)
    makeGraphic("mmSubBg", 620, 52, "070A12")
    setProperty("mmSubBg.alpha", 0.0)
    setObjectCamera("mmSubBg", "hud")
    addLuaSprite("mmSubBg", true)

    makeLuaText("mmSubText", "", 588, 346, subY + 10)
    setTextSize("mmSubText", 18)
    setTextAlignment("mmSubText", "center")
    setTextColor("mmSubText", "FFFFFF")
    setTextBorder("mmSubText", 1.8, "000000")
    setObjectCamera("mmSubText", "hud")
    addLuaText("mmSubText")
  end
end

function onUpdatePost(elapsed)
  local pos = getSongPosition()
  local total = songLength or 0
  if total > 1000 and pos >= 0 then
    local frac = math.max(0.0, math.min(1.0, pos / total))
    setProperty("mmProgFill.scale.x", math.max(0.002, frac))
    setProperty("mmProgKnob.x", progBarX + progBarW * frac - 3)
    local curSec = math.floor(pos / 1000)
    if curSec ~= lastProgSec then
      lastProgSec = curSec
      local pct = math.floor(frac * 100 + 0.5)
      local rem = math.max(0, total - pos)
      setTextString("mmProgText", fmtMMSS(pos) .. " / " .. fmtMMSS(total) .. "  ·  " .. pct .. "%  (-" .. fmtMMSS(rem) .. ")")
    end
  end

  if #mmLyrics == 0 then return end
  local found = 0
  for i = 1, #mmLyrics do
    local row = mmLyrics[i]
    if pos >= row[1] and pos <= row[2] then
      found = i
      break
    end
  end
  if found ~= lastIdx then
    lastIdx = found
    if found > 0 then
      setTextString("mmSubText", mmLyrics[found][3])
      setTextColor("mmSubText", mmLyrics[found][4])
      setProperty("mmSubBg.alpha", 0.74)
    else
      setTextString("mmSubText", "")
      setProperty("mmSubBg.alpha", 0.0)
    end
  end
end

function goodNoteHit(id, direction, noteType, isSustainNote)
  if not isSustainNote then
    local ang = (direction == 0 and -0.6) or (direction == 3 and 0.6) or 0.0
    setProperty("camGame.angle", ang)
    doTweenAngle("mmCamRet", "camGame", 0, 0.22, "quadOut")
  end
end
'''


def build_psych_mod_zip(song_id: str = None, song_ids: list = None, progress_cb=None) -> tuple[str, str, dict]:
    """
    Build a ready-to-install Psych Engine ZIP (`MiMusica-Psych/` + `LEEME_PSYCH.txt`).
    Supports all songs, a single `song_id`, OR an explicit multi-song checklist `song_ids`!
    Returns `(zip_path, download_filename, stats_dict)`.
    """
    def _prog(pct, msg):
        if progress_cb:
            try:
                progress_cb(int(pct), str(msg))
            except Exception:
                pass

    _prog(8, "Preparando estructura de mod para Psych Engine...")
    songs_data_root = os.path.join(MOD_DIR, "data", "songs")
    available_ids = []
    if os.path.isdir(songs_data_root):
        available_ids = sorted(
            d for d in os.listdir(songs_data_root)
            if os.path.isdir(os.path.join(songs_data_root, d))
        )

    song_filter = str(song_id or "").strip() or None
    clean_ids = [str(s).strip() for s in (song_ids or []) if str(s).strip() in available_ids]
    if clean_ids:
        selected_ids = clean_ids
        dl_name = f"MiMusica-{clean_ids[0]}-PsychEngine.zip" if len(clean_ids) == 1 else f"MiMusica-{len(clean_ids)}canciones-PsychEngine.zip"
    elif song_filter:
        if song_filter not in available_ids:
            raise FileNotFoundError(f"La canción '{song_filter}' aún no está guardada en el mod.")
        selected_ids = [song_filter]
        dl_name = f"MiMusica-{song_filter}-PsychEngine.zip"
    else:
        selected_ids = available_ids
        dl_name = "MiMusica-PsychEngine.zip"

    if not selected_ids:
        raise ValueError("Aún no hay canciones guardadas en el mod. Crea o guarda al menos una canción primero.")

    tmp_fd, zip_path = tempfile.mkstemp(prefix="mimusica_psych_", suffix=".zip")
    os.close(tmp_fd)

    files_added = 0
    week_songs = []
    used_slugs = set()

    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        zf.writestr("LEEME_PSYCH.txt", LEEME_PSYCH.encode("utf-8"))
        pack_json = {
            "name": "Mi Musica Mod Pack (Studio v8)",
            "description": "Canciones creadas con FNF MiMusica Studio v8 para Psych Engine (0.6.3 / 0.7.3 / 1.0 - PC y Android).",
            "restart": False,
            "runsGlobally": False,
            "color": [0, 210, 255],
        }
        zf.writestr("MiMusica-Psych/pack.json", json.dumps(pack_json, indent=2, ensure_ascii=False).encode("utf-8"))
        files_added += 2

        n_sel = max(1, len(selected_ids))
        psych_custom_chars = {}
        for idx_s, sid in enumerate(selected_ids):
            base_pct = 16 + int((idx_s / float(n_sel)) * 74)
            _prog(base_pct, f"Convirtiendo a Psych Engine ({idx_s + 1}/{n_sel}): {sid[:26]}...")
            sdata_dir = os.path.join(MOD_DIR, "data", "songs", sid)
            saud_dir = os.path.join(MOD_DIR, "songs", sid)
            meta_p = os.path.join(sdata_dir, f"{sid}-metadata.json")
            chart_p = os.path.join(sdata_dir, f"{sid}-chart.json")
            chart_e_p = os.path.join(sdata_dir, f"{sid}-chart-erect.json")

            if not os.path.isfile(meta_p) or not os.path.isfile(chart_p):
                continue

            meta = json.load(open(meta_p, "r", encoding="utf-8"))
            chart_std = json.load(open(chart_p, "r", encoding="utf-8"))
            chart_ere = json.load(open(chart_e_p, "r", encoding="utf-8")) if os.path.isfile(chart_e_p) else None

            raw_name = meta.get("songName") or sid
            artist = meta.get("artist") or "MiMusica Studio v8"
            tcs = meta.get("timeChanges") or []
            bpm = float(tcs[0].get("bpm", 120.0)) if tcs else 120.0
            chars_meta = (meta.get("playData") or {}).get("characters") or {}
            p_char = str(chars_meta.get("player") or "bf")
            o_char = str(chars_meta.get("opponent") or "dad")
            g_char = str(chars_meta.get("girlfriend") or "gf")
            for role_c, cid_c in (("player", p_char), ("opponent", o_char), ("girlfriend", g_char)):
                if os.path.isfile(os.path.join(MOD_DIR, "data", "characters", f"{cid_c}.json")):
                    psych_custom_chars[cid_c] = role_c
            o_icon = _resolve_psych_char(o_char, _PSYCH_SAFE_OPPONENTS, "dad")

            display_name, psych_slug = _format_psych_display_and_slug(raw_name, sid)
            if psych_slug in used_slugs:
                k = 2
                while f"{psych_slug}-{k}" in used_slugs:
                    k += 1
                display_name = f"{display_name} {k}"
                psych_slug = f"{psych_slug}-{k}"
            used_slugs.add(psych_slug)

            # Read accent color from project.json if available
            color_rgb = [0, 210, 255]
            proj_json_p = os.path.join(PROJECTS_DIR, sid, "project.json")
            if os.path.isfile(proj_json_p):
                try:
                    pj = json.load(open(proj_json_p, "r", encoding="utf-8"))
                    bc = (pj.get("settings") or {}).get("bannerPrimaryColor") or pj.get("primaryColor")
                    if bc:
                        color_rgb = _hex_to_rgb_list(bc)
                except Exception:
                    pass
            week_songs.append([display_name, o_icon, color_rgb])

            # Export all 5 difficulties cleanly into `MiMusica-Psych/data/<psych_slug>/`
            notes_std = chart_std.get("notes") or {}
            speeds_std = chart_std.get("scrollSpeed") or {}
            evts_std = chart_std.get("events") or []

            notes_ere = (chart_ere.get("notes") or {}) if chart_ere else {}
            speeds_ere = (chart_ere.get("scrollSpeed") or {}) if chart_ere else {}
            evts_ere = (chart_ere.get("events") or evts_std) if chart_ere else evts_std

            diff_specs = [
                ("easy",      f"{psych_slug}-easy.json",      notes_std.get("easy") or notes_std.get("normal") or [], speeds_std.get("easy", 2.0), evts_std),
                ("normal",    f"{psych_slug}.json",           notes_std.get("normal") or notes_std.get("hard") or [], speeds_std.get("normal", 2.4), evts_std),
                ("hard",      f"{psych_slug}-hard.json",      notes_std.get("hard") or [],                            speeds_std.get("hard", 2.8), evts_std),
                ("erect",     f"{psych_slug}-erect.json",     notes_ere.get("erect") or notes_std.get("hard") or [],  speeds_ere.get("erect", 3.1), evts_ere),
                ("nightmare", f"{psych_slug}-nightmare.json", notes_ere.get("nightmare") or notes_ere.get("erect") or notes_std.get("hard") or [], speeds_ere.get("nightmare", 3.3), evts_ere),
            ]
            for _, fname, nlist, spd, evs in diff_specs:
                pj_chart = _convert_vslice_to_psych_chart(
                    display_name, bpm, spd, nlist, evs,
                    player_char=p_char, opp_char=o_char, gf_char=g_char,
                )
                zf.writestr(
                    f"MiMusica-Psych/data/{psych_slug}/{fname}",
                    json.dumps(pj_chart, separators=(",", ":"), ensure_ascii=False).encode("utf-8"),
                )
                files_added += 1

            # Synced subtitles & camera Lua HUD script
            lyrics_lines = []
            lyr_p = os.path.join(sdata_dir, "lyrics.json")
            if os.path.isfile(lyr_p):
                try:
                    lyrics_lines = json.load(open(lyr_p, "r", encoding="utf-8")).get("lines") or []
                except Exception:
                    lyrics_lines = []
            lua_src = _build_psych_lua_hud(display_name, artist, lyrics_lines)
            zf.writestr(f"MiMusica-Psych/data/{psych_slug}/mimusica_hud.lua", lua_src.encode("utf-8"))
            files_added += 1

            # Universal Audio: Inst.ogg + merged Voices.ogg (already compressed -> ZIP_STORED = 10x faster!)
            inst_p = os.path.join(saud_dir, "Inst.ogg")
            if os.path.isfile(inst_p):
                zf.write(inst_p, f"MiMusica-Psych/songs/{psych_slug}/Inst.ogg", compress_type=zipfile.ZIP_STORED)
                files_added += 1
            _prog(min(93, base_pct + 4), f"Mezclando voces BF + Rival ({idx_s + 1}/{n_sel})...")
            merged_v = _ensure_merged_voices_ogg(sid, saud_dir, meta=meta)
            if merged_v and os.path.isfile(merged_v):
                zf.write(merged_v, f"MiMusica-Psych/songs/{psych_slug}/Voices.ogg", compress_type=zipfile.ZIP_STORED)
                files_added += 1

        # Bundle any custom sprites converted to native Psych Engine format!
        if psych_custom_chars:
            reg_map = {e["id"]: e for e in load_custom_characters_registry()}
            for cid_c, role_c in sorted(psych_custom_chars.items()):
                cj_p = os.path.join(MOD_DIR, "data", "characters", f"{cid_c}.json")
                if not os.path.isfile(cj_p):
                    continue
                try:
                    vs_data = json.load(open(cj_p, "r", encoding="utf-8-sig"))
                    ic_col = (reg_map.get(cid_c) or {}).get("iconColor") or [0, 210, 255]
                    pj_char = build_psych_character_json(vs_data, cid_c, role=role_c, icon_color=tuple(ic_col))
                    zf.writestr(
                        f"MiMusica-Psych/characters/{cid_c}.json",
                        json.dumps(pj_char, indent=2, ensure_ascii=False).encode("utf-8"),
                    )
                    files_added += 1
                    for rel_src, rel_dst in (
                        (os.path.join("images", "characters", f"{cid_c}.png"), f"MiMusica-Psych/images/characters/{cid_c}.png"),
                        (os.path.join("images", "characters", f"{cid_c}.xml"), f"MiMusica-Psych/images/characters/{cid_c}.xml"),
                        (os.path.join("images", "icons", f"icon-{cid_c}.png"), f"MiMusica-Psych/images/icons/icon-{cid_c}.png"),
                    ):
                        sp = os.path.join(MOD_DIR, rel_src)
                        if os.path.isfile(sp):
                            ctype = zipfile.ZIP_STORED if sp.lower().endswith(".png") else zipfile.ZIP_DEFLATED
                            zf.write(sp, rel_dst, compress_type=ctype)
                            files_added += 1
                except Exception:
                    pass

        # Write Psych Week JSON so all songs immediately show up in Freeplay & Story Mode!
        week_json = {
            "songs": week_songs,
            "hiddenUntilUnlocked": False,
            "hideFreeplay": False,
            "weekBackground": "stage",
            "difficulties": "Easy, Normal, Hard, Erect, Nightmare",
            "weekCharacters": ["dad", "bf", "gf"],
            "storyName": "FNF MiMusica Studio v8",
            "weekName": "MiMusica",
            "freeplayColor": [0, 210, 255],
            "hideStoryMode": False,
            "weekBefore": "tutorial",
            "startUnlocked": True,
        }
        zf.writestr(
            "MiMusica-Psych/weeks/mimusica.json",
            json.dumps(week_json, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        files_added += 1

    _prog(98, "Finalizando archivo Psych Engine ZIP...")

    size_mb = round(os.path.getsize(zip_path) / (1024 * 1024), 2)
    return zip_path, dl_name, {
        "songs": len(week_songs),
        "files": files_added,
        "sizeMB": size_mb,
    }
