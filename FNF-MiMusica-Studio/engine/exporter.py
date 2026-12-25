import json
import os
import subprocess
import numpy as np
import soundfile as sf

from .config import SR, MOD_DIR, DEFAULT_SETTINGS, to_haxe_class_name, clean_fnf_display_title
from .banner_gen import generate_song_album_assets, ensure_tv_bezel_asset
from .lyrics_fetcher import wrap_subtitle_line
from .particles import detect_particle_theme, ensure_particle_assets
from .char_previews import get_character_geometry


def resolve_vocal_char_ids(player_char: str = "bf", opp_char: str = "dad") -> tuple[str, str]:
    """Return collision-free `(player_vocal_id, opponent_vocal_id)` matching `Voices-<id>.ogg`."""
    p = str(player_char or "bf").strip() or "bf"
    o = str(opp_char or "dad").strip() or "dad"
    if o == p:
        o = f"{o}-opp"
    return p, o


# Per-character TV-Head calibration: (base_scale, head_cx_frac, head_cy_frac)
# Dynamically combined with actual runtime `dad.height` so TV NEVER cuts off on small or giant characters!
_TV_HEAD_PROFILES = {
    "dad":               (1.00, 0.525, 0.275),
    "pico":              (0.86, 0.520, 0.285),
    "darnell":           (0.92, 0.500, 0.255),
    "spooky":            (0.90, 0.500, 0.220),
    "spooky-dark":       (0.90, 0.500, 0.220),
    "mom-car":           (0.96, 0.505, 0.205),
    "parents-christmas": (1.06, 0.500, 0.200),
    "monster":           (0.94, 0.500, 0.240),
    "senpai":            (0.96, 0.500, 0.225),
    "senpai-angry":      (0.96, 0.500, 0.225),
    "spirit":            (0.92, 0.500, 0.255),
    "tankman":           (0.88, 0.500, 0.250),
    "tankman-bloody":    (0.88, 0.500, 0.250),
}


def export_audio_stems(
    voc_trimmed: np.ndarray,
    inst_trimmed: np.ndarray,
    sections: list,
    out_song_dir: str,
    preview_dir: str,
    progress_cb=None,
    skip_preview: bool = False,
    player_char: str = "bf",
    opp_char: str = "dad",
    bf_voc_direct: np.ndarray = None,
    opp_voc_direct: np.ndarray = None,
):
    """
    Export exact-duration Vorbis 44.1 kHz stereo stems matching the song's exact characters
    (`Inst.ogg`, `Voices-<player>.ogg`, `Voices-<opponent>.ogg` + base `Voices-bf/dad.ogg` aliases):
    - Standard mode: splits vocal stem cleanly by BF / Opp / Duet / Background sections.
    - Modder Multi-Stem mode (`bf_voc_direct` / `opp_voc_direct`): writes each character's exact
      untouched vocal track directly with ZERO bleed!
    """
    os.makedirs(out_song_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

    p_vox, o_vox = resolve_vocal_char_ids(player_char, opp_char)

    if bf_voc_direct is not None or opp_voc_direct is not None:
        # Modder Multi-Stem Mode: exact separate stems!
        lens = [len(inst_trimmed)]
        if bf_voc_direct is not None:
            lens.append(len(bf_voc_direct))
        if opp_voc_direct is not None:
            lens.append(len(opp_voc_direct))
        n_samp = max(1, min(lens))
        inst_final = np.clip(inst_trimmed[:n_samp], -0.98, 0.98)
        bf_final = np.clip(bf_voc_direct[:n_samp], -0.98, 0.98) if bf_voc_direct is not None else np.zeros((n_samp, 2), dtype=np.float32)
        dad_final = np.clip(opp_voc_direct[:n_samp], -0.98, 0.98) if opp_voc_direct is not None else np.zeros((n_samp, 2), dtype=np.float32)
        voc_preview = np.clip(bf_final + dad_final, -0.98, 0.98)
        inst_preview = inst_final
    else:
        n_samp = min(len(voc_trimmed), len(inst_trimmed))
        voc = voc_trimmed[:n_samp]
        inst = inst_trimmed[:n_samp]

        win_xf = int(0.030 * SR)
        kern = np.ones(win_xf, dtype=np.float32) / win_xf

        bf_mask = np.zeros(n_samp, dtype=np.float32)
        opp_mask = np.zeros(n_samp, dtype=np.float32)

        for sec in sections:
            st = sec["type"]
            if st not in ("bf", "opp", "duet"):
                continue
            s0 = max(0, int(round((float(sec["t0"]) - 0.025) * SR)))
            s1 = min(n_samp, int(round((float(sec["t1"]) + 0.035) * SR)))
            if s1 <= s0:
                continue
            if st == "bf":
                bf_mask[s0:s1] = np.maximum(bf_mask[s0:s1], 1.0)
            elif st == "opp":
                opp_mask[s0:s1] = np.maximum(opp_mask[s0:s1], 1.0)
            else:
                bf_mask[s0:s1] = np.maximum(bf_mask[s0:s1], 0.68)
                opp_mask[s0:s1] = np.maximum(opp_mask[s0:s1], 0.32)

        tot = bf_mask + opp_mask
        over = tot > 1.0
        if np.any(over):
            bf_mask[over] /= tot[over]
            opp_mask[over] /= tot[over]

        bf_sm = np.convolve(bf_mask, kern, mode="same")
        opp_sm = np.convolve(opp_mask, kern, mode="same")
        bg_sm = np.clip(1.0 - (bf_sm + opp_sm), 0.0, 1.0)

        inst_final = np.clip(inst + voc * bg_sm[:, None], -0.98, 0.98)
        dad_final = np.clip(voc * opp_sm[:, None], -0.98, 0.98)
        bf_final = np.clip(voc * bf_sm[:, None], -0.98, 0.98)
        voc_preview = np.clip(voc, -0.98, 0.98)
        inst_preview = np.clip(inst, -0.98, 0.98)

    if progress_cb:
        progress_cb(80, "Codificando pistas OGG (Inst + Voces BF y Rival)...")

    tmp_files = []
    try:
        import shutil, tempfile
        pairs = [
            ("Inst", inst_final, out_song_dir),
            ("Voices-bf", bf_final, out_song_dir),
            ("Voices-dad", dad_final, out_song_dir),
        ]
        if not skip_preview:
            pairs.extend([
                ("preview_vocals", voc_preview, preview_dir),
                ("preview_inst", inst_preview, preview_dir),
            ])
        tmp_dir = tempfile.mkdtemp(prefix="fnf_ogg_")
        for idx, (base, arr, folder) in enumerate(pairs):
            wav_p = os.path.join(tmp_dir, f"{base}.wav")
            tmp_ogg = os.path.join(tmp_dir, f"{base}.ogg")
            ogg_p = os.path.join(folder, f"{base}.ogg")
            sf.write(wav_p, arr, SR)
            tmp_files.extend([wav_p, tmp_ogg])
            q = "6" if folder == out_song_dir else "5"
            subprocess.run(
                ["ffmpeg", "-y", "-v", "error", "-i", wav_p, "-c:a", "libvorbis", "-q:a", q, tmp_ogg],
                check=True,
            )
            _copy_with_retry(tmp_ogg, ogg_p)
            if progress_cb:
                progress_cb(80 + int((idx + 1) * (16.0 / max(1, len(pairs)))), f"Exportando {base}.ogg...")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _ensure_character_vocal_files(out_song_dir, p_vox, o_vox, force=True)
        _sync_erect_audio_copies(out_song_dir, force=True, vocal_ids=(p_vox, o_vox))
    finally:
        for f in tmp_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass


def _ensure_character_vocal_files(out_song_dir: str, p_vox: str, o_vox: str, force: bool = False):
    """
    Guarantee `Voices-<p_vox>.ogg` and `Voices-<o_vox>.ogg` ALWAYS exist in `out_song_dir`
    (copying from canonical `Voices-bf.ogg` / `Voices-dad.ogg` whenever the user changes skins!).
    Prevents BOTH missing-voices bugs AND silent-Rival bugs across every FNF v0.8.x skin!
    """
    if not os.path.isdir(out_song_dir):
        return
    bf_base = os.path.join(out_song_dir, "Voices-bf.ogg")
    dad_base = os.path.join(out_song_dir, "Voices-dad.ogg")
    # If canonical files are missing (legacy custom skin folder), recover from any existing Voices-*.ogg
    if not os.path.isfile(bf_base) or not os.path.isfile(dad_base):
        for fn in sorted(os.listdir(out_song_dir)):
            if fn.startswith("Voices-") and fn.endswith(".ogg") and not fn.endswith("-erect.ogg"):
                fp = os.path.join(out_song_dir, fn)
                if not os.path.isfile(bf_base):
                    _copy_with_retry(fp, bf_base)
                elif not os.path.isfile(dad_base):
                    _copy_with_retry(fp, dad_base)

    for src, target_id in ((bf_base, p_vox), (dad_base, o_vox)):
        if not os.path.isfile(src):
            continue
        dst = os.path.join(out_song_dir, f"Voices-{target_id}.ogg")
        if os.path.abspath(src) == os.path.abspath(dst):
            continue
        if (not force) and os.path.isfile(dst):
            try:
                if os.path.getsize(src) == os.path.getsize(dst):
                    continue
            except OSError:
                pass
        _copy_with_retry(src, dst)


def _copy_with_retry(src: str, dst: str):
    import shutil, time
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    tmp_dst = dst + ".tmp"
    last_err = None
    for attempt in range(6):
        try:
            shutil.copyfile(src, tmp_dst)
            os.replace(tmp_dst, dst)
            return
        except OSError as exc:
            last_err = exc
            try:
                if os.path.exists(tmp_dst):
                    os.remove(tmp_dst)
            except OSError:
                pass
            # Fallback direct copy if atomic rename was blocked
            try:
                shutil.copyfile(src, dst)
                return
            except OSError as exc2:
                last_err = exc2
            time.sleep(0.25 * (attempt + 1))
    if isinstance(last_err, PermissionError) or (getattr(last_err, "errno", None) == 13):
        raise PermissionError(
            f"No se pudo escribir '{os.path.basename(dst)}' porque el archivo está en uso "
            "(cierra Friday Night Funkin' si está abierto o espera 2 segundos a que termine OneDrive e inténtalo de nuevo)."
        ) from last_err
    if last_err is not None:
        raise last_err


def _sync_erect_audio_copies(out_song_dir: str, force: bool = False, vocal_ids: tuple = ("bf", "dad")):
    """
    Ensure V-Slice Erect & Nightmare audio files (Inst-erect.ogg + Voices-<char>-erect.ogg)
    are present in mods/MiMusica/songs/<sid>/ so Freeplay Erect & Nightmare play cleanly!
    """
    if not os.path.isdir(out_song_dir):
        return
    bases = ["Inst", "Voices-bf", "Voices-dad"]
    for vid in (vocal_ids or ()):
        b = f"Voices-{vid}"
        if b not in bases:
            bases.append(b)
    for base in bases:
        src = os.path.join(out_song_dir, f"{base}.ogg")
        dst = os.path.join(out_song_dir, f"{base}-erect.ogg")
        if not os.path.exists(src):
            continue
        if (not force) and os.path.exists(dst):
            try:
                if os.path.getsize(src) == os.path.getsize(dst):
                    continue
            except OSError:
                pass
        _copy_with_retry(src, dst)


def _hex_to_haxe_int(hex_str: str, fallback: str = "0xFF3B82F6") -> str:
    s = str(hex_str or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            int(s, 16)
            return "0xFF" + s.upper()
        except ValueError:
            pass
    return fallback


def export_synced_lyrics_json(song_id: str, synced_lines: list, sections: list):
    """Write mods/MiMusica/data/songs/<sid>/lyrics.json for crisp, non-overflowing in-battle subtitles."""
    song_data_dir = os.path.join(MOD_DIR, "data", "songs", song_id)
    os.makedirs(song_data_dir, exist_ok=True)
    out_path = os.path.join(song_data_dir, "lyrics.json")

    def speaker_at(t_s: float) -> str:
        for s in (sections or []):
            if float(s.get("t0", 0)) <= t_s < float(s.get("t1", 0)):
                tp = s.get("type", "bf")
                if tp in ("opp", "bf", "duet"):
                    return tp
        return "bf"

    items = []
    for ln in (synced_lines or []):
        txt_raw = str(ln.get("text") or ln.get("txt") or "").strip()
        if not txt_raw:
            continue
        t0 = float(ln.get("t0", 0.0))
        t1 = max(t0 + 0.45, float(ln.get("t1", t0 + 2.2)))
        wrapped = wrap_subtitle_line(txt_raw, max_chars=36)
        items.append({
            "t0": int(round(t0 * 1000.0)),
            "t1": int(round(t1 * 1000.0)),
            "txt": wrapped,
            "who": ln.get("who") or speaker_at(t0 + 0.15),
        })
    items.sort(key=lambda x: x["t0"])
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump({"version": "1.0.0", "lines": items}, f, indent=2, ensure_ascii=False)
    return out_path, len(items)


def generate_song_hxc(
    song_id: str,
    bpm: float,
    sections: list,
    settings: dict = None,
    fast_bursts: list = None,
    accent_hex: str = "#3b82f6",
    has_video: bool = False,
    has_lyrics: bool = False,
    dur_ms: int = 180000,
    opp_char: str = "dad",
    player_char: str = "bf",
    gf_char: str = "gf",
    particle_theme: str = "roses",
) -> str:
    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)

    cls_name = to_haxe_class_name(song_id)
    perf_mode = str(cfg.get("perfMode") or "full").strip().lower()
    is_lite = (perf_mode == "lite")
    disco_on = (not is_lite) and bool(cfg.get("discoLights", True))
    cam_on = (not is_lite) and bool(cfg.get("cameraDynamics", True))
    timer_on = bool(cfg.get("showTimer", True))
    subs_on = bool(cfg.get("showSubtitles", True)) and bool(has_lyrics)
    tv_on = (not is_lite) and bool(cfg.get("tvHeadEnabled", True)) and bool(has_video)
    p_theme_raw = str(cfg.get("particlesTheme") or "auto").strip().lower()
    particles_on = (not is_lite) and bool(cfg.get("particlesEnabled", True)) and (p_theme_raw != "off")
    eff_particle_theme = str(particle_theme or "roses").strip().lower()
    if eff_particle_theme not in ("roses", "notes", "elements", "fire", "horror", "neon", "stars"):
        eff_particle_theme = "roses"
    particle_pool_sz = 10 if perf_mode == "balanced" else 16

    opp_geo = get_character_geometry(opp_char)
    bf_geo = get_character_geometry(player_char)
    gf_geo = get_character_geometry(gf_char)
    tv_base_scale = round(float(opp_geo.get("tvScale", 0.90)), 3)
    tv_cx_frac = round(float(opp_geo.get("tvCx", 0.48)), 3)
    tv_cy_frac = round(float(opp_geo.get("tvCy", 0.27)), 3)
    tv_off_x = round(max(-240.0, min(240.0, float(cfg.get("tvOffsetX", 0) or 0))), 1)
    tv_off_y = round(max(-240.0, min(240.0, float(cfg.get("tvOffsetY", 0) or 0))), 1)
    tv_scale_mult = round(max(0.50, min(1.55, float(cfg.get("tvScaleMult", 1.0) or 1.0))), 3)
    opp_drop_y = round(float(opp_geo.get("groundDropY", 0)), 1)
    bf_drop_y = round(float(bf_geo.get("groundDropY", 0)), 1)
    gf_drop_y = round(float(gf_geo.get("groundDropY", 0)), 1)
    accent_hx = _hex_to_haxe_int(accent_hex, "0xFF3B82F6")
    safe_dur_ms = max(10000, int(dur_ms or 180000))
    beat_ms = round(60000.0 / max(40.0, float(bpm)), 4)
    half_beat_ms = round(beat_ms / 2.0, 4)

    # Intensity map
    int_lines = []
    for sec in sections:
        t1_ms = int(round(float(sec["t1"]) * 1000.0))
        inten = int(sec.get("intensity", 1))
        int_lines.append(f"    if (ms < {t1_ms}) return {inten};")
    int_block = "\n".join(int_lines) if int_lines else "    return 1;"

    # Disco mode windows (2=disco, 3=strobe, 1=duet/melody/fast-burst pulse)
    disco_lines = []
    if disco_on:
        for sec in sections:
            t0_ms = int(round(float(sec["t0"]) * 1000.0))
            t1_ms = int(round(float(sec["t1"]) * 1000.0))
            if sec["type"] == "disco":
                disco_lines.append(f"    if (ms >= {t0_ms} && ms < {t1_ms}) return 2;")
            elif sec["type"] == "strobe":
                disco_lines.append(f"    if (ms >= {t0_ms} && ms < {t1_ms}) return 3;")
        for sec in sections:
            t0_ms = int(round(float(sec["t0"]) * 1000.0))
            t1_ms = int(round(float(sec["t1"]) * 1000.0))
            if sec["type"] in ("duet", "melody"):
                disco_lines.append(f"    if (ms >= {t0_ms} && ms < {t1_ms}) return 1;")
        for fb in (fast_bursts or []):
            t0_ms = int(round(float(fb["t0"]) * 1000.0))
            t1_ms = int(round(float(fb["t1"]) * 1000.0))
            disco_lines.append(f"    if (ms >= {t0_ms} && ms < {t1_ms}) return 1;")
    disco_block = "\n".join(disco_lines) if disco_lines else "    // Disco lights disabled or no drop blocks"

    # Transition flashes on duet/disco/strobe/fast-burst entries
    flash_pairs = []
    for sec in sections:
        if sec["type"] in ("duet", "disco", "strobe"):
            t0_ms = int(round(float(sec["t0"]) * 1000.0))
            if t0_ms < 500:
                continue
            col = "0x4800F0FF" if sec["type"] == "disco" else ("0x50FACC15" if sec["type"] == "strobe" else "0x40EC4899")
            flash_pairs.append((t0_ms, col))
    for fb in (fast_bursts or []):
        t0_ms = int(round(float(fb["t0"]) * 1000.0))
        if t0_ms >= 500 and all(abs(t0_ms - ft) > 400 for ft, _ in flash_pairs):
            flash_pairs.append((t0_ms, "0x3400E5FF"))
    flash_pairs.sort(key=lambda x: x[0])
    flash_times_hx = ", ".join(str(x[0]) for x in flash_pairs)
    flash_colors_hx = ", ".join(x[1] for x in flash_pairs)

    return f"""import flixel.FlxG;
import flixel.math.FlxMath;
import flixel.text.FlxText;
import flixel.text.FlxTextBorderStyle;
import flixel.tweens.FlxEase;
import flixel.tweens.FlxTween;
import funkin.Assets;
import funkin.Conductor;
import funkin.Paths;
import funkin.Preferences;
import funkin.graphics.FunkinSprite;
import funkin.graphics.video.FunkinVideoSprite;
import funkin.play.PlayState;
import funkin.play.song.Song;
import haxe.Json;
import sys.FileSystem;
import sys.io.File;

class {cls_name} extends Song
{{
  var targetOffX:Float = 0;
  var targetOffY:Float = 0;
  var appliedOffX:Float = 0;
  var appliedOffY:Float = 0;
  var returnTimer:Float = 0;
  var shakeCooldown:Float = 0;

  var camDynamicsEnabled:Bool = {'true' if cam_on else 'false'};
  var discoEnabled:Bool = {'true' if disco_on else 'false'};
  var particlesEnabled:Bool = {'true' if particles_on else 'false'};
  var particleTheme:String = '{eff_particle_theme}';
  var particlePoolSize:Int = {particle_pool_sz};
  var timerEnabled:Bool = {'true' if timer_on else 'false'};
  var subsEnabled:Bool = {'true' if subs_on else 'false'};
  var tvEnabled:Bool = {'true' if tv_on else 'false'};
  var tvBaseScale:Float = {tv_base_scale};
  var tvHeadCxFrac:Float = {tv_cx_frac};
  var tvHeadCyFrac:Float = {tv_cy_frac};
  var tvManualOffX:Float = {tv_off_x};
  var tvManualOffY:Float = {tv_off_y};
  var tvManualScale:Float = {tv_scale_mult};
  var tvCurScale:Float = {round(tv_base_scale * tv_scale_mult, 3)};
  var oppGroundDropY:Float = {opp_drop_y};
  var bfGroundDropY:Float = {bf_drop_y};
  var gfGroundDropY:Float = {gf_drop_y};
  var groundedApplied:Bool = false;
  var hudSafeW:Float = 1280.0;
  var hudSafeH:Float = 720.0;
  var hudIsDown:Bool = false;
  var subBoxW:Int = 680;
  var accentColor:Int = {accent_hx};
  var fallbackDurMs:Float = {safe_dur_ms};

  // Pooled Falling Theme Particles (zero GC, only active in intense drops / fast bursts!)
  var particlesCreated:Bool = false;
  var pSprites:Array<FunkinSprite> = [];
  var pVx:Array<Float> = [];
  var pVy:Array<Float> = [];
  var pSpin:Array<Float> = [];
  var pPhase:Array<Float> = [];
  var pActive:Array<Bool> = [];
  var pSpawnTimer:Float = 0;
  var pNextSlot:Int = 0;

  var flashTimes:Array<Int> = [{flash_times_hx}];
  var flashColors:Array<Int> = [{flash_colors_hx}];
  var nextFlashIdx:Int = 0;

  var lightsCreated:Bool = false;
  var stageLightsTinted:Bool = false;
  var discoWash:FunkinSprite = null;
  var rimTop:FunkinSprite = null;
  var rimBottom:FunkinSprite = null;
  var fgBeamL:FunkinSprite = null;
  var fgBeamR:FunkinSprite = null;
  var beams:Array<FunkinSprite> = [];

  // HUD Timer & Real-Time Song Progress Bar
  var hudCreated:Bool = false;
  var hudLayoutSynced:Bool = false;
  var timerBg:FunkinSprite = null;
  var timerBorder:FunkinSprite = null;
  var timerTrack:FunkinSprite = null;
  var timerFill:FunkinSprite = null;
  var timerKnob:FunkinSprite = null;
  var timerText:FlxText = null;
  var timerBarX:Float = 0;
  var timerBarY:Float = 0;
  var timerBarW:Float = 240;
  var lastTimerSec:Int = -1;
  var lastTimerPct:Int = -1;

  // HUD Exact Synced Subtitles
  var subBg:FunkinSprite = null;
  var subAccent:FunkinSprite = null;
  var subText:FlxText = null;
  var lyricLines:Array<Dynamic> = [];
  var lastLyricIdx:Int = -2;

  // TV-Head Opponent Real-Time Video
  var tvCreated:Bool = false;
  var tvBack:FunkinSprite = null;
  var tvVideo:FunkinVideoSprite = null;
  var tvBezel:FunkinSprite = null;
  var tvGlow:FunkinSprite = null;
  var tvPlaying:Bool = false;
  var tvReady:Bool = false;
  var tvTiltX:Float = 0;
  var tvTiltY:Float = 0;
  var tvAngle:Float = 0;
  var tvPulse:Float = 0;
  var tvSyncCooldown:Float = 0;

  var discoTime:Float = 0;
  var lastBeatIdx:Int = -1;
  var lastHalfBeatIdx:Int = -1;

  var arrowColors:Array<Int> = [0xFFFF2E93, 0xFF00F0FF, 0xFF12FA05, 0xFFF9393F];
  var discoColors:Array<Int> = [
    0xFFFF2E93,
    0xFF00F0FF,
    0xFFA855F7,
    0xFFFF1E56,
    0xFF3B82F6,
    0xFFFACC15,
    0xFFEC4899,
    0xFF22D3EE
  ];

  public function new()
  {{
    super('{song_id}');
  }}

  function getSectionIntensity(ms:Float):Int
  {{
{int_block}
    return 0;
  }}

  function getDiscoMode(ms:Float):Int
  {{
    if (!discoEnabled) return 0;
{disco_block}
    return 0;
  }}

  function formatMMSS(ms:Float):String
  {{
    var s:Int = Math.floor(Math.max(0, ms) / 1000.0);
    var m:Int = Math.floor(s / 60);
    var r:Int = s % 60;
    var rStr:String = r < 10 ? ('0' + r) : ('' + r);
    return m + ':' + rStr;
  }}

  function makeLightSprite(x:Float, y:Float, w:Int, h:Int, z:Int):FunkinSprite
  {{
    var s:FunkinSprite = new FunkinSprite(x, y);
    s.makeSolidColor(w, h, 0xFFFFFFFF);
    s.scrollFactor.set(0, 0);
    s.cameras = [PlayState.instance.camGame];
    s.blend = 0;
    s.alpha = 0.0;
    s.zIndex = z;
    PlayState.instance.currentStage.add(s);
    return s;
  }}

  function ensureDiscoLights():Void
  {{
    if (!discoEnabled || lightsCreated) return;
    if (PlayState.instance == null || PlayState.instance.camGame == null || PlayState.instance.currentStage == null) return;

    beams = [];
    var b1:FunkinSprite = makeLightSprite(90, -540, 150, 1800, 90);
    var b2:FunkinSprite = makeLightSprite(400, -540, 140, 1800, 91);
    var b3:FunkinSprite = makeLightSprite(740, -540, 140, 1800, 92);
    var b4:FunkinSprite = makeLightSprite(1050, -540, 150, 1800, 93);
    b1.angle = -24;
    b2.angle = -8;
    b3.angle = 8;
    b4.angle = 24;
    beams.push(b1);
    beams.push(b2);
    beams.push(b3);
    beams.push(b4);

    discoWash = makeLightSprite(-560, -540, 2400, 1800, 4750);
    fgBeamL = makeLightSprite(130, -540, 210, 1800, 4790);
    fgBeamR = makeLightSprite(940, -540, 210, 1800, 4791);
    fgBeamL.angle = -26;
    fgBeamR.angle = 26;

    rimTop = makeLightSprite(-560, -240, 2400, 290, 4840);
    rimBottom = makeLightSprite(-560, 670, 2400, 290, 4841);

    PlayState.instance.currentStage.refresh();
    lightsCreated = true;
  }}

  function detectBottomStrums():Bool
  {{
    var down:Bool = false;
    try {{ down = Preferences.downscroll; }} catch (e:Dynamic) {{ down = false; }}
    try
    {{
      if (PlayState.instance != null)
      {{
        if (PlayState.instance.playerStrumline != null && PlayState.instance.playerStrumline.y > hudSafeH * 0.42)
        {{
          down = true;
        }}
        if (PlayState.instance.healthBar != null && PlayState.instance.healthBar.y < hudSafeH * 0.35)
        {{
          down = true;
        }}
      }}
    }}
    catch (e:Dynamic) {{}}
    return down;
  }}

  function ensureBattleHud():Void
  {{
    if (hudCreated) return;
    if (PlayState.instance == null || PlayState.instance.camHUD == null) return;
    hudCreated = true;

    try
    {{
      hudSafeW = FlxG.width;
      hudSafeH = FlxG.height;
      try
      {{
        if (PlayState.instance.camHUD != null)
        {{
          if (PlayState.instance.camHUD.width > 200) hudSafeW = PlayState.instance.camHUD.width;
          if (PlayState.instance.camHUD.height > 200) hudSafeH = PlayState.instance.camHUD.height;
        }}
      }}
      catch (e:Dynamic) {{}}

      var isDown:Bool = detectBottomStrums();
      hudIsDown = isDown;

      if (timerEnabled)
      {{
        var bw:Int = Std.int(Math.min(440, Math.max(290, hudSafeW * 0.36)));
        var bh:Int = 40;
        var bx:Float = (hudSafeW - bw) * 0.5;
        var by:Float = 6;
        timerBarX = bx + 11;
        timerBarY = by + 25;
        timerBarW = bw - 22;

        timerBorder = new FunkinSprite(bx - 1, by - 1);
        timerBorder.makeSolidColor(bw + 2, bh + 2, 0xFF38BDF8);
        timerBorder.alpha = 0.42;
        timerBorder.scrollFactor.set(0, 0);
        timerBorder.cameras = [PlayState.instance.camHUD];
        timerBorder.zIndex = 2499;
        PlayState.instance.add(timerBorder);

        timerBg = new FunkinSprite(bx, by);
        timerBg.makeSolidColor(bw, bh, 0xFF090D16);
        timerBg.alpha = 0.86;
        timerBg.scrollFactor.set(0, 0);
        timerBg.cameras = [PlayState.instance.camHUD];
        timerBg.zIndex = 2500;
        PlayState.instance.add(timerBg);

        timerTrack = new FunkinSprite(timerBarX, timerBarY);
        timerTrack.makeSolidColor(Std.int(timerBarW), 9, 0xFF1E293B);
        timerTrack.alpha = 0.96;
        timerTrack.scrollFactor.set(0, 0);
        timerTrack.cameras = [PlayState.instance.camHUD];
        timerTrack.zIndex = 2501;
        PlayState.instance.add(timerTrack);

        timerFill = new FunkinSprite(timerBarX, timerBarY);
        timerFill.makeSolidColor(Std.int(timerBarW), 9, 0xFF00E5FF);
        timerFill.origin.set(0, 0);
        timerFill.offset.set(0, 0);
        timerFill.scale.x = 0.001;
        timerFill.scrollFactor.set(0, 0);
        timerFill.cameras = [PlayState.instance.camHUD];
        timerFill.zIndex = 2502;
        PlayState.instance.add(timerFill);

        timerKnob = new FunkinSprite(timerBarX - 3, timerBarY - 2);
        timerKnob.makeSolidColor(6, 13, 0xFFFFFFFF);
        timerKnob.scrollFactor.set(0, 0);
        timerKnob.cameras = [PlayState.instance.camHUD];
        timerKnob.zIndex = 2503;
        PlayState.instance.add(timerKnob);

        timerText = new FlxText(bx, by + 3, bw, '0:00 / ' + formatMMSS(fallbackDurMs) + '  ·  0%', 14);
        timerText.setFormat(Paths.font('vcr.ttf'), 14, 0xFFF8FAFC, 'center', FlxTextBorderStyle.OUTLINE, 0xFF000000);
        timerText.autoSize = false;
        timerText.fieldWidth = bw;
        timerText.borderSize = 1.6;
        timerText.scrollFactor.set(0, 0);
        timerText.cameras = [PlayState.instance.camHUD];
        timerText.zIndex = 2504;
        PlayState.instance.add(timerText);
      }}

      if (subsEnabled)
      {{
        lyricLines = [];
        try
        {{
          var lp:String = Paths.json('songs/{song_id}/lyrics');
          if (Assets.exists(lp))
          {{
            var parsed:Dynamic = Json.parse(Assets.getText(lp));
            if (parsed != null && parsed.lines != null) lyricLines = parsed.lines;
          }}
        }}
        catch (e:Dynamic) {{ lyricLines = []; }}

        if (lyricLines != null && lyricLines.length > 0)
        {{
          // Mobile-safe centered pill: max 620px & never wider than 60% of camHUD width (zero cutoff!)
          var sw:Int = Std.int(Math.min(620, Math.max(340, hudSafeW * 0.60)));
          subBoxW = sw;
          var sx:Float = (hudSafeW - sw) * 0.5;
          // On Mobile/Downscroll (strums at bottom, health bar at top): sit cleanly in upper-center BELOW Score!
          var sy:Float = isDown ? 136 : (hudSafeH - 196);

          subBg = new FunkinSprite(sx, sy);
          subBg.makeSolidColor(sw, 54, 0xFF080B12);
          subBg.alpha = 0.0;
          subBg.scrollFactor.set(0, 0);
          subBg.cameras = [PlayState.instance.camHUD];
          subBg.zIndex = 2400;
          PlayState.instance.add(subBg);

          subAccent = new FunkinSprite(sx, sy + 4);
          subAccent.makeSolidColor(4, 46, accentColor);
          subAccent.alpha = 0.0;
          subAccent.scrollFactor.set(0, 0);
          subAccent.cameras = [PlayState.instance.camHUD];
          subAccent.zIndex = 2401;
          PlayState.instance.add(subAccent);

          subText = new FlxText(sx + 14, sy + 7, sw - 28, '', 18);
          subText.setFormat(Paths.font('vcr.ttf'), 18, 0xFFFFFFFF, 'center', FlxTextBorderStyle.OUTLINE, 0xFF000000);
          subText.autoSize = false;
          subText.fieldWidth = sw - 28;
          subText.wordWrap = true;
          subText.borderSize = 1.9;
          subText.alpha = 0.0;
          subText.scrollFactor.set(0, 0);
          subText.cameras = [PlayState.instance.camHUD];
          subText.zIndex = 2402;
          PlayState.instance.add(subText);
        }}
      }}

      PlayState.instance.refresh();
    }}
    catch (e:Dynamic) {{}}
  }}

  function ensureCharacterGrounding():Void
  {{
    if (groundedApplied) return;
    if (PlayState.instance == null || PlayState.instance.currentStage == null) return;
    var st = PlayState.instance.currentStage;
    var dad = st.getDad();
    var bf = st.getBoyfriend();
    var gf = st.getGirlfriend();
    if (dad == null && bf == null) return;
    groundedApplied = true;
    try
    {{
      if (dad != null && oppGroundDropY > 0.5)
      {{
        if (dad.originalPosition != null) dad.originalPosition.y += oppGroundDropY;
        dad.y += oppGroundDropY;
      }}
      if (bf != null && bfGroundDropY > 0.5)
      {{
        if (bf.originalPosition != null) bf.originalPosition.y += bfGroundDropY;
        bf.y += bfGroundDropY;
      }}
      if (gf != null && gfGroundDropY > 0.5)
      {{
        if (gf.originalPosition != null) gf.originalPosition.y += gfGroundDropY;
        gf.y += gfGroundDropY;
      }}
    }}
    catch (e:Dynamic) {{}}
  }}

  function computeTVScale(dad:Dynamic):Float
  {{
    var s:Float = tvBaseScale * tvManualScale;
    if (s < 0.45) s = 0.45;
    if (s > 1.65) s = 1.65;
    return s;
  }}

  function applyTVSizes(s:Float):Void
  {{
    tvCurScale = s;
    // Exact 340:232 proportions matching tv_bezel.png (inner screen window x=24..284, y=50..206)
    var bw:Int = Std.int(Math.round(310.0 * s));
    var bh:Int = Std.int(Math.round(212.0 * s));
    var vw:Int = Std.int(Math.round(238.0 * s));
    var vh:Int = Std.int(Math.round(143.0 * s));
    if (tvBack != null)
    {{
      tvBack.setGraphicSize(vw + 6, vh + 6);
      tvBack.updateHitbox();
    }}
    if (tvVideo != null && tvReady)
    {{
      tvVideo.setGraphicSize(vw, vh);
      tvVideo.updateHitbox();
    }}
    if (tvGlow != null)
    {{
      tvGlow.setGraphicSize(vw + 2, vh + 2);
      tvGlow.updateHitbox();
    }}
    if (tvBezel != null)
    {{
      tvBezel.setGraphicSize(bw, bh);
      tvBezel.updateHitbox();
    }}
  }}

  function ensureTVHead():Void
  {{
    if (!tvEnabled || tvCreated) return;
    if (PlayState.instance == null || PlayState.instance.currentStage == null) return;
    var dad = PlayState.instance.currentStage.getDad();
    if (dad == null) return;
    tvCreated = true;

    try
    {{
      var vidPath:String = Paths.videos('mm-{song_id}');
      if (vidPath == null || !Assets.exists(vidPath))
      {{
        tvEnabled = false;
        return;
      }}

      var sfX:Float = dad.scrollFactor.x;
      var sfY:Float = dad.scrollFactor.y;
      var baseZ:Int = dad.zIndex + 2;
      var initS:Float = computeTVScale(dad);

      tvVideo = new FunkinVideoSprite(0, 0);
      tvVideo.scrollFactor.set(sfX, sfY);
      tvVideo.cameras = [PlayState.instance.camGame];
      tvVideo.zIndex = baseZ + 1;
      tvVideo.antialiasing = true;

      if (tvVideo.bitmap != null)
      {{
        tvVideo.bitmap.onFormatSetup.add(function()
        {{
          if (tvVideo != null)
          {{
            tvReady = true;
            var curDad = (PlayState.instance != null && PlayState.instance.currentStage != null) ? PlayState.instance.currentStage.getDad() : null;
            applyTVSizes(computeTVScale(curDad));
            if (curDad != null) positionTVHead(curDad);
          }}
        }});
      }}

      var loadedOk:Bool = tvVideo.load(vidPath, [':no-audio']);
      // Android/Polymod .zip fix: hxvlc/libvlc cannot open .mp4 compressed inside mods/MiMusica.zip.
      // Extract the lightweight .mp4 to a real local cache file on disk and load from there!
      if (!loadedOk)
      {{
        try
        {{
          var vidBytes = Assets.getBytes(vidPath);
          if (vidBytes != null && vidBytes.length > 2048)
          {{
            var cacheDir:String = 'mods/.mimusica_tv_cache';
            try {{ if (!FileSystem.exists(cacheDir)) FileSystem.createDirectory(cacheDir); }} catch (_e1:Dynamic) {{ cacheDir = '.'; }}
            var cachePath:String = cacheDir + '/mm-{song_id}.mp4';
            var needWrite:Bool = true;
            try
            {{
              if (FileSystem.exists(cachePath) && FileSystem.stat(cachePath).size == vidBytes.length)
                needWrite = false;
            }}
            catch (_e2:Dynamic) {{ needWrite = true; }}
            if (needWrite) File.saveBytes(cachePath, vidBytes);
            loadedOk = tvVideo.load(cachePath, [':no-audio']);
          }}
        }}
        catch (ze:Dynamic)
        {{
          trace('[MiMusica TV-Head] Zip cache fallback error: ' + ze);
        }}
      }}
      if (!loadedOk)
      {{
        destroyTVHead();
        tvEnabled = false;
        return;
      }}

      tvBack = new FunkinSprite(0, 0);
      tvBack.makeSolidColor(272, 166, 0xFF07090F);
      tvBack.scrollFactor.set(sfX, sfY);
      tvBack.cameras = [PlayState.instance.camGame];
      tvBack.zIndex = baseZ;
      PlayState.instance.currentStage.add(tvBack);

      PlayState.instance.currentStage.add(tvVideo);

      tvGlow = new FunkinSprite(0, 0);
      tvGlow.makeSolidColor(268, 162, 0xFFFFFFFF);
      tvGlow.blend = 0;
      tvGlow.alpha = 0.0;
      tvGlow.scrollFactor.set(sfX, sfY);
      tvGlow.cameras = [PlayState.instance.camGame];
      tvGlow.zIndex = baseZ + 2;
      PlayState.instance.currentStage.add(tvGlow);

      tvBezel = new FunkinSprite(0, 0);
      tvBezel.loadGraphic(Paths.image('mimusica/tv_bezel'));
      tvBezel.scrollFactor.set(sfX, sfY);
      tvBezel.cameras = [PlayState.instance.camGame];
      tvBezel.zIndex = baseZ + 3;
      PlayState.instance.currentStage.add(tvBezel);

      applyTVSizes(initS);
      PlayState.instance.currentStage.refresh();
      positionTVHead(dad);
    }}
    catch (e:Dynamic)
    {{
      trace('[MiMusica TV-Head] Error: ' + e);
      destroyTVHead();
      tvEnabled = false;
    }}
  }}

  function positionTVHead(dad:Dynamic):Void
  {{
    if (dad == null || tvBezel == null) return;
    var s:Float = computeTVScale(dad);
    if (Math.abs(s - tvCurScale) > 0.04) applyTVSizes(s);

    var bobY:Float = -tvPulse * (7.0 * s);
    var headCx:Float = dad.x + (dad.width * tvHeadCxFrac) + tvManualOffX;
    var headCy:Float = dad.y + (dad.height * tvHeadCyFrac) + tvManualOffY;
    // Center the 310x212 TV screen (inner screen center at x=141*s, y=117*s) right on the head!
    var bx:Float = headCx - (141.0 * s) + tvTiltX;
    var by:Float = headCy - (117.0 * s) + tvTiltY + bobY;

    if (tvBack != null)
    {{
      tvBack.setPosition(bx + 19.0 * s, by + 43.0 * s);
      tvBack.angle = tvAngle;
    }}
    if (tvVideo != null)
    {{
      tvVideo.setPosition(bx + 22.0 * s, by + 46.0 * s);
      tvVideo.angle = tvAngle;
    }}
    if (tvGlow != null)
    {{
      tvGlow.setPosition(bx + 21.0 * s, by + 45.0 * s);
      tvGlow.angle = tvAngle;
    }}
    tvBezel.setPosition(bx, by);
    tvBezel.angle = tvAngle;
  }}

  function ensureParticles():Void
  {{
    if (!particlesEnabled || particlesCreated) return;
    if (PlayState.instance == null || PlayState.instance.camGame == null || PlayState.instance.currentStage == null) return;
    particlesCreated = true;
    pSprites = [];
    pVx = [];
    pVy = [];
    pSpin = [];
    pPhase = [];
    pActive = [];
    try
    {{
      for (i in 0...particlePoolSize)
      {{
        var imgKey:String = 'mimusica/particles/' + particleTheme + '_' + (i % 4);
        var pPath:String = Paths.image(imgKey);
        if (pPath == null || !Assets.exists(pPath))
        {{
          particlesEnabled = false;
          return;
        }}
        var sp:FunkinSprite = new FunkinSprite(-200, -200);
        sp.loadGraphic(pPath);
        sp.scrollFactor.set(0.18, 0.18);
        sp.cameras = [PlayState.instance.camGame];
        sp.zIndex = 95;
        sp.alpha = 0.0;
        sp.antialiasing = true;
        PlayState.instance.currentStage.add(sp);
        pSprites.push(sp);
        pVx.push(0);
        pVy.push(140);
        pSpin.push(0);
        pPhase.push(i * 1.17);
        pActive.push(false);
      }}
      PlayState.instance.currentStage.refresh();
    }}
    catch (e:Dynamic)
    {{
      particlesEnabled = false;
    }}
  }}

  function spawnOneParticle(intense:Bool):Void
  {{
    if (!particlesCreated || pSprites.length == 0) return;
    var idx:Int = pNextSlot % pSprites.length;
    pNextSlot++;
    var sp:FunkinSprite = pSprites[idx];
    if (sp == null) return;
    var sc:Float = intense ? FlxG.random.float(0.55, 0.96) : FlxG.random.float(0.45, 0.78);
    sp.scale.set(sc, sc);
    sp.setPosition(FlxG.random.float(-60, FlxG.width + 60), FlxG.random.float(-90, -30));
    sp.angle = FlxG.random.float(-45, 45);
    sp.alpha = intense ? 0.88 : 0.70;
    pVx[idx] = FlxG.random.float(-38, 38);
    pVy[idx] = intense ? FlxG.random.float(155, 275) : FlxG.random.float(110, 190);
    pSpin[idx] = FlxG.random.float(-95, 95);
    pPhase[idx] = FlxG.random.float(0, 6.28);
    pActive[idx] = true;
  }}

  function updateParticles(dt:Float, ms:Float, discoMode:Int, inten:Int):Void
  {{
    if (!particlesEnabled || !particlesCreated || pSprites.length == 0) return;
    var activeNow:Bool = (ms >= 0) && (discoMode > 0 || inten >= 2);
    if (activeNow)
    {{
      var interval:Float = (discoMode >= 2 || inten >= 3) ? 0.14 : 0.28;
      pSpawnTimer -= dt;
      if (pSpawnTimer <= 0)
      {{
        pSpawnTimer = interval;
        spawnOneParticle(discoMode >= 2 || inten >= 3);
      }}
    }}
    for (i in 0...pSprites.length)
    {{
      if (!pActive[i]) continue;
      var sp:FunkinSprite = pSprites[i];
      if (sp == null) continue;
      pPhase[i] += dt * 2.4;
      sp.x += (pVx[i] + Math.sin(pPhase[i]) * 42.0) * dt;
      sp.y += pVy[i] * dt;
      sp.angle += pSpin[i] * dt;
      if (!activeNow)
      {{
        sp.alpha -= dt * 1.1;
      }}
      else if (sp.y > FlxG.height - 90)
      {{
        sp.alpha -= dt * 1.8;
      }}
      if (sp.y > FlxG.height + 90 || sp.alpha <= 0.02)
      {{
        sp.alpha = 0.0;
        pActive[i] = false;
      }}
    }}
  }}

  function destroyTVHead():Void
  {{
    var st = (PlayState.instance != null) ? PlayState.instance.currentStage : null;
    try
    {{
      if (tvVideo != null)
      {{
        tvVideo.stop();
        if (st != null) st.remove(tvVideo, true);
        tvVideo.destroy();
      }}
    }}
    catch (e:Dynamic) {{}}
    try {{ if (tvBack != null) {{ if (st != null) st.remove(tvBack, true); tvBack.destroy(); }} }} catch (e:Dynamic) {{}}
    try {{ if (tvGlow != null) {{ if (st != null) st.remove(tvGlow, true); tvGlow.destroy(); }} }} catch (e:Dynamic) {{}}
    try {{ if (tvBezel != null) {{ if (st != null) st.remove(tvBezel, true); tvBezel.destroy(); }} }} catch (e:Dynamic) {{}}
    tvVideo = null;
    tvBack = null;
    tvBezel = null;
    tvGlow = null;
    tvCreated = false;
    tvPlaying = false;
    tvReady = false;
  }}

  function updateBattleHud(ms:Float):Void
  {{
    // Re-check Mobile touch-strum / healthBar layout once strumlines settle (fixes Android where downscroll pref is false!)
    if (!hudLayoutSynced && ms > 80)
    {{
      var nowDown:Bool = detectBottomStrums();
      if (nowDown != hudIsDown)
      {{
        hudIsDown = nowDown;
        lastLyricIdx = -2;
      }}
      hudLayoutSynced = true;
    }}

    if (timerEnabled && timerFill != null && timerText != null)
    {{
      var totalMs:Float = fallbackDurMs;
      try
      {{
        if (PlayState.instance != null && PlayState.instance.currentSongLengthMs > 1000)
        {{
          totalMs = PlayState.instance.currentSongLengthMs;
        }}
      }}
      catch (e:Dynamic) {{}}

      var clamped:Float = Math.max(0.0, Math.min(totalMs, ms));
      var frac:Float = totalMs > 0 ? Math.max(0.0, Math.min(1.0, clamped / totalMs)) : 0.0;
      timerFill.origin.set(0, 0);
      timerFill.offset.set(0, 0);
      timerFill.scale.x = Math.max(0.002, frac);
      if (timerKnob != null)
      {{
        timerKnob.x = timerBarX + (timerBarW * frac) - 3.0;
      }}

      var curSec:Int = Math.floor(clamped / 1000.0);
      var pctInt:Int = Std.int(Math.round(frac * 100.0));
      if (curSec != lastTimerSec || pctInt != lastTimerPct)
      {{
        lastTimerSec = curSec;
        lastTimerPct = pctInt;
        var remMs:Float = Math.max(0.0, totalMs - clamped);
        timerText.text = formatMMSS(clamped) + ' / ' + formatMMSS(totalMs) + '  ·  ' + pctInt + '%  (-' + formatMMSS(remMs) + ')';
      }}
    }}

    if (subsEnabled && subText != null && lyricLines != null && lyricLines.length > 0)
    {{
      var foundIdx:Int = -1;
      for (i in 0...lyricLines.length)
      {{
        var ln:Dynamic = lyricLines[i];
        if (ms >= ln.t0 - 60 && ms <= ln.t1 + 90)
        {{
          foundIdx = i;
          break;
        }}
        if (ln.t0 > ms + 120) break;
      }}

      if (foundIdx != lastLyricIdx)
      {{
        lastLyricIdx = foundIdx;
        if (foundIdx >= 0)
        {{
          var cur:Dynamic = lyricLines[foundIdx];
          var txt:String = Std.string(cur.txt != null ? cur.txt : '');
          var twoLines:Bool = (txt.indexOf('\\n') >= 0) || (txt.length > 34);
          var fsz:Int = twoLines ? 15 : 18;
          if (subText.size != fsz) subText.size = fsz;
          subText.text = txt;
          var bgH:Int = twoLines ? 56 : 40;
          var sx:Float = (hudSafeW - subBoxW) * 0.5;
          // Mobile/Downscroll: cleanly below Score (y=136), NEVER behind bottom touch arrows!
          var sy:Float = hudIsDown ? 136 : (hudSafeH - 138 - bgH);
          var lineCol:Int = accentColor;
          if (cur.who == 'opp') lineCol = 0xFFFF2E93;
          else if (cur.who == 'bf') lineCol = 0xFF00E5FF;
          else if (cur.who == 'duet') lineCol = 0xFFFACC15;
          if (subBg != null)
          {{
            subBg.setPosition(sx, sy);
            subBg.setGraphicSize(subBoxW, bgH);
            subBg.updateHitbox();
            subBg.alpha = 0.74;
          }}
          if (subAccent != null)
          {{
            subAccent.setPosition(sx, sy + 4);
            subAccent.setGraphicSize(4, bgH - 8);
            subAccent.updateHitbox();
            subAccent.color = lineCol;
            subAccent.alpha = 0.96;
          }}
          subText.setPosition(sx + 14, sy + (twoLines ? 7 : 9));
          subText.alpha = 1.0;
        }}
        else
        {{
          subText.text = '';
          if (subBg != null) subBg.alpha = 0.0;
          if (subAccent != null) subAccent.alpha = 0.0;
          subText.alpha = 0.0;
        }}
      }}
    }}
  }}

  function restoreStageProps():Void
  {{
    if (!stageLightsTinted) return;
    if (PlayState.instance == null || PlayState.instance.currentStage == null) return;

    var propNames:Array<String> = ['lightAbove', 'orangeLight', 'brightLightSmall', 'lightgreen', 'lightred'];
    for (name in propNames)
    {{
      var p = PlayState.instance.currentStage.getNamedProp(name);
      if (p != null)
      {{
        FlxTween.cancelTweensOf(p);
        p.color = 0xFFFFFFFF;
        p.alpha = 1.0;
      }}
    }}
    stageLightsTinted = false;
  }}

  function pulseSprite(s:FunkinSprite, color:Int, peakAlpha:Float, duration:Float):Void
  {{
    if (s == null) return;
    FlxTween.cancelTweensOf(s);
    s.color = color;
    s.alpha = peakAlpha;
    FlxTween.tween(s, {{alpha: 0.0}}, duration, {{ease: FlxEase.quadOut}});
  }}

  function tintStageLights(c1:Int, c2:Int, peakAlpha:Float, duration:Float):Void
  {{
    if (PlayState.instance == null || PlayState.instance.currentStage == null) return;
    stageLightsTinted = true;

    var pAbove = PlayState.instance.currentStage.getNamedProp('lightAbove');
    if (pAbove != null)
    {{
      FlxTween.cancelTweensOf(pAbove);
      pAbove.color = c1;
      pAbove.alpha = peakAlpha;
      FlxTween.tween(pAbove, {{alpha: 0.35}}, duration, {{ease: FlxEase.quadOut}});
    }}

    var pOrange = PlayState.instance.currentStage.getNamedProp('orangeLight');
    if (pOrange != null)
    {{
      FlxTween.cancelTweensOf(pOrange);
      pOrange.color = c2;
      pOrange.alpha = peakAlpha;
      FlxTween.tween(pOrange, {{alpha: 0.25}}, duration, {{ease: FlxEase.quadOut}});
    }}

    var pSmall = PlayState.instance.currentStage.getNamedProp('brightLightSmall');
    if (pSmall != null) pSmall.color = c1;
    var pGreen = PlayState.instance.currentStage.getNamedProp('lightgreen');
    if (pGreen != null) pGreen.color = c2;
    var pRed = PlayState.instance.currentStage.getNamedProp('lightred');
    if (pRed != null) pRed.color = c1;
  }}

  function triggerDiscoBeat(beatIdx:Int, mode:Int):Void
  {{
    if (!lightsCreated) return;
    var n:Int = discoColors.length;
    var c1:Int = discoColors[beatIdx % n];
    var c2:Int = discoColors[(beatIdx + 3) % n];
    var c3:Int = discoColors[(beatIdx + 5) % n];
    var evenBeat:Bool = (beatIdx % 2 == 0);
    var downbeat:Bool = (beatIdx % 4 == 0);

    if (mode == 2)
    {{
      if (downbeat)
      {{
        if (beams.length >= 4)
        {{
          pulseSprite(beams[0], c1, 0.50, 0.44);
          pulseSprite(beams[1], c2, 0.44, 0.44);
          pulseSprite(beams[2], c2, 0.44, 0.44);
          pulseSprite(beams[3], c1, 0.50, 0.44);
        }}
        pulseSprite(fgBeamL, c1, 0.24, 0.42);
        pulseSprite(fgBeamR, c2, 0.24, 0.42);
        pulseSprite(discoWash, c1, 0.20, 0.42);
        pulseSprite(rimTop, c2, 0.36, 0.40);
        pulseSprite(rimBottom, c1, 0.36, 0.40);
      }}
      else if (evenBeat)
      {{
        if (beams.length >= 4)
        {{
          pulseSprite(beams[0], c1, 0.46, 0.40);
          pulseSprite(beams[2], c2, 0.46, 0.40);
        }}
        pulseSprite(fgBeamL, c1, 0.20, 0.38);
        pulseSprite(discoWash, c2, 0.14, 0.38);
        pulseSprite(rimTop, c1, 0.28, 0.36);
        pulseSprite(rimBottom, c2, 0.24, 0.36);
      }}
      else
      {{
        if (beams.length >= 4)
        {{
          pulseSprite(beams[1], c2, 0.46, 0.40);
          pulseSprite(beams[3], c3, 0.46, 0.40);
        }}
        pulseSprite(fgBeamR, c2, 0.20, 0.38);
        pulseSprite(discoWash, c1, 0.14, 0.38);
        pulseSprite(rimTop, c2, 0.24, 0.36);
        pulseSprite(rimBottom, c3, 0.28, 0.36);
      }}
      tintStageLights(c1, c2, 1.0, 0.42);
    }}
    else if (mode == 1)
    {{
      if (beams.length >= 4)
      {{
        if (evenBeat)
        {{
          pulseSprite(beams[0], c1, 0.22, 0.42);
          pulseSprite(beams[3], c2, 0.22, 0.42);
        }}
        else
        {{
          pulseSprite(beams[1], c2, 0.20, 0.42);
          pulseSprite(beams[2], c1, 0.20, 0.42);
        }}
      }}
      if (downbeat)
      {{
        pulseSprite(discoWash, c1, 0.08, 0.38);
        pulseSprite(rimBottom, c2, 0.18, 0.36);
      }}
      tintStageLights(c1, c2, 0.90, 0.44);
    }}
  }}

  function triggerDiscoStrobe(halfBeatIdx:Int):Void
  {{
    if (!lightsCreated) return;
    var n:Int = discoColors.length;
    var c1:Int = discoColors[halfBeatIdx % n];
    var c2:Int = discoColors[(halfBeatIdx + 2) % n];
    var evenHalf:Bool = (halfBeatIdx % 2 == 0);

    if (beams.length >= 4)
    {{
      if (evenHalf)
      {{
        pulseSprite(beams[0], c1, 0.56, 0.21);
        pulseSprite(beams[2], c2, 0.52, 0.21);
        pulseSprite(fgBeamL, c1, 0.28, 0.20);
      }}
      else
      {{
        pulseSprite(beams[1], c2, 0.56, 0.21);
        pulseSprite(beams[3], c1, 0.52, 0.21);
        pulseSprite(fgBeamR, c2, 0.28, 0.20);
      }}
    }}
    pulseSprite(discoWash, c1, 0.24, 0.20);
    pulseSprite(rimTop, c1, 0.42, 0.20);
    pulseSprite(rimBottom, c2, 0.42, 0.20);
    tintStageLights(c1, c2, 1.0, 0.20);
  }}

  function clearDiscoLights():Void
  {{
    for (b in beams)
    {{
      if (b != null)
      {{
        FlxTween.cancelTweensOf(b);
        b.alpha = 0.0;
      }}
    }}
    if (discoWash != null) {{ FlxTween.cancelTweensOf(discoWash); discoWash.alpha = 0.0; }}
    if (fgBeamL != null) {{ FlxTween.cancelTweensOf(fgBeamL); fgBeamL.alpha = 0.0; }}
    if (fgBeamR != null) {{ FlxTween.cancelTweensOf(fgBeamR); fgBeamR.alpha = 0.0; }}
    if (rimTop != null) {{ FlxTween.cancelTweensOf(rimTop); rimTop.alpha = 0.0; }}
    if (rimBottom != null) {{ FlxTween.cancelTweensOf(rimBottom); rimBottom.alpha = 0.0; }}
    restoreStageProps();
  }}

  function resetCameraDynamics():Void
  {{
    if (PlayState.instance != null && PlayState.instance.cameraFollowPoint != null)
    {{
      PlayState.instance.cameraFollowPoint.x -= appliedOffX;
      PlayState.instance.cameraFollowPoint.y -= appliedOffY;
    }}
    targetOffX = 0;
    targetOffY = 0;
    appliedOffX = 0;
    appliedOffY = 0;
    returnTimer = 0;
    shakeCooldown = 0;
    discoTime = 0;
    lastBeatIdx = -1;
    lastHalfBeatIdx = -1;
    nextFlashIdx = 0;
    lastTimerSec = -1;
    lastLyricIdx = -2;
    tvTiltX = 0;
    tvTiltY = 0;
    tvAngle = 0;
    tvPulse = 0;
    clearDiscoLights();
  }}

  function onCreate(event:ScriptEvent):Void
  {{
    super.onCreate(event);
    lightsCreated = false;
    particlesCreated = false;
    pSprites = [];
    pActive = [];
    stageLightsTinted = false;
    hudCreated = false;
    hudLayoutSynced = false;
    groundedApplied = false;
    discoWash = null;
    rimTop = null;
    rimBottom = null;
    fgBeamL = null;
    fgBeamR = null;
    beams = [];
    timerBorder = null;
    timerBg = null;
    timerTrack = null;
    timerFill = null;
    timerKnob = null;
    timerText = null;
    lastTimerSec = -1;
    lastTimerPct = -1;
    subBg = null;
    subAccent = null;
    subText = null;
    destroyTVHead();
    resetCameraDynamics();
  }}

  function onSongRetry(event:ScriptEvent):Void
  {{
    super.onSongRetry(event);
    resetCameraDynamics();
    try
    {{
      if (tvVideo != null && tvVideo.bitmap != null)
      {{
        tvVideo.pause();
        tvVideo.bitmap.time = 0;
        tvPlaying = false;
      }}
    }}
    catch (e:Dynamic) {{}}
  }}

  public override function onPause(event:PauseScriptEvent):Void
  {{
    super.onPause(event);
    try {{ if (tvVideo != null && tvPlaying) tvVideo.pause(); }} catch (e:Dynamic) {{}}
  }}

  public override function onResume(event:ScriptEvent):Void
  {{
    super.onResume(event);
    try {{ if (tvVideo != null && tvPlaying) tvVideo.resume(); }} catch (e:Dynamic) {{}}
  }}

  public override function onSongEnd(event:CountdownScriptEvent):Void
  {{
    super.onSongEnd(event);
    resetCameraDynamics();
    try {{ if (tvVideo != null) tvVideo.stop(); }} catch (e:Dynamic) {{}}
    tvPlaying = false;
  }}

  function onDestroy(event:ScriptEvent):Void
  {{
    targetOffX = 0;
    targetOffY = 0;
    appliedOffX = 0;
    appliedOffY = 0;
    lightsCreated = false;
    particlesCreated = false;
    pSprites = [];
    pActive = [];
    stageLightsTinted = false;
    hudCreated = false;
    groundedApplied = false;
    discoWash = null;
    rimTop = null;
    rimBottom = null;
    fgBeamL = null;
    fgBeamR = null;
    beams = [];
    destroyTVHead();
    super.onDestroy(event);
  }}

  function onNoteHit(event:HitNoteScriptEvent):Void
  {{
    super.onNoteHit(event);
    if (event.eventCanceled) return;
    if (PlayState.instance == null || PlayState.instance.cameraFollowPoint == null) return;

    var dir:Int = event.note.noteData.getDirection();

      // Animate TV-Head bounce, directional tilt & RGB CRT glow whenever Rival sings!
    if (tvEnabled && tvBezel != null && !event.note.noteData.getMustHitNote())
    {{
      tvPulse = 1.0;
      switch (dir)
      {{
        case 0: tvTiltX = -11; tvTiltY = 0; tvAngle = -3.8;
        case 1: tvTiltX = 0; tvTiltY = 10; tvAngle = 0;
        case 2: tvTiltX = 0; tvTiltY = -11; tvAngle = 0;
        case 3: tvTiltX = 11; tvTiltY = 0; tvAngle = 3.8;
      }}
      if (tvGlow != null && dir >= 0 && dir < 4)
      {{
        pulseSprite(tvGlow, arrowColors[dir], 0.22, 0.22);
      }}
    }}

    if (!camDynamicsEnabled) return;

    var ms:Float = Conductor.instance != null ? Conductor.instance.songPosition : 0;
    var intensity:Int = getSectionIntensity(ms);

    var moveAmt:Float = 14.0;
    if (intensity == 0) moveAmt = 7.0;
    else if (intensity == 2) moveAmt = 24.0;
    else if (intensity == 3) moveAmt = 34.0;

    switch (dir)
    {{
      case 0: targetOffX = -moveAmt; targetOffY = 0;
      case 1: targetOffX = 0; targetOffY = moveAmt;
      case 2: targetOffX = 0; targetOffY = -moveAmt;
      case 3: targetOffX = moveAmt; targetOffY = 0;
    }}

    returnTimer = 0.16;

    if (intensity == 3 && shakeCooldown <= 0 && PlayState.instance.camGame != null)
    {{
      PlayState.instance.camGame.shake(0.0018, 0.05);
      shakeCooldown = 0.17;
    }}
  }}

  function onUpdate(event:UpdateScriptEvent):Void
  {{
    super.onUpdate(event);
    if (PlayState.instance == null || PlayState.instance.cameraFollowPoint == null) return;

    ensureCharacterGrounding();
    ensureDiscoLights();
    ensureParticles();
    ensureBattleHud();
    ensureTVHead();

    var dt:Float = event.elapsed;
    if (shakeCooldown > 0) shakeCooldown -= dt;
    if (tvSyncCooldown > 0) tvSyncCooldown -= dt;

    if (Conductor.instance != null && PlayState.instance.camGame != null)
    {{
      var ms:Float = Conductor.instance.songPosition;
      updateBattleHud(ms);

      // Keep TV-Head video locked to songPosition & anchored on Daddy Dearest!
      if (tvEnabled && tvCreated && PlayState.instance.currentStage != null)
      {{
        var dad = PlayState.instance.currentStage.getDad();
        var decay:Float = Math.min(1.0, dt * 10.0);
        tvTiltX = FlxMath.lerp(tvTiltX, 0, decay);
        tvTiltY = FlxMath.lerp(tvTiltY, 0, decay);
        tvAngle = FlxMath.lerp(tvAngle, 0, decay);
        tvPulse = Math.max(0.0, tvPulse - dt * 5.0);
        positionTVHead(dad);

        try
        {{
          if (tvVideo != null)
          {{
            if (!tvReady && tvVideo.bitmap != null && tvVideo.bitmap.bitmapData != null && tvVideo.bitmap.bitmapData.width > 16)
            {{
              tvReady = true;
              applyTVSizes(computeTVScale(dad));
              positionTVHead(dad);
            }}
            if (!tvPlaying && ms >= 0)
            {{
              tvVideo.play();
              tvPlaying = true;
            }}
            else if (tvPlaying && tvReady && tvSyncCooldown <= 0 && tvVideo.bitmap != null && ms >= 0)
            {{
              var drift:Float = Math.abs(tvVideo.bitmap.time - ms);
              if (drift > 450)
              {{
                tvVideo.bitmap.time = Std.int(ms);
                tvSyncCooldown = 1.2;
              }}
            }}
          }}
        }}
        catch (e:Dynamic) {{}}
      }}

      while (nextFlashIdx < flashTimes.length && ms >= flashTimes[nextFlashIdx])
      {{
        if (ms - flashTimes[nextFlashIdx] < 900 && discoEnabled)
        {{
          PlayState.instance.camGame.flash(flashColors[nextFlashIdx], 0.28);
        }}
        nextFlashIdx++;
      }}

      var discoMode:Int = getDiscoMode(ms);
      var secInten:Int = getSectionIntensity(ms);
      updateParticles(dt, ms, discoMode, secInten);
      if (ms >= 0 && discoMode > 0)
      {{
        var sweepSpeed:Float = 1.7;
        if (discoMode == 2) sweepSpeed = 3.1;
        else if (discoMode == 3) sweepSpeed = 5.4;

        discoTime += dt * sweepSpeed;

        if (lightsCreated && beams.length >= 4)
        {{
          beams[0].angle = -18.0 + Math.sin(discoTime) * 26.0;
          beams[1].angle = -6.0 + Math.cos(discoTime * 1.15 + 0.8) * 28.0;
          beams[2].angle = 6.0 - Math.cos(discoTime * 1.15 + 0.8) * 28.0;
          beams[3].angle = 18.0 - Math.sin(discoTime) * 26.0;
          if (fgBeamL != null) fgBeamL.angle = -24.0 + Math.sin(discoTime * 0.9 + 1.2) * 20.0;
          if (fgBeamR != null) fgBeamR.angle = 24.0 - Math.sin(discoTime * 0.9 + 1.2) * 20.0;
        }}

        if (discoMode == 3)
        {{
          var halfBeatIdx:Int = Math.floor(ms / {half_beat_ms});
          if (halfBeatIdx != lastHalfBeatIdx)
          {{
            lastHalfBeatIdx = halfBeatIdx;
            lastBeatIdx = Math.floor(ms / {beat_ms});
            triggerDiscoStrobe(halfBeatIdx);
          }}
        }}
        else
        {{
          var beatIdx:Int = Math.floor(ms / {beat_ms});
          if (beatIdx != lastBeatIdx)
          {{
            lastBeatIdx = beatIdx;
            lastHalfBeatIdx = Math.floor(ms / {half_beat_ms});
            triggerDiscoBeat(beatIdx, discoMode);
          }}
        }}
      }}
      else if (stageLightsTinted)
      {{
        restoreStageProps();
      }}
    }}

    if (camDynamicsEnabled)
    {{
      if (returnTimer > 0)
      {{
        returnTimer -= dt;
        if (returnTimer <= 0)
        {{
          targetOffX = 0;
          targetOffY = 0;
        }}
      }}

      var speed:Float = dt * 12.0;
      if (speed > 1.0) speed = 1.0;

      var nextOffX:Float = FlxMath.lerp(appliedOffX, targetOffX, speed);
      var nextOffY:Float = FlxMath.lerp(appliedOffY, targetOffY, speed);

      PlayState.instance.cameraFollowPoint.x += (nextOffX - appliedOffX);
      PlayState.instance.cameraFollowPoint.y += (nextOffY - appliedOffY);

      appliedOffX = nextOffX;
      appliedOffY = nextOffY;
    }}
  }}
}}
"""


def ensure_polymod_meta(api_version: str = None):
    """Auto-create mods/MiMusica/_polymod_meta.json on fresh installs so FNF v0.8.6 - v0.8.9+ loads the mod immediately!"""
    os.makedirs(MOD_DIR, exist_ok=True)
    meta_path = os.path.join(MOD_DIR, "_polymod_meta.json")
    if not os.path.exists(meta_path):
        meta = {
            "title": "Mi Musica Mod Pack",
            "description": "Mod generado con FNF MiMusica Studio v8 para FNF v0.8.6 - v0.8.9+ (V-Slice): 5 dificultades (Easy a Nightmare), charting IA v8 con memoria de motivos, batallas 1v1, subtítulos exactos, TV-Head, Editor Pro 8 carriles y Playlists tipo Spotify.",
            "author": "FNF MiMusica Studio",
            "homepage": "https://github.com/Leonardo251207/fnf-mimusica",
            "contributors": [{"name": "FNF MiMusica Studio", "role": "Auto-Charter AI"}],
            "api_version": (api_version or "0.8.0"),
            "mod_version": "8.0.0",
            "license": "MIT",
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)
    elif api_version:
        try:
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            meta["api_version"] = api_version
            meta["mod_version"] = "8.0.0"
            with open(meta_path, "w", encoding="utf-8") as f:
                json.dump(meta, f, indent=2, ensure_ascii=False)
        except Exception:
            pass


def register_song_in_level(song_id: str):
    ensure_polymod_meta()
    level_path = os.path.join(MOD_DIR, "data", "levels", "mimusica.json")
    if os.path.exists(level_path):
        level = json.load(open(level_path, "r", encoding="utf-8"))
    else:
        os.makedirs(os.path.dirname(level_path), exist_ok=True)
        level = {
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

    songs = level.get("songs", [])
    if song_id not in songs:
        songs.append(song_id)
        level["songs"] = songs
        with open(level_path, "w", encoding="utf-8") as f:
            json.dump(level, f, indent=2, ensure_ascii=False)


def _compute_best_preview_window(sections: list, dur_s: float) -> tuple:
    """
    Pick the loudest, most recognizable 20-second chorus/vocal window for Freeplay preview
    (NEVER quiet 0-15s silence/intro!). Returns `(preview_start_ms, preview_end_ms)`.
    """
    dur = max(15.0, float(dur_s or 120.0))
    win_s = min(20.0, max(12.0, dur * 0.25))

    best_t0 = None
    best_score = -1.0
    for s in (sections or []):
        st = s.get("type", "silence")
        if st in ("silence",):
            continue
        t0 = float(s.get("t0", 0.0))
        t1 = float(s.get("t1", t0))
        sdur = t1 - t0
        if sdur < 3.5 or t0 > dur - 12.0:
            continue
        inten = int(s.get("intensity", 1))
        rel_pos = t0 / dur
        # Strongly favor high-intensity vocal/duet choruses in the 14%..68% sweet spot of the song
        score = inten * 3.0 + min(sdur, 18.0) * 0.15
        if st == "duet":
            score += 4.5
        elif st in ("opp", "bf"):
            score += 3.2
        elif st == "melody":
            score += 2.8
        elif st in ("disco", "strobe"):
            score += 1.0
        if 0.14 <= rel_pos <= 0.68:
            score += 3.5
        elif rel_pos < 0.08:
            score -= 2.5
        if score > best_score:
            best_score = score
            best_t0 = t0

    if best_t0 is None:
        best_t0 = max(0.0, min(dur - win_s, dur * 0.25))
    start_s = max(0.0, min(max(0.0, dur - win_s), best_t0))
    end_s = min(dur, start_s + win_s)
    return int(round(start_s * 1000.0)), int(round(end_s * 1000.0))


def _estimate_ratings(notes_map: dict, dur_s: float) -> dict:
    """Estimate authentic FNF Freeplay star ratings (1..15) per difficulty from player note density."""
    span = max(25.0, float(dur_s or 120.0))
    def score(diff, lo, hi, bias):
        arr = notes_map.get(diff) or []
        bf_cnt = sum(1 for n in arr if int(n.get("d", 0)) < 4)
        nps = bf_cnt / span
        return int(max(lo, min(hi, round(bias + nps * 1.45))))

    r_easy = score("easy", 1, 4, 0.5)
    r_norm = max(r_easy + 1, score("normal", 2, 6, 1.2))
    r_hard = max(r_norm + 1, score("hard", 4, 9, 2.2))
    r_erect = max(r_hard + 2, score("erect", 7, 13, 4.0))
    r_night = max(r_erect + 1, score("nightmare", 9, 15, 5.2))
    return {"easy": r_easy, "normal": r_norm, "hard": r_hard, "erect": r_erect, "nightmare": r_night}


def _boost_events_for_erect(events: list) -> list:
    """Give Erect & Nightmare slightly punchier camera bops while keeping 100% safe V-Slice ease names."""
    out = []
    for ev in (events or []):
        cp = json.loads(json.dumps(ev))
        if cp.get("e") == "SetCameraBop" and isinstance(cp.get("v"), dict):
            cur = float(cp["v"].get("intensity", 1.0))
            cp["v"]["intensity"] = round(min(2.8, cur + 0.25), 2)
        out.append(cp)
    return out


def export_mod_package(
    song_id: str,
    title: str,
    artist: str,
    bpm: float,
    chart_json: dict,
    sections: list,
    settings: dict,
    fast_bursts: list = None,
    synced_lyrics: list = None,
    banner_cfg: dict = None,
    src_audio_path: str = None,
    thumb_url: str = None,
    source_url: str = None,
):
    """
    Write full V-Slice v0.8.6 package for ALL 5 difficulties + v6 Studio upgrades:
    - Clean non-overflowing Freeplay display title + custom per-song Album Cover & Title (no ALBUM PLACEHOLDER!)
    - Dynamic Freeplay theme colors (MiMusicaFreeplayModule.hxc)
    - Exact synced subtitles (lyrics.json) + In-Battle Timer & Progress Bar HUD
    - Real-Time TV-Head Daddy Dearest video sync (when mods/MiMusica/videos/mm-<sid>.mp4 exists)
    """
    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)

    stage_id = cfg.get("stage", "mainStageErect")
    if str(cfg.get("perfMode") or "full").strip().lower() == "lite" and stage_id == "mainStageErect":
        stage_id = "mainStage"
    player_char = str(cfg.get("playerChar") or "bf").strip() or "bf"
    opp_char = str(cfg.get("opponentChar") or "dad").strip() or "dad"
    gf_char = str(cfg.get("gfChar") or "gf").strip() or "gf"
    p_vox, o_vox = resolve_vocal_char_ids(player_char, opp_char)
    song_data_dir = os.path.join(MOD_DIR, "data", "songs", song_id)
    out_song_dir = os.path.join(MOD_DIR, "songs", song_id)
    scripts_dir = os.path.join(MOD_DIR, "scripts", "songs")
    os.makedirs(song_data_dir, exist_ok=True)
    os.makedirs(scripts_dir, exist_ok=True)
    # Guarantee Voices-<player_char>.ogg and Voices-<opp_char>.ogg ALWAYS exist even after a skin change!
    _ensure_character_vocal_files(out_song_dir, p_vox, o_vox, force=False)

    # Keep FNF Freeplay capsule title crisp & non-overflowing while preserving artist credit
    disp_title = str(title or song_id).strip()
    disp_artist = str(artist or "Mi Música").strip() or "Mi Música"
    if len(disp_title) > 26:
        disp_title, clean_a = clean_fnf_display_title(disp_title, disp_artist, max_len=24)
        if disp_artist.lower() in ("mi música", "mi musica") and clean_a:
            disp_artist = clean_a
    erect_base = disp_title if len(disp_title) <= 18 else (disp_title[:18].rsplit(" ", 1)[0] if " " in disp_title[:18] else disp_title[:18]).rstrip(" -")

    notes_all = chart_json.get("notes") or {}
    speeds_all = chart_json.get("scrollSpeed") or DEFAULT_SETTINGS["scrollSpeed"]
    events_base = chart_json.get("events") or []
    has_erect = bool(notes_all.get("erect") is not None and notes_all.get("nightmare") is not None)

    dur_s = max([float(s.get("t1", 0)) for s in (sections or [])], default=120.0)
    ratings = _estimate_ratings(notes_all, dur_s)
    prev_start_ms, prev_end_ms = _compute_best_preview_window(sections, dur_s)

    # Generate custom per-song FNF Album Cover + Animated Title + Dynamic Freeplay Theme
    banner_info = generate_song_album_assets(
        song_id=song_id,
        title=disp_title,
        artist=disp_artist,
        banner_cfg=banner_cfg,
        src_audio_path=src_audio_path,
        thumb_url=thumb_url,
        source_url=source_url,
        preview_start_ms=prev_start_ms,
        preview_end_ms=prev_end_ms,
    )
    album_id = banner_info["albumId"]

    # Export exact synced subtitles JSON (if any lines available)
    lyrics_count = 0
    if synced_lyrics is not None:
        _, lyrics_count = export_synced_lyrics_json(song_id, synced_lyrics, sections)
    else:
        lp = os.path.join(song_data_dir, "lyrics.json")
        if os.path.isfile(lp):
            try:
                lyrics_count = len((json.load(open(lp, "r", encoding="utf-8")) or {}).get("lines") or [])
            except Exception:
                lyrics_count = 0

    video_mp4 = os.path.join(MOD_DIR, "videos", "videos", f"mm-{song_id}.mp4")
    has_video = os.path.isfile(video_mp4) and os.path.getsize(video_mp4) > 1024
    if has_video:
        ensure_tv_bezel_asset()

    # Resolve & generate themed falling confetti/particles sprites!
    req_ptheme = str(cfg.get("particlesTheme") or "auto").strip().lower()
    if req_ptheme == "off" or not bool(cfg.get("particlesEnabled", True)) or str(cfg.get("perfMode") or "full").strip().lower() == "lite":
        resolved_ptheme = "off"
    elif req_ptheme == "auto":
        resolved_ptheme = detect_particle_theme(
            title=disp_title,
            artist=disp_artist,
            lyrics_lines=synced_lyrics,
        )
        ensure_particle_assets(resolved_ptheme)
    else:
        resolved_ptheme = ensure_particle_assets(req_ptheme)

    base_chart = {
        "version": "2.0.0",
        "scrollSpeed": {
            "easy": round(float(speeds_all.get("easy", 1.9)), 2),
            "normal": round(float(speeds_all.get("normal", 2.4)), 2),
            "hard": round(float(speeds_all.get("hard", 3.15)), 2),
        },
        "events": events_base,
        "notes": {
            "easy": notes_all.get("easy") or [],
            "normal": notes_all.get("normal") or [],
            "hard": notes_all.get("hard") or [],
        },
        "generatedBy": "Friday Night Funkin' - v0.8.6",
    }

    metadata = {
        "version": "2.2.4",
        "songName": disp_title,
        "artist": disp_artist,
        "charter": "FNF MiMusica Studio v6",
        "divisions": 96,
        "looped": False,
        "offsets": {"instrumental": 0, "altInstrumentals": {}, "vocals": {}, "altVocals": {}},
        "playData": {
            "songVariations": ["erect"] if has_erect else [],
            "difficulties": ["easy", "normal", "hard"],
            "characters": {
                "player": player_char,
                "girlfriend": gf_char,
                "opponent": opp_char,
                "instrumental": "",
                "altInstrumentals": [],
                "opponentVocals": [o_vox],
                "playerVocals": [p_vox],
            },
            "stage": stage_id,
            "noteStyle": "funkin",
            "album": album_id,
            "ratings": {
                "easy": ratings["easy"],
                "normal": ratings["normal"],
                "hard": ratings["hard"],
            },
            "previewStart": prev_start_ms,
            "previewEnd": prev_end_ms,
        },
        "generatedBy": "Friday Night Funkin' - v0.8.6",
        "timeFormat": "ms",
        "timeChanges": [
            {"t": 0, "b": 0, "bpm": float(bpm), "n": 4, "d": 4, "bt": [4, 4, 4, 4]}
        ],
    }

    meta_path = os.path.join(song_data_dir, f"{song_id}-metadata.json")
    chart_path = os.path.join(song_data_dir, f"{song_id}-chart.json")
    hxc_path = os.path.join(scripts_dir, f"{song_id}.hxc")

    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2, ensure_ascii=False)
    with open(chart_path, "w", encoding="utf-8") as f:
        json.dump(base_chart, f, indent=2)

    erect_meta_path = None
    erect_chart_path = None
    if has_erect:
        erect_metadata = {
            "version": "2.2.4",
            "songName": f"{erect_base} Erect",
            "artist": disp_artist,
            "charter": "FNF MiMusica Studio v6",
            "divisions": 96,
            "looped": False,
            "offsets": {"instrumental": 0, "altInstrumentals": {}, "vocals": {}, "altVocals": {}},
            "playData": {
                "difficulties": ["erect", "nightmare"],
                "characters": {
                    "player": player_char,
                    "girlfriend": gf_char,
                    "opponent": opp_char,
                    "instrumental": "",
                    "altInstrumentals": [],
                    "opponentVocals": [o_vox],
                    "playerVocals": [p_vox],
                },
                "stage": stage_id,
                "noteStyle": "funkin",
                "album": album_id,
                "ratings": {
                    "erect": ratings["erect"],
                    "nightmare": ratings["nightmare"],
                },
                "previewStart": prev_start_ms,
                "previewEnd": prev_end_ms,
            },
            "generatedBy": "Friday Night Funkin' - v0.8.6",
            "timeFormat": "ms",
            "timeChanges": [
                {"t": 0, "b": 0, "bpm": float(bpm), "n": 4, "d": 4, "bt": [4, 4, 4, 4]}
            ],
        }
        erect_chart = {
            "version": "2.0.0",
            "scrollSpeed": {
                "erect": round(float(speeds_all.get("erect", 3.45)), 2),
                "nightmare": round(float(speeds_all.get("nightmare", 3.75)), 2),
            },
            "events": _boost_events_for_erect(events_base),
            "notes": {
                "erect": notes_all.get("erect") or [],
                "nightmare": notes_all.get("nightmare") or [],
            },
            "generatedBy": "Friday Night Funkin' - v0.8.6",
        }
        erect_meta_path = os.path.join(song_data_dir, f"{song_id}-metadata-erect.json")
        erect_chart_path = os.path.join(song_data_dir, f"{song_id}-chart-erect.json")
        with open(erect_meta_path, "w", encoding="utf-8") as f:
            json.dump(erect_metadata, f, indent=2, ensure_ascii=False)
        with open(erect_chart_path, "w", encoding="utf-8") as f:
            json.dump(erect_chart, f, indent=2)
        _sync_erect_audio_copies(out_song_dir, force=False, vocal_ids=(p_vox, o_vox))

    hxc_code = generate_song_hxc(
        song_id,
        bpm,
        sections,
        cfg,
        fast_bursts=fast_bursts,
        accent_hex=banner_info["primaryColor"],
        has_video=has_video,
        has_lyrics=(lyrics_count > 0),
        dur_ms=int(round(dur_s * 1000.0)),
        opp_char=opp_char,
        player_char=player_char,
        gf_char=gf_char,
        particle_theme=resolved_ptheme if resolved_ptheme != "off" else "roses",
    )
    if hxc_code.count("{") != hxc_code.count("}"):
        raise RuntimeError("Error interno de llaves desbalanceadas en HScript.")
    with open(hxc_path, "w", encoding="utf-8") as f:
        f.write(hxc_code)

    register_song_in_level(song_id)
    return {
        "metadata": meta_path,
        "chart": chart_path,
        "metadataErect": erect_meta_path,
        "chartErect": erect_chart_path,
        "script": hxc_path,
        "banner": banner_info,
        "hasVideo": has_video,
        "lyricsCount": lyrics_count,
        "particleTheme": resolved_ptheme,
    }
