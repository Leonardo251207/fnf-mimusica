import json
import os
import subprocess
import numpy as np
import soundfile as sf

from .config import SR, MOD_DIR, DEFAULT_SETTINGS, to_haxe_class_name


def export_audio_stems(voc_trimmed: np.ndarray, inst_trimmed: np.ndarray, sections: list, out_song_dir: str, preview_dir: str, progress_cb=None):
    """
    Export exact-duration Vorbis 44.1 kHz stereo stems:
    - Solo BF:   100% Voices-bf, 0% Voices-dad
    - Solo Opp:  100% Voices-dad, 0% Voices-bf
    - True Duet: 68% Voices-bf + 32% Voices-dad (100% unity gain)
    - Disco/Strobe/Silence: non-sung background vocal FX preserved cleanly in Inst.ogg!
    Also writes fast trimmed preview_vocals.ogg & preview_inst.ogg for the Studio player.
    """
    os.makedirs(out_song_dir, exist_ok=True)
    os.makedirs(preview_dir, exist_ok=True)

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

    if progress_cb:
        progress_cb(80, "Codificando pistas OGG para Friday Night Funkin'...")

    tmp_files = []
    try:
        import shutil, tempfile, time
        pairs = [
            ("Inst", inst_final, out_song_dir),
            ("Voices-bf", bf_final, out_song_dir),
            ("Voices-dad", dad_final, out_song_dir),
            ("preview_vocals", np.clip(voc, -0.98, 0.98), preview_dir),
            ("preview_inst", np.clip(inst, -0.98, 0.98), preview_dir),
        ]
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
            # Atomic move with brief retry so OneDrive sync locks never fail export!
            last_err = None
            for attempt in range(5):
                try:
                    shutil.copyfile(tmp_ogg, ogg_p)
                    last_err = None
                    break
                except OSError as exc:
                    last_err = exc
                    time.sleep(0.3 * (attempt + 1))
            if last_err is not None:
                raise last_err
            if progress_cb:
                progress_cb(80 + int((idx + 1) * 3.2), f"Exportando {base}.ogg...")
        shutil.rmtree(tmp_dir, ignore_errors=True)
        _sync_erect_audio_copies(out_song_dir, force=True)
    finally:
        for f in tmp_files:
            if os.path.exists(f):
                try:
                    os.remove(f)
                except OSError:
                    pass


def _copy_with_retry(src: str, dst: str):
    import shutil, time
    last_err = None
    for attempt in range(5):
        try:
            shutil.copyfile(src, dst)
            return
        except OSError as exc:
            last_err = exc
            time.sleep(0.3 * (attempt + 1))
    if last_err is not None:
        raise last_err


def _sync_erect_audio_copies(out_song_dir: str, force: bool = False):
    """
    Ensure V-Slice Erect & Nightmare audio files (Inst-erect.ogg, Voices-bf-erect.ogg, Voices-dad-erect.ogg)
    are present in mods/MiMusica/songs/<sid>/ so Freeplay Erect & Nightmare play cleanly with zero missing assets!
    """
    if not os.path.isdir(out_song_dir):
        return
    for base in ("Inst", "Voices-bf", "Voices-dad"):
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


def generate_song_hxc(song_id: str, bpm: float, sections: list, settings: dict = None, fast_bursts: list = None) -> str:
    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)

    cls_name = to_haxe_class_name(song_id)
    disco_on = bool(cfg.get("discoLights", True))
    cam_on = bool(cfg.get("cameraDynamics", True))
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

    return f"""import flixel.math.FlxMath;
import flixel.tweens.FlxEase;
import flixel.tweens.FlxTween;
import funkin.Conductor;
import funkin.graphics.FunkinSprite;
import funkin.play.PlayState;
import funkin.play.song.Song;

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

  var discoTime:Float = 0;
  var lastBeatIdx:Int = -1;
  var lastHalfBeatIdx:Int = -1;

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
    clearDiscoLights();
  }}

  function onCreate(event:ScriptEvent):Void
  {{
    super.onCreate(event);
    lightsCreated = false;
    stageLightsTinted = false;
    discoWash = null;
    rimTop = null;
    rimBottom = null;
    fgBeamL = null;
    fgBeamR = null;
    beams = [];
    resetCameraDynamics();
  }}

  function onSongRetry(event:ScriptEvent):Void
  {{
    super.onSongRetry(event);
    resetCameraDynamics();
  }}

  public override function onSongEnd(event:CountdownScriptEvent):Void
  {{
    super.onSongEnd(event);
    resetCameraDynamics();
  }}

  function onDestroy(event:ScriptEvent):Void
  {{
    targetOffX = 0;
    targetOffY = 0;
    appliedOffX = 0;
    appliedOffY = 0;
    lightsCreated = false;
    stageLightsTinted = false;
    discoWash = null;
    rimTop = null;
    rimBottom = null;
    fgBeamL = null;
    fgBeamR = null;
    beams = [];
    super.onDestroy(event);
  }}

  function onNoteHit(event:HitNoteScriptEvent):Void
  {{
    super.onNoteHit(event);
    if (!camDynamicsEnabled || event.eventCanceled) return;
    if (PlayState.instance == null || PlayState.instance.cameraFollowPoint == null) return;

    var ms:Float = Conductor.instance != null ? Conductor.instance.songPosition : 0;
    var intensity:Int = getSectionIntensity(ms);

    var moveAmt:Float = 14.0;
    if (intensity == 0) moveAmt = 7.0;
    else if (intensity == 2) moveAmt = 24.0;
    else if (intensity == 3) moveAmt = 34.0;

    var dir:Int = event.note.noteData.getDirection();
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

    ensureDiscoLights();

    var dt:Float = event.elapsed;
    if (shakeCooldown > 0) shakeCooldown -= dt;

    if (Conductor.instance != null && PlayState.instance.camGame != null)
    {{
      var ms:Float = Conductor.instance.songPosition;

      while (nextFlashIdx < flashTimes.length && ms >= flashTimes[nextFlashIdx])
      {{
        if (ms - flashTimes[nextFlashIdx] < 900 && discoEnabled)
        {{
          PlayState.instance.camGame.flash(flashColors[nextFlashIdx], 0.28);
        }}
        nextFlashIdx++;
      }}

      var discoMode:Int = getDiscoMode(ms);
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


def ensure_polymod_meta():
    """Auto-create mods/MiMusica/_polymod_meta.json on fresh installs so FNF v0.8.6 loads the mod immediately!"""
    os.makedirs(MOD_DIR, exist_ok=True)
    meta_path = os.path.join(MOD_DIR, "_polymod_meta.json")
    if not os.path.exists(meta_path):
        meta = {
            "title": "Mi Musica Mod Pack",
            "description": "Mod generado con FNF MiMusica Studio v5 para FNF v0.8.6 (V-Slice): 5 dificultades oficiales (Easy a Nightmare), voces separadas, duetos, camara dinamica y luces disco.",
            "author": "FNF MiMusica Studio",
            "homepage": "https://github.com/Leonardo251207/fnf-mimusica",
            "contributors": [{"name": "FNF MiMusica Studio", "role": "Auto-Charter AI"}],
            "api_version": "0.8.0",
            "mod_version": "5.0.0",
            "license": "MIT",
        }
        with open(meta_path, "w", encoding="utf-8") as f:
            json.dump(meta, f, indent=2, ensure_ascii=False)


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


def export_mod_package(song_id: str, title: str, artist: str, bpm: float, chart_json: dict, sections: list, settings: dict, fast_bursts: list = None):
    """
    Write full V-Slice v0.8.6 package for ALL 5 difficulties:
    - <sid>-metadata.json + <sid>-chart.json (easy, normal, hard) with songVariations: ["erect"]
    - <sid>-metadata-erect.json + <sid>-chart-erect.json (erect, nightmare)
    - Ensure -erect.ogg audio files exist alongside base OGGs
    - Dynamic HScript (.hxc) + register song in mods/MiMusica/data/levels/mimusica.json
    """
    cfg = dict(DEFAULT_SETTINGS)
    if settings:
        cfg.update(settings)

    stage_id = cfg.get("stage", "mainStageErect")
    song_data_dir = os.path.join(MOD_DIR, "data", "songs", song_id)
    out_song_dir = os.path.join(MOD_DIR, "songs", song_id)
    scripts_dir = os.path.join(MOD_DIR, "scripts", "songs")
    os.makedirs(song_data_dir, exist_ok=True)
    os.makedirs(scripts_dir, exist_ok=True)

    notes_all = chart_json.get("notes") or {}
    speeds_all = chart_json.get("scrollSpeed") or DEFAULT_SETTINGS["scrollSpeed"]
    events_base = chart_json.get("events") or []
    has_erect = bool(notes_all.get("erect") is not None and notes_all.get("nightmare") is not None)

    dur_s = max([float(s.get("t1", 0)) for s in (sections or [])], default=120.0)
    ratings = _estimate_ratings(notes_all, dur_s)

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
        "generatedBy": "Friday Night Funkin' - v0.8.5",
    }

    metadata = {
        "version": "2.2.4",
        "songName": title,
        "artist": artist or "Mi Música",
        "charter": "FNF MiMusica Studio",
        "divisions": 96,
        "looped": False,
        "offsets": {"instrumental": 0, "altInstrumentals": {}, "vocals": {}, "altVocals": {}},
        "playData": {
            "songVariations": ["erect"] if has_erect else [],
            "difficulties": ["easy", "normal", "hard"],
            "characters": {
                "player": "bf",
                "girlfriend": "gf",
                "opponent": "dad",
                "instrumental": "",
                "altInstrumentals": [],
                "opponentVocals": ["dad"],
                "playerVocals": ["bf"],
            },
            "stage": stage_id,
            "noteStyle": "funkin",
            "ratings": {
                "easy": ratings["easy"],
                "normal": ratings["normal"],
                "hard": ratings["hard"],
            },
            "previewStart": 0,
            "previewEnd": 15000,
        },
        "generatedBy": "Friday Night Funkin' - v0.8.5",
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
            "songName": f"{title} Erect",
            "artist": artist or "Mi Música",
            "charter": "FNF MiMusica Studio",
            "divisions": 96,
            "looped": False,
            "offsets": {"instrumental": 0, "altInstrumentals": {}, "vocals": {}, "altVocals": {}},
            "playData": {
                "difficulties": ["erect", "nightmare"],
                "characters": {
                    "player": "bf",
                    "girlfriend": "gf",
                    "opponent": "dad",
                    "instrumental": "erect",
                    "altInstrumentals": [],
                    "opponentVocals": ["dad"],
                    "playerVocals": ["bf"],
                },
                "stage": stage_id,
                "noteStyle": "funkin",
                "ratings": {
                    "erect": ratings["erect"],
                    "nightmare": ratings["nightmare"],
                },
                "previewStart": 0,
                "previewEnd": 15000,
            },
            "generatedBy": "Friday Night Funkin' - v0.8.5",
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
            "generatedBy": "Friday Night Funkin' - v0.8.5",
        }
        erect_meta_path = os.path.join(song_data_dir, f"{song_id}-metadata-erect.json")
        erect_chart_path = os.path.join(song_data_dir, f"{song_id}-chart-erect.json")
        with open(erect_meta_path, "w", encoding="utf-8") as f:
            json.dump(erect_metadata, f, indent=2, ensure_ascii=False)
        with open(erect_chart_path, "w", encoding="utf-8") as f:
            json.dump(erect_chart, f, indent=2)
        _sync_erect_audio_copies(out_song_dir, force=False)

    hxc_code = generate_song_hxc(song_id, bpm, sections, cfg, fast_bursts=fast_bursts)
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
    }
