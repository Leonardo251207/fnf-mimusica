(() => {
  const ALL_DIFFS = ["easy", "normal", "hard", "erect", "nightmare"];
  const DIFF_LABELS = {
    easy: "EASY",
    normal: "NORMAL",
    hard: "HARD",
    erect: "ERECT",
    nightmare: "NIGHTMARE",
  };
  const DEFAULT_SPEEDS = { easy: 1.9, normal: 2.4, hard: 3.15, erect: 3.45, nightmare: 3.75 };

  const SEC_META = {
    opp:     { label: "RIVAL",      color: "#ff5470", bg: "rgba(255, 84, 112, 0.24)" },
    bf:      { label: "BOYFRIEND",  color: "#00f0ff", bg: "rgba(0, 240, 255, 0.20)" },
    duet:    { label: "DUETO (2)",  color: "#ff2e93", bg: "rgba(255, 46, 147, 0.26)" },
    melody:  { label: "MELODÍA",    color: "#12fa05", bg: "rgba(18, 250, 5, 0.20)" },
    disco:   { label: "DROP DISCO", color: "#a855f7", bg: "rgba(168, 85, 247, 0.28)" },
    strobe:  { label: "ESTROBO",    color: "#f9cf51", bg: "rgba(249, 207, 81, 0.26)" },
    silence: { label: "SILENCIO",   color: "#64748b", bg: "rgba(100, 116, 139, 0.16)" },
  };

  // Authentic FNF 4-Arrow Colors: Left (Magenta), Down (Cyan), Up (Lime), Right (Red)
  const LANE_COLORS = ["#ff2e93", "#00f0ff", "#12fa05", "#f9393f"];
  const LANE_ANGLES = [Math.PI, Math.PI / 2, -Math.PI / 2, 0]; // L, D, U, R
  const LANE_LABELS = [
    { d: 3, text: "BF →", col: "#f9393f" },
    { d: 2, text: "BF ↑", col: "#12fa05" },
    { d: 1, text: "BF ↓", col: "#00f0ff" },
    { d: 0, text: "BF ←", col: "#ff2e93" },
    { d: 7, text: "OP →", col: "#f9393f" },
    { d: 6, text: "OP ↑", col: "#12fa05" },
    { d: 5, text: "OP ↓", col: "#00f0ff" },
    { d: 4, text: "OP ←", col: "#ff2e93" },
  ];

  const state = {
    stages: [],
    characters: { players: [], opponents: [], girlfriends: [] },
    customCharacters: [],
    chromatics: [],
    charPreviewVer: Date.now(),
    csRole: "player",
    csMode: "template",
    csImgB64: null,
    csXmlB64: null,
    csIconB64: null,
    particleThemes: [],
    miMusica: [],
    modSongs: [],
    playlists: [],
    workspaceView: "studio", // studio | chart | playlists
    sidebarTab: "mod",     // mod | files
    sidebarQuery: "",
    settingsTab: "ai",     // ai | director | fx
    project: null,
    diff: "hard",
    activeTab: "sections", // sections | notes
    noteTool: "brush",     // brush | erase | range
    selectedSecIdx: 0,
    zoom: 1,
    noteSnap: 16,          // 16 | 8 | 4 | 12 | 0
    mixMode: "full",
    hitsoundMode: "all",
    playbackRate: 1.0,
    pendingImportFile: null,
    pendingBatchFiles: [],
    pendingImportMode: "file", // file | url | modder
    batchQueue: [],
    batchSettings: null,
    batchTotal: 0,
    batchIndex: 0,
    modderToken: "",
    modderStems: { inst: null, bf: null, opp: null },
    skinGalleryRole: "players",
    perfMode: "full",
    androidSelectedIds: null,
    psychSelectedIds: null,
    activeJobId: null,
    jobStartMs: 0,
    jobTimer: null,
    jobHideTimer: null,
    jobTitleText: "",
    // Web Audio engine (sample-exact sync)
    audioCtx: null,
    vocBuf: null,
    instBuf: null,
    vocSrc: null,
    instSrc: null,
    vocGain: null,
    instGain: null,
    isPlaying: false,
    playOffset: 0,
    playStartCtxTime: 0,
    lastScheduledMs: -1,
    receptorFlash: new Float32Array(8),
    // Live Real-Time DFJK Recording state
    liveRec: false,
    recTarget: "bf",       // bf | opp | duet
    recReplace: false,
    recActiveKeys: {},     // key -> { note, oppNote, startSec }
    // Drag & Editor state
    dragScrub: false,
    dragDividerIdx: -1,
    dragNote: null,        // { note, mode: 'move'|'hold' }
    dragErase: false,
    dragRange: null,       // { startSec, endSec }
    selectedRange: null,   // { t0, t1 }
    undoStack: [],
    redoStack: [],
    customDirty: false,
    tapTimes: [],
  };

  const $ = (id) => document.getElementById(id);

  function showToast(msg, isError = false, durationMs = null) {
    const el = $("toast");
    el.textContent = msg;
    el.className = "toast" + (isError ? " error" : "");
    clearTimeout(showToast._t);
    const ms = durationMs || (isError && String(msg || "").length > 110 ? 9500 : 4200);
    showToast._t = setTimeout(() => el.classList.add("hidden"), ms);
  }

  function fmtTime(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const rem = s - m * 60;
    return `${m}:${rem < 10 ? "0" : ""}${rem.toFixed(2)}`;
  }

  function fmtShort(sec) {
    const s = Math.max(0, Number(sec) || 0);
    const m = Math.floor(s / 60);
    const r = Math.floor(s % 60);
    return `${m}:${r < 10 ? "0" : ""}${r}`;
  }

  function escapeHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  // =========================================================================
  // WEB AUDIO ENGINE (Sample-exact dual-stem playback + zero-latency hitsounds)
  // =========================================================================
  function ensureAudioCtx() {
    if (!state.audioCtx) {
      const AC = window.AudioContext || window.webkitAudioContext;
      state.audioCtx = new AC();
      state.vocGain = state.audioCtx.createGain();
      state.instGain = state.audioCtx.createGain();
      state.vocGain.connect(state.audioCtx.destination);
      state.instGain.connect(state.audioCtx.destination);
      applyMixGains();
    }
    if (state.audioCtx.state === "suspended") state.audioCtx.resume();
  }

  function applyMixGains() {
    if (!state.vocGain || !state.instGain) return;
    const v = state.mixMode === "inst" ? 0.0 : 1.0;
    const i = state.mixMode === "vocals" ? 0.0 : 1.0;
    state.vocGain.gain.setValueAtTime(v, state.audioCtx.currentTime);
    state.instGain.gain.setValueAtTime(i, state.audioCtx.currentTime);
  }

  async function loadProjectAudio(songId) {
    stopAudio(false);
    state.vocBuf = null;
    state.instBuf = null;
    $("audioLoadingOverlay").classList.remove("hidden");
    try {
      ensureAudioCtx();
      const bust = `?v=${Date.now()}`;
      const [rVoc, rInst] = await Promise.all([
        fetch(`/api/audio/${encodeURIComponent(songId)}/vocals${bust}`),
        fetch(`/api/audio/${encodeURIComponent(songId)}/inst${bust}`),
      ]);
      if (!rVoc.ok || !rInst.ok) throw new Error("No se pudieron cargar las pistas OGG de vista previa.");
      const [abVoc, abInst] = await Promise.all([rVoc.arrayBuffer(), rInst.arrayBuffer()]);
      const [bVoc, bInst] = await Promise.all([
        state.audioCtx.decodeAudioData(abVoc),
        state.audioCtx.decodeAudioData(abInst),
      ]);
      state.vocBuf = bVoc;
      state.instBuf = bInst;
    } catch (err) {
      showToast(err.message, true);
    } finally {
      $("audioLoadingOverlay").classList.add("hidden");
    }
  }

  function getCurrentTime() {
    if (!state.project) return 0;
    const dur = state.project.duration || 1;
    if (!state.isPlaying || !state.audioCtx) return Math.max(0, Math.min(dur, state.playOffset));
    const t = state.playOffset + (state.audioCtx.currentTime - state.playStartCtxTime) * state.playbackRate;
    if (t >= dur) {
      stopAudio(true);
      return dur;
    }
    return Math.max(0, t);
  }

  function stopAudio(resetBtn = true) {
    if (state.isPlaying && state.audioCtx) {
      state.playOffset = Math.max(0, state.playOffset + (state.audioCtx.currentTime - state.playStartCtxTime) * state.playbackRate);
    }
    try { if (state.vocSrc) state.vocSrc.stop(); } catch (_) {}
    try { if (state.instSrc) state.instSrc.stop(); } catch (_) {}
    state.vocSrc = null;
    state.instSrc = null;
    state.isPlaying = false;
    state.lastScheduledMs = -1;
    if (resetBtn) updatePlayBtn();
  }

  function startAudio(offsetSec = null) {
    if (!state.project || !state.vocBuf || !state.instBuf) return;
    ensureAudioCtx();
    stopAudio(false);
    const dur = Math.min(state.vocBuf.duration, state.instBuf.duration);
    let off = offsetSec !== null ? offsetSec : state.playOffset;
    if (off >= dur - 0.08) off = 0;
    off = Math.max(0, Math.min(dur - 0.05, off));

    const vs = state.audioCtx.createBufferSource();
    const is = state.audioCtx.createBufferSource();
    vs.buffer = state.vocBuf;
    is.buffer = state.instBuf;
    vs.playbackRate.value = state.playbackRate;
    is.playbackRate.value = state.playbackRate;
    vs.connect(state.vocGain);
    is.connect(state.instGain);

    const startAt = state.audioCtx.currentTime + 0.02;
    vs.start(startAt, off);
    is.start(startAt, off);

    state.vocSrc = vs;
    state.instSrc = is;
    state.playOffset = off;
    state.playStartCtxTime = startAt;
    state.isPlaying = true;
    state.lastScheduledMs = off * 1000.0 - 1;
    applyMixGains();
    updatePlayBtn();
  }

  function seekTo(sec) {
    if (!state.project) return;
    const clamped = Math.max(0, Math.min(state.project.duration || 0, sec));
    if (state.isPlaying) startAudio(clamped);
    else state.playOffset = clamped;
    syncSelectionToTime(clamped);
  }

  function updatePlayBtn() {
    const b = $("btnPlay");
    if (b) {
      if (state.isPlaying) {
        b.textContent = "⏸ Pausar";
        b.classList.add("playing");
      } else {
        b.textContent = "▶ Reproducir";
        b.classList.remove("playing");
      }
    }
    const cb = $("ceBtnPlay");
    if (cb) {
      cb.textContent = state.isPlaying ? "⏸ Pausar" : "▶ Play";
      cb.classList.toggle("playing", state.isPlaying);
    }
    const cbp = $("ceBtnPrevPlay");
    if (cbp) {
      cbp.textContent = state.isPlaying ? "⏸ Pausar" : "▶ Probar aquí";
      cbp.classList.toggle("playing", state.isPlaying);
    }
  }

  function playHitsound(atCtxTime, isBf, isDuet) {
    if (!state.audioCtx) return;
    const ctx = state.audioCtx;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = isDuet ? "triangle" : "sine";
    osc.frequency.setValueAtTime(isDuet ? 1550 : (isBf ? 1950 : 920), atCtxTime);
    osc.frequency.exponentialRampToValueAtTime(isBf ? 720 : 380, atCtxTime + 0.018);

    gain.gain.setValueAtTime(0.001, atCtxTime);
    gain.gain.linearRampToValueAtTime(isDuet ? 0.24 : 0.20, atCtxTime + 0.002);
    gain.gain.exponentialRampToValueAtTime(0.0008, atCtxTime + 0.022);

    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(atCtxTime);
    osc.stop(atCtxTime + 0.026);
  }

  function getActiveNotes(diff = state.diff) {
    const notesObj = state.project && state.project.chart && state.project.chart.notes;
    if (!notesObj) return [];
    return notesObj[diff] || [];
  }

  function scheduleUpcomingHitsounds(curSec) {
    if (!state.isPlaying || !state.project || !state.project.chart) return;
    const notes = getActiveNotes();
    const curMs = curSec * 1000.0;
    const lookAheadMs = 55 * state.playbackRate;
    const winStart = Math.max(state.lastScheduledMs, curMs - 10);
    const winEnd = curMs + lookAheadMs;

    const grouped = new Map();
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      if (n.t <= winStart) continue;
      if (n.t > winEnd) break;
      const k = Math.round(n.t);
      let g = grouped.get(k);
      if (!g) {
        g = { t: n.t, hasBf: false, hasOpp: false };
        grouped.set(k, g);
      }
      if (n.d < 4) g.hasBf = true;
      else g.hasOpp = true;
    }

    for (const g of grouped.values()) {
      const dtSec = (g.t / 1000.0 - curSec) / state.playbackRate;
      const fireAt = Math.max(state.audioCtx.currentTime, state.audioCtx.currentTime + dtSec);
      const isDuet = g.hasBf && g.hasOpp;
      if (state.hitsoundMode === "all") playHitsound(fireAt, g.hasBf, isDuet);
      else if (state.hitsoundMode === "bf" && g.hasBf) playHitsound(fireAt, true, false);
      else if (state.hitsoundMode === "opp" && g.hasOpp) playHitsound(fireAt, false, false);
    }
    state.lastScheduledMs = winEnd;
  }

  // =========================================================================
  // LIVE KARAOKE LYRICS BAR (Prefers Exact Synced Lyrics -> Whisper Fallback)
  // =========================================================================
  function updateLiveLyrics(curSec) {
    const bar = $("lyricBar");
    const synced = (state.project && state.project.syncedLyrics) || [];
    if (synced.length) {
      let cur = null;
      for (let i = 0; i < synced.length; i++) {
        if (curSec >= synced[i].t0 - 0.06 && curSec <= synced[i].t1 + 0.12) {
          cur = synced[i];
          break;
        }
      }
      if (!cur) {
        bar.classList.add("hidden");
        return;
      }
      bar.innerHTML = `<span class="w-active">${escapeHtml(cur.text || cur.txt || "")}</span>`;
      bar.classList.remove("hidden");
      return;
    }

    const lyrics = (state.project && state.project.lyrics) || [];
    if (!lyrics.length) {
      bar.classList.add("hidden");
      return;
    }
    let activeIdx = -1;
    for (let i = 0; i < lyrics.length; i++) {
      if (curSec >= lyrics[i].t - 0.08 && curSec <= lyrics[i].t1 + 0.15) {
        activeIdx = i;
        break;
      }
    }
    if (activeIdx === -1) {
      for (let i = 0; i < lyrics.length; i++) {
        if (lyrics[i].t > curSec && lyrics[i].t - curSec <= 1.2) {
          activeIdx = i;
          break;
        }
      }
    }
    if (activeIdx === -1) {
      bar.classList.add("hidden");
      return;
    }
    const lo = Math.max(0, activeIdx - 3);
    const hi = Math.min(lyrics.length - 1, activeIdx + 4);
    let html = "";
    for (let i = lo; i <= hi; i++) {
      const cls = i === activeIdx ? "w-active" : "w-dim";
      html += `<span class="${cls}">${escapeHtml(lyrics[i].w)}</span> `;
    }
    bar.innerHTML = html;
    bar.classList.remove("hidden");
  }

  // =========================================================================
  // INTERACTIVE SECTION-COLORED SCRUBBER BAR
  // =========================================================================
  function renderScrubber(curSec) {
    if (!state.project) return;
    const canvas = $("scrubberCanvas");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 720;
    const h = 22;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#090816";
    ctx.fillRect(0, 0, w, h);

    const dur = Math.max(0.1, state.project.duration || 1);
    const secs = state.project.sections || [];
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      const m = SEC_META[s.type] || SEC_META.silence;
      const x0 = (s.t0 / dur) * w;
      const bw = Math.max(1.5, ((s.t1 - s.t0) / dur) * w);
      ctx.fillStyle = m.color;
      ctx.globalAlpha = s.type === "silence" ? 0.25 : 0.42;
      ctx.fillRect(x0, 5, bw - 0.5, h - 10);
    }
    ctx.globalAlpha = 1.0;

    // Fast-burst gold markers on scrubber
    const bursts = state.project.fastBursts || [];
    ctx.fillStyle = "#f9cf51";
    for (let i = 0; i < bursts.length; i++) {
      const bx0 = (bursts[i].t0 / dur) * w;
      const bw = Math.max(3, ((bursts[i].t1 - bursts[i].t0) / dur) * w);
      ctx.fillRect(bx0, 1, bw, 3);
    }

    // Played fill
    const px = Math.max(0, Math.min(w, (curSec / dur) * w));
    ctx.fillStyle = "rgba(255, 255, 255, 0.14)";
    ctx.fillRect(0, 5, px, h - 10);

    // Playhead handle
    ctx.fillStyle = "#f9cf51";
    ctx.fillRect(px - 2, 0, 4, h);
    ctx.strokeStyle = "#000";
    ctx.lineWidth = 1;
    ctx.strokeRect(px - 2, 0, 4, h);

    ctx.restore();
  }

  // =========================================================================
  // LIVE 60 FPS FNF NOTE HIGHWAY CANVAS
  // =========================================================================
  function drawArrow(ctx, x, y, size, laneIdx, fill, stroke, alpha = 1.0) {
    ctx.save();
    ctx.translate(x, y);
    ctx.rotate(LANE_ANGLES[laneIdx]);
    ctx.globalAlpha = alpha;
    const r = size * 0.48;
    ctx.beginPath();
    ctx.moveTo(r, 0);
    ctx.lineTo(-r * 0.14, -r * 0.94);
    ctx.lineTo(-r * 0.14, -r * 0.37);
    ctx.lineTo(-r * 0.96, -r * 0.37);
    ctx.lineTo(-r * 0.96, r * 0.37);
    ctx.lineTo(-r * 0.14, r * 0.37);
    ctx.lineTo(-r * 0.14, r * 0.94);
    ctx.closePath();
    ctx.fillStyle = fill;
    ctx.fill();
    ctx.lineWidth = 2.4;
    ctx.strokeStyle = stroke;
    ctx.lineJoin = "round";
    ctx.stroke();
    ctx.restore();
  }

  function findSectionAt(tSec) {
    if (!state.project || !state.project.sections) return null;
    const secs = state.project.sections;
    for (let i = 0; i < secs.length; i++) {
      if (tSec >= secs[i].t0 && tSec <= secs[i].t1) return { sec: secs[i], idx: i };
    }
    return secs.length ? { sec: secs[secs.length - 1], idx: secs.length - 1 } : null;
  }

  function isInFastBurst(tSec) {
    const bursts = (state.project && state.project.fastBursts) || [];
    for (let i = 0; i < bursts.length; i++) {
      if (tSec >= bursts[i].t0 && tSec <= bursts[i].t1) return true;
    }
    return false;
  }

  function renderHighway(curSec) {
    const canvas = $("highwayCanvas");
    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 760;
    const h = canvas.clientHeight || 292;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    // Stage background (tinted subtly for Erect & Nightmare!)
    const bgGrad = ctx.createLinearGradient(0, 0, 0, h);
    if (state.diff === "nightmare") {
      bgGrad.addColorStop(0, "#14071d");
      bgGrad.addColorStop(1, "#090410");
    } else if (state.diff === "erect") {
      bgGrad.addColorStop(0, "#150820");
      bgGrad.addColorStop(1, "#080714");
    } else {
      bgGrad.addColorStop(0, "#0d0c1f");
      bgGrad.addColorStop(1, "#070611");
    }
    ctx.fillStyle = bgGrad;
    ctx.fillRect(0, 0, w, h);

    const hit = findSectionAt(curSec);
    const secType = hit ? hit.sec.type : "silence";
    const bpm = (state.project && state.project.bpm) || 120;
    const discoEnabled = state.project && state.project.settings ? state.project.settings.discoLights !== false : true;
    const fastNow = isInFastBurst(curSec);

    // Subtle arcade lane backing strips (shifts smoothly down when live ● REC HUD is open!)
    const recOff = state.liveRec ? 30 : 0;
    const receptorY = 60 + recOff;
    const laneStep = Math.min(54, (w * 0.41) / 4);
    const arrowSz = Math.min(40, laneStep * 0.78);
    const laneX = (d) => (d >= 4 ? w * 0.25 : w * 0.75) + ((d % 4) - 1.5) * laneStep;

    for (let side = 0; side < 2; side++) {
      const cx = side === 0 ? w * 0.25 : w * 0.75;
      const stripW = laneStep * 4.25;
      ctx.fillStyle = "rgba(255, 255, 255, 0.025)";
      ctx.fillRect(cx - stripW / 2, 26 + recOff, stripW, h - (26 + recOff));
      ctx.strokeStyle = "rgba(255, 255, 255, 0.06)";
      ctx.lineWidth = 1;
      ctx.strokeRect(cx - stripW / 2, 26 + recOff, stripW, h - (26 + recOff));
    }

    // Disco / Strobe / Fast-burst stage lighting
    if (discoEnabled && (secType === "disco" || secType === "strobe" || secType === "duet" || secType === "melody" || fastNow)) {
      const beatLen = 60 / bpm;
      const period = secType === "strobe" ? beatLen * 0.5 : beatLen;
      const beatIdx = Math.floor(curSec / period);
      const frac = (curSec % period) / period;
      const decay = Math.pow(1 - frac, 2.0);
      const palette = ["#ff2e93", "#00f0ff", "#a855f7", "#f9393f", "#12fa05", "#f9cf51"];
      const c1 = palette[Math.abs(beatIdx) % palette.length];
      const c2 = palette[(Math.abs(beatIdx) + 2) % palette.length];
      const strength = secType === "strobe" ? 0.52 : (secType === "disco" ? 0.38 : (fastNow ? 0.20 : 0.14));

      for (let b = 0; b < 4; b++) {
        ctx.save();
        const bx = (w / 5) * (b + 1);
        ctx.translate(bx, h * 0.5);
        const angle = Math.sin(curSec * (secType === "strobe" ? 5.5 : 2.8) + b * 1.3) * 0.42;
        ctx.rotate(angle);
        ctx.globalCompositeOperation = "lighter";
        ctx.globalAlpha = decay * strength * ((b + beatIdx) % 2 === 0 ? 1.0 : 0.45);
        ctx.fillStyle = b % 2 === 0 ? c1 : c2;
        ctx.fillRect(-26, -h, 52, h * 2);
        ctx.restore();
      }
      ctx.save();
      ctx.globalCompositeOperation = "lighter";
      ctx.globalAlpha = decay * strength * 0.7;
      ctx.fillStyle = c1;
      ctx.fillRect(0, 0, w, 8);
      ctx.fillStyle = c2;
      ctx.fillRect(0, h - 8, w, 8);
      ctx.restore();
    }

    // Center divider
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.stroke();

    // Side labels (RIVAL vs BOYFRIEND)
    ctx.font = "700 11.5px Fredoka, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = (secType === "opp" || secType === "duet") ? "#ff6b8b" : "rgba(152,160,199,0.52)";
    ctx.fillText("RIVAL (DAD)", w * 0.25, 19 + recOff);
    ctx.fillStyle = (secType === "bf" || secType === "duet" || secType === "melody") ? "#00f0ff" : "rgba(152,160,199,0.52)";
    ctx.fillText("TÚ (BOYFRIEND)", w * 0.75, 19 + recOff);

    for (let d = 0; d < 8; d++) state.receptorFlash[d] = Math.max(0, state.receptorFlash[d] - 0.11);

    const notes = getActiveNotes();
    const scrollSpd = (state.project && state.project.chart && state.project.chart.scrollSpeed && state.project.chart.scrollSpeed[state.diff]) || DEFAULT_SPEEDS[state.diff] || 2.4;
    const pxPerMs = 0.21 * scrollSpd;
    const curMs = curSec * 1000.0;
    const visAheadMs = (h - receptorY + 80) / pxPerMs;

    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const dt = n.t - curMs;
      if (dt < -40) continue;
      if (dt > 24) break;
      if (state.isPlaying && dt <= 16 && dt >= -28) state.receptorFlash[n.d] = 1.0;
    }

    // Receptors
    for (let d = 0; d < 8; d++) {
      const x = laneX(d);
      const fl = state.receptorFlash[d];
      const c = LANE_COLORS[d % 4];
      if (fl > 0.05) {
        ctx.save();
        ctx.globalAlpha = fl * 0.50;
        ctx.fillStyle = c;
        ctx.beginPath();
        ctx.arc(x, receptorY, arrowSz * 0.75, 0, Math.PI * 2);
        ctx.fill();
        ctx.restore();
      }
      drawArrow(
        ctx, x, receptorY,
        arrowSz * (1 + fl * 0.14),
        d % 4,
        fl > 0.15 ? c : "rgba(28, 28, 56, 0.92)",
        fl > 0.15 ? "#ffffff" : "rgba(155, 165, 210, 0.65)",
        1.0
      );
    }

    // Scrolling notes & holds
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const holdMs = n.l || 0;
      if (n.t + holdMs < curMs - 140) continue;
      if (n.t > curMs + visAheadMs) break;

      const x = laneX(n.d);
      const y = receptorY + (n.t - curMs) * pxPerMs;
      const c = LANE_COLORS[n.d % 4];

      if (holdMs > 0) {
        const yEnd = receptorY + (n.t + holdMs - curMs) * pxPerMs;
        const yTop = Math.max(receptorY, y);
        if (yEnd > yTop) {
          ctx.save();
          ctx.strokeStyle = c;
          ctx.globalAlpha = 0.62;
          ctx.lineWidth = arrowSz * 0.30;
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.moveTo(x, yTop);
          ctx.lineTo(x, Math.min(h + 20, yEnd));
          ctx.stroke();
          ctx.restore();
        }
      }
      if (y >= receptorY - 12 && y <= h + 30) drawArrow(ctx, x, y, arrowSz, n.d % 4, c, "#0a0914", 0.98);
    }

    // Banner overlays for Disco / Strobe / Fast-Burst
    if (secType === "disco" || secType === "strobe") {
      ctx.save();
      ctx.font = "700 13.5px Fredoka, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = secType === "strobe" ? "#f9cf51" : "#e9d5ff";
      ctx.fillText(secType === "strobe" ? "⚡ ESTROBO — LUCES A DOBLE TIEMPO ⚡" : "🪩 DROP INSTRUMENTAL — LUCES DISCO ACTIVAS 🪩", w / 2, h * 0.58);
      ctx.restore();
    } else if (fastNow) {
      ctx.save();
      ctx.font = "700 12px Fredoka, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "#f9cf51";
      ctx.fillText("⚡ RÁFAGA RÁPIDA · ZOOM ACTIVO ⚡", w / 2, 40);
      ctx.restore();
    }

    // Missing erect prompt if old project hasn't been re-analyzed yet
    if ((state.diff === "erect" || state.diff === "nightmare") && notes.length === 0) {
      ctx.save();
      ctx.fillStyle = "rgba(8, 7, 20, 0.78)";
      ctx.fillRect(w * 0.14, h * 0.42, w * 0.72, 62);
      ctx.strokeStyle = "#ff2e93";
      ctx.lineWidth = 2;
      ctx.strokeRect(w * 0.14, h * 0.42, w * 0.72, 62);
      ctx.font = "700 13.5px Fredoka, Segoe UI, sans-serif";
      ctx.textAlign = "center";
      ctx.fillStyle = "#fff";
      ctx.fillText(`Esta canción aún no tiene chart ${DIFF_LABELS[state.diff]}`, w / 2, h * 0.42 + 25);
      ctx.font = "600 11.5px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = "#f9cf51";
      ctx.fillText("Pulsa '✨ Re-analizar IA' o '⚡ Vista previa' para generar las 5 dificultades", w / 2, h * 0.42 + 46);
      ctx.restore();
    }

    ctx.restore();
  }

  // =========================================================================
  // VIEW 1: DUAL-WAVEFORM + BEAT GRID + LYRICS + SECTIONS TIMELINE
  // =========================================================================
  function getTimelineWidth(wrapId) {
    const wrap = $(wrapId);
    const base = Math.max(680, (wrap.clientWidth || 900) - 2);
    return Math.round(base * state.zoom);
  }

  function renderTimeline(curSec) {
    if (!state.project) return;
    const canvas = $("timelineCanvas");
    const dpr = window.devicePixelRatio || 1;
    const w = getTimelineWidth("timelineScroll");
    const h = 190;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${w}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#090814";
    ctx.fillRect(0, 0, w, h);

    const dur = Math.max(0.1, state.project.duration || 1);
    const t2x = (t) => (t / dur) * w;

    const headerH = 24;
    const lyricH = 18;
    const bodyTop = headerH + lyricH;

    // 1. Section blocks
    const secs = state.project.sections || [];
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      const m = SEC_META[s.type] || SEC_META.silence;
      const x0 = t2x(s.t0);
      const x1 = t2x(s.t1);
      const bw = Math.max(1, x1 - x0);

      ctx.fillStyle = m.bg;
      ctx.fillRect(x0, bodyTop, bw, h - bodyTop);

      ctx.fillStyle = i === state.selectedSecIdx ? m.color : "rgba(255,255,255,0.08)";
      ctx.fillRect(x0, 0, bw, headerH);

      ctx.strokeStyle = i === state.selectedSecIdx ? "#ffffff" : "rgba(255,255,255,0.22)";
      ctx.lineWidth = i === state.selectedSecIdx ? 2 : 1;
      ctx.beginPath();
      ctx.moveTo(x0, 0);
      ctx.lineTo(x0, h);
      ctx.stroke();

      if (bw > 28) {
        const darkText = i === state.selectedSecIdx && ["bf", "strobe", "melody"].includes(s.type);
        ctx.save();
        ctx.beginPath();
        ctx.rect(x0 + 2, 0, Math.max(0, bw - 4), headerH);
        ctx.clip();
        ctx.fillStyle = darkText ? "#091018" : "#fff";
        ctx.font = "700 10px Inter, Segoe UI, sans-serif";
        ctx.textAlign = "left";
        ctx.fillText(m.label, x0 + 5, 15);
        ctx.restore();
      }
    }

    // 2. Beat grid
    const downbeats = state.project.downbeats || [];
    const beats = state.project.beats || [];
    if (state.zoom >= 4 && beats.length) {
      ctx.strokeStyle = "rgba(255,255,255,0.06)";
      ctx.lineWidth = 1;
      for (let i = 0; i < beats.length; i++) {
        const bx = t2x(beats[i]);
        ctx.beginPath();
        ctx.moveTo(bx, bodyTop);
        ctx.lineTo(bx, h - 14);
        ctx.stroke();
      }
    }
    if (downbeats.length) {
      ctx.strokeStyle = "rgba(249, 207, 81, 0.24)";
      ctx.lineWidth = 1;
      for (let i = 0; i < downbeats.length; i++) {
        const dx = t2x(downbeats[i]);
        ctx.beginPath();
        ctx.moveTo(dx, bodyTop);
        ctx.lineTo(dx, h - 14);
        ctx.stroke();
      }
    }

    // 3. Lyric strip (prefer exact LRCLIB synced lyrics when available; fallback to Whisper words)
    ctx.fillStyle = "rgba(12, 11, 28, 0.92)";
    ctx.fillRect(0, headerH, w, lyricH);
    const syncedLyrs = state.project.syncedLyrics || [];
    const lyrics = state.project.lyrics || [];
    if (syncedLyrs.length) {
      ctx.font = "600 10px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = "#9beeff";
      ctx.textAlign = "left";
      let lastRightX = -100;
      for (let i = 0; i < syncedLyrs.length; i++) {
        const lx = t2x(syncedLyrs[i].t0);
        if (lx >= lastRightX) {
          const snippet = String(syncedLyrs[i].text || "").replace(/\n/g, " ").trim();
          const show = snippet.length > 32 ? snippet.slice(0, 30) + "…" : snippet;
          const tw = ctx.measureText(show).width;
          if (lx + tw < w - 4) {
            ctx.fillText(show, lx + 2, headerH + 13);
            lastRightX = lx + tw + 14;
          }
        }
      }
    } else if (lyrics.length) {
      ctx.font = "600 10px Inter, Segoe UI, sans-serif";
      ctx.fillStyle = "#9beeff";
      ctx.textAlign = "left";
      let lastRightX = -100;
      for (let i = 0; i < lyrics.length; i++) {
        const lx = t2x(lyrics[i].t);
        if (lx >= lastRightX) {
          const word = lyrics[i].w;
          const tw = ctx.measureText(word).width;
          if (lx + tw < w - 4) {
            ctx.fillText(word, lx + 2, headerH + 13);
            lastRightX = lx + tw + 9;
          }
        }
      }
    }

    // 4. Dual Waveform
    const midY = bodyTop + (h - bodyTop - 14) * 0.54;
    const ampVoc = (h - bodyTop - 14) * 0.44;
    const ampInst = (h - bodyTop - 14) * 0.36;
    const peaks = state.project.peaks || { vocals: [], inst: [] };
    const vp = peaks.vocals || [];
    const ip = peaks.inst || [];

    if (vp.length > 1) {
      ctx.fillStyle = "rgba(255, 46, 147, 0.78)";
      const sx = w / vp.length;
      for (let i = 0; i < vp.length; i++) {
        const bh = Math.max(1, vp[i] * ampVoc);
        ctx.fillRect(i * sx, midY - bh, Math.max(1, sx - 0.3), bh);
      }
    }
    if (ip.length > 1) {
      ctx.fillStyle = "rgba(105, 130, 255, 0.40)";
      const sx = w / ip.length;
      for (let i = 0; i < ip.length; i++) {
        const bh = Math.max(1, ip[i] * ampInst);
        ctx.fillRect(i * sx, midY + 1, Math.max(1, sx - 0.3), bh);
      }
    }

    // 5. Note ticks + holds
    const notes = getActiveNotes();
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const nx = t2x(n.t / 1000.0);
      const isBf = n.d < 4;
      const ny = isBf ? midY - 7 : midY + 1;
      if (n.l && n.l > 0) {
        const nxEnd = t2x((n.t + n.l) / 1000.0);
        ctx.fillStyle = isBf ? "rgba(0, 240, 255, 0.42)" : "rgba(255, 84, 112, 0.42)";
        ctx.fillRect(nx, ny + 1, Math.max(2, nxEnd - nx), 4);
      }
      ctx.fillStyle = isBf ? "rgba(0, 240, 255, 0.95)" : "rgba(255, 84, 112, 0.90)";
      ctx.fillRect(nx, ny, 1.8, 6);
    }

    // 6. Time ticks (never clips at right edge!)
    const tickStep = state.zoom >= 8 ? 2 : (state.zoom >= 4 ? 5 : 10);
    ctx.font = "10px JetBrains Mono, Consolas, monospace";
    ctx.fillStyle = "rgba(220,230,255,0.65)";
    ctx.textAlign = "left";
    for (let t = 0; t <= dur; t += tickStep) {
      const x = t2x(t);
      ctx.fillRect(x, h - 13, 1, 13);
      if (x < w - 34) ctx.fillText(fmtShort(t), x + 3, h - 3);
    }

    // 7. Playhead
    const px = t2x(curSec);
    ctx.strokeStyle = "#f9cf51";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();
    ctx.fillStyle = "#f9cf51";
    ctx.beginPath();
    ctx.moveTo(px - 6, 0);
    ctx.lineTo(px + 6, 0);
    ctx.lineTo(px, 9);
    ctx.closePath();
    ctx.fill();

    ctx.restore();
  }

  // =========================================================================
  // VIEW 2: INTERACTIVE 8-LANE PIANO-ROLL NOTE EDITOR
  // =========================================================================
  const GRID_LEFT_PAD = 48;
  const GRID_TOP_PAD = 24;
  const GRID_ROW_H = 29;

  function renderNoteGrid(curSec) {
    if (!state.project || state.activeTab !== "notes") return;
    const canvas = $("noteGridCanvas");
    const dpr = window.devicePixelRatio || 1;
    const totalW = Math.max(getTimelineWidth("noteGridScroll"), 900 * Math.max(2, state.zoom));
    const h = GRID_TOP_PAD + 8 * GRID_ROW_H;
    if (canvas.width !== Math.round(totalW * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(totalW * dpr);
      canvas.height = Math.round(h * dpr);
      canvas.style.width = `${totalW}px`;
      canvas.style.height = `${h}px`;
    }
    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#090814";
    ctx.fillRect(0, 0, totalW, h);

    const dur = Math.max(0.1, state.project.duration || 1);
    const drawW = totalW - GRID_LEFT_PAD;
    const t2x = (t) => GRID_LEFT_PAD + (t / dur) * drawW;

    for (let r = 0; r < 8; r++) {
      const y = GRID_TOP_PAD + r * GRID_ROW_H;
      ctx.fillStyle = r < 4 ? (r % 2 === 0 ? "#10142a" : "#0c1022") : (r % 2 === 0 ? "#1b1024" : "#150c1d");
      ctx.fillRect(GRID_LEFT_PAD, y, drawW, GRID_ROW_H);
      ctx.strokeStyle = r === 4 ? "rgba(249,207,81,0.45)" : "rgba(255,255,255,0.06)";
      ctx.lineWidth = r === 4 ? 1.5 : 1;
      ctx.beginPath();
      ctx.moveTo(GRID_LEFT_PAD, y);
      ctx.lineTo(totalW, y);
      ctx.stroke();
    }

    const vp = (state.project.peaks && state.project.peaks.vocals) || [];
    if (vp.length > 1) {
      ctx.fillStyle = "rgba(255, 46, 147, 0.14)";
      const sx = drawW / vp.length;
      const mid = GRID_TOP_PAD + 4 * GRID_ROW_H;
      for (let i = 0; i < vp.length; i++) {
        const bh = vp[i] * (3.6 * GRID_ROW_H);
        ctx.fillRect(GRID_LEFT_PAD + i * sx, mid - bh, Math.max(1, sx), bh * 2);
      }
    }

    const beats = state.project.beats || [];
    const downbeats = state.project.downbeats || [];
    const dbSet = new Set(downbeats.map((d) => Math.round(d * 10)));
    for (let i = 0; i < beats.length; i++) {
      const bx = t2x(beats[i]);
      const isDb = dbSet.has(Math.round(beats[i] * 10));
      ctx.strokeStyle = isDb ? "rgba(249, 207, 81, 0.38)" : "rgba(255,255,255,0.11)";
      ctx.lineWidth = isDb ? 1.4 : 1;
      ctx.beginPath();
      ctx.moveTo(bx, GRID_TOP_PAD);
      ctx.lineTo(bx, h);
      ctx.stroke();

      if (state.zoom >= 4 && i + 1 < beats.length) {
        const bNext = beats[i + 1];
        const divs = state.noteSnap === 16 ? 4 : (state.noteSnap === 12 ? 3 : 2);
        ctx.strokeStyle = "rgba(255,255,255,0.04)";
        ctx.lineWidth = 1;
        for (let k = 1; k < divs; k++) {
          const sx = t2x(beats[i] + ((bNext - beats[i]) * k) / divs);
          ctx.beginPath();
          ctx.moveTo(sx, GRID_TOP_PAD);
          ctx.lineTo(sx, h);
          ctx.stroke();
        }
      }
    }

    ctx.fillStyle = "#12112a";
    ctx.fillRect(0, 0, totalW, GRID_TOP_PAD);
    const syncedLyrsG = state.project.syncedLyrics || [];
    const lyrics = state.project.lyrics || [];
    ctx.font = "600 10.5px Inter, Segoe UI, sans-serif";
    ctx.fillStyle = "#9beeff";
    ctx.textAlign = "left";
    let lastRightLx = -100;
    if (syncedLyrsG.length) {
      for (let i = 0; i < syncedLyrsG.length; i++) {
        const lx = t2x(syncedLyrsG[i].t0);
        if (lx >= lastRightLx) {
          const snippet = String(syncedLyrsG[i].text || "").replace(/\n/g, " ").trim();
          const show = snippet.length > 36 ? snippet.slice(0, 34) + "…" : snippet;
          const tw = ctx.measureText(show).width;
          if (lx + tw < totalW - 4) {
            ctx.fillText(show, lx + 2, 16);
            lastRightLx = lx + tw + 16;
          }
        }
      }
    } else {
      for (let i = 0; i < lyrics.length; i++) {
        const lx = t2x(lyrics[i].t);
        if (lx >= lastRightLx) {
          const word = lyrics[i].w;
          const tw = ctx.measureText(word).width;
          if (lx + tw < totalW - 4) {
            ctx.fillText(word, lx + 2, 16);
            lastRightLx = lx + tw + 9;
          }
        }
      }
    }

    // 4.5 Highlight active selected range (golden overlay)
    if (state.selectedRange) {
      const rx0 = t2x(state.selectedRange.t0);
      const rx1 = t2x(state.selectedRange.t1);
      ctx.fillStyle = "rgba(249, 207, 81, 0.14)";
      ctx.fillRect(rx0, GRID_TOP_PAD, Math.max(2, rx1 - rx0), 8 * GRID_ROW_H);
      ctx.strokeStyle = "rgba(249, 207, 81, 0.85)";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(rx0, GRID_TOP_PAD, Math.max(2, rx1 - rx0), 8 * GRID_ROW_H);
    }

    const notes = getActiveNotes();
    const dToRow = new Map();
    LANE_LABELS.forEach((l, r) => dToRow.set(l.d, r));

    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const r = dToRow.get(n.d);
      if (r === undefined) continue;
      const x = t2x(n.t / 1000.0);
      const y = GRID_TOP_PAD + r * GRID_ROW_H + 4;
      const nh = GRID_ROW_H - 8;
      const col = LANE_COLORS[n.d % 4];

      let xTail = x + 7;
      if (n.l && n.l > 0) {
        const xEnd = t2x((n.t + n.l) / 1000.0);
        xTail = Math.max(x + 9, xEnd);
        ctx.fillStyle = col;
        ctx.globalAlpha = 0.42;
        ctx.fillRect(x, y + 4, Math.max(4, xEnd - x), nh - 8);
        ctx.globalAlpha = 1.0;
        // Draggable tail handle for intuitive Hold resizing!
        ctx.fillStyle = "#f9cf51";
        ctx.fillRect(xTail - 2, y + 3, 4, nh - 6);
      }

      ctx.fillStyle = col;
      ctx.beginPath();
      ctx.roundRect(x - 5, y, 11, nh, 4);
      ctx.fill();
      ctx.strokeStyle = "#080714";
      ctx.lineWidth = 1.6;
      ctx.stroke();
    }

    ctx.fillStyle = "#13122a";
    ctx.fillRect(0, GRID_TOP_PAD, GRID_LEFT_PAD, 8 * GRID_ROW_H);
    ctx.font = "700 11px Inter, Segoe UI, sans-serif";
    ctx.textAlign = "center";
    for (let r = 0; r < 8; r++) {
      const y = GRID_TOP_PAD + r * GRID_ROW_H + 18;
      ctx.fillStyle = LANE_LABELS[r].col;
      ctx.fillText(LANE_LABELS[r].text, GRID_LEFT_PAD / 2, y);
    }

    const px = t2x(curSec);
    ctx.strokeStyle = "#f9cf51";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(px, 0);
    ctx.lineTo(px, h);
    ctx.stroke();

    ctx.restore();
  }

  function snapTimeToNoteGrid(tSec) {
    if (!state.noteSnap || !state.project) return Math.max(0, tSec);
    const beats = state.project.beats || [];
    const divPerBeat = state.noteSnap / 4;
    if (beats.length >= 2) {
      let idx = 0;
      for (let i = 0; i < beats.length - 1; i++) {
        if (tSec >= beats[i] && tSec <= beats[i + 1]) { idx = i; break; }
        if (tSec > beats[i + 1]) idx = i + 1;
      }
      if (idx < beats.length - 1) {
        const b0 = beats[idx], b1 = beats[idx + 1];
        const step = (b1 - b0) / divPerBeat;
        return Math.max(0, b0 + Math.round((tSec - b0) / step) * step);
      }
    }
    const step = (60 / (state.project.bpm || 120)) / divPerBeat;
    return Math.max(0, Math.round(tSec / step) * step);
  }

  function pushUndo() {
    if (!state.project || !state.project.chart) return;
    if (!state.project.chart.notes[state.diff]) state.project.chart.notes[state.diff] = [];
    const snap = JSON.stringify(state.project.chart.notes[state.diff]);
    state.undoStack.push({ diff: state.diff, snap });
    if (state.undoStack.length > 50) state.undoStack.shift();
    state.redoStack = [];
  }

  function markCustomDirty(val = true) {
    state.customDirty = val;
    if ($("customDirtyBadge")) $("customDirtyBadge").classList.toggle("hidden", !val);
    if ($("ceDirtyBadge")) $("ceDirtyBadge").classList.toggle("hidden", !val);
  }

  function getActionTimeRange() {
    if (state.selectedRange && state.selectedRange.t1 > state.selectedRange.t0 + 0.05) {
      return { t0: state.selectedRange.t0, t1: state.selectedRange.t1, label: `Rango ${fmtShort(state.selectedRange.t0)}–${fmtShort(state.selectedRange.t1)}` };
    }
    const hit = findSectionAt(getCurrentTime());
    if (hit) {
      return { t0: hit.sec.t0, t1: hit.sec.t1, label: `Sección #${hit.idx + 1} (${fmtShort(hit.sec.t0)}–${fmtShort(hit.sec.t1)})` };
    }
    return { t0: 0, t1: (state.project && state.project.duration) || 10, label: "Toda la canción" };
  }

  function updateRangeTargetLabel() {
    const el = $("rangeTargetLabel");
    if (!el || !state.project) return;
    const r = getActionTimeRange();
    el.textContent = `Objetivo: ${r.label}`;
  }

  function dedupeSortNotes(arr) {
    arr.sort((a, b) => (a.t - b.t) || (a.d - b.d));
    const seen = new Set();
    const out = [];
    for (const n of arr) {
      const k = `${Math.round(n.t)}_${n.d}`;
      if (!seen.has(k)) { seen.add(k); out.push(n); }
    }
    return out;
  }

  // 1-Click Pro Pattern & Difficulty Boosters for the 8-Lane Editor!
  function applyQuickChartAction(action) {
    if (!state.project || !state.project.chart) return;
    const r = getActionTimeRange();
    const t0Ms = r.t0 * 1000.0;
    const t1Ms = r.t1 * 1000.0;
    pushUndo();
    const notes = state.project.chart.notes[state.diff] || [];
    const inRange = notes.filter((n) => n.t >= t0Ms && n.t <= t1Ms);

    if (action === "clear") {
      state.project.chart.notes[state.diff] = notes.filter((n) => n.t < t0Ms || n.t > t1Ms);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast(`🗑 Borradas ${inRange.length} flechas en ${r.label}.`);
      return;
    }

    if (!inRange.length) {
      showToast(`No hay flechas en ${r.label} para transformar.`, true);
      return;
    }

    if (action === "chords") {
      const cmap = { 0: 3, 3: 0, 1: 2, 2: 1 };
      let added = 0;
      let lastT = -9999;
      for (const n of inRange) {
        if (n.l && n.l > 0) continue;
        if (n.t - lastT < 260) continue;
        const base = n.d < 4 ? 0 : 4;
        const pairD = base + cmap[n.d % 4];
        notes.push({ t: n.t, d: pairD });
        lastT = n.t;
        added++;
      }
      state.project.chart.notes[state.diff] = dedupeSortNotes(notes);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast(`✨ +${added} acordes añadidos en ${r.label}.`);
    } else if (action === "duet") {
      let added = 0;
      for (const n of inRange) {
        const oppD = n.d < 4 ? (4 + (3 - (n.d % 4))) : (3 - (n.d % 4));
        const clone = { t: n.t, d: oppD };
        if (n.l && n.l > 0) clone.l = n.l;
        notes.push(clone);
        added++;
      }
      state.project.chart.notes[state.diff] = dedupeSortNotes(notes);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast(`👥 Dueto espejo aplicado en ${r.label} (+${added} flechas).`);
    } else if (action === "copySide") {
      const oppIn = inRange.filter((n) => n.d >= 4);
      const bfIn = inRange.filter((n) => n.d < 4);
      const src = oppIn.length >= bfIn.length ? oppIn : bfIn;
      const toBf = src === oppIn;
      for (const n of src) {
        const clone = { t: n.t, d: toBf ? (n.d % 4) : (4 + (n.d % 4)) };
        if (n.l && n.l > 0) clone.l = n.l;
        notes.push(clone);
      }
      state.project.chart.notes[state.diff] = dedupeSortNotes(notes);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast(`🔁 Copiadas ${src.length} flechas de ${toBf ? "Rival → BF" : "BF → Rival"} en ${r.label}.`);
    } else if (action === "stairs") {
      const bySide = [inRange.filter((n) => n.d < 4), inRange.filter((n) => n.d >= 4)];
      for (let s = 0; s < 2; s++) {
        const base = s === 0 ? 0 : 4;
        let lane = 0;
        let dir = 1;
        let prevT = -9999;
        for (const n of bySide[s]) {
          if (Math.abs(n.t - prevT) < 15) continue; // keep chords intact
          n.d = base + lane;
          lane += dir;
          if (lane >= 3) { lane = 3; dir = -1; }
          else if (lane <= 0) { lane = 0; dir = 1; }
          prevT = n.t;
        }
      }
      state.project.chart.notes[state.diff] = dedupeSortNotes(notes);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast(`🪜 Escaleras 4K fluidas aplicadas en ${r.label}.`);
    }
  }

  // Real-time Playhead Eraser (works live during playback OR paused!)
  function eraseNotesAtPlayhead(winMs = 95) {
    if (!state.project || !state.project.chart) return;
    const curMs = getCurrentTime() * 1000.0;
    const notes = state.project.chart.notes[state.diff] || [];
    const kept = notes.filter((n) => Math.abs(n.t - curMs) > winMs);
    const removed = notes.length - kept.length;
    if (removed > 0) {
      pushUndo();
      state.project.chart.notes[state.diff] = kept;
      markCustomDirty(true);
      updateDifficultyPills();
      showToast(`⌫ Borradas ${removed} flecha(s) en ${fmtTime(curMs / 1000.0)}.`);
    }
  }

  // Live DFJK / Arrow-Key Tap-to-Chart Recording!
  function toggleLiveRec(forceVal = null) {
    state.liveRec = forceVal !== null ? Boolean(forceVal) : !state.liveRec;
    if ($("btnLiveRec")) {
      $("btnLiveRec").classList.toggle("recording", state.liveRec);
      $("btnLiveRec").textContent = state.liveRec ? "■ Detener REC" : "● Grabar DFJK";
    }
    if ($("ceBtnRec")) {
      $("ceBtnRec").classList.toggle("recording", state.liveRec);
      $("ceBtnRec").textContent = state.liveRec ? "■ Detener REC" : "● Grabar DFJK";
    }
    if ($("ceRecBanner")) $("ceRecBanner").classList.toggle("hidden", !state.liveRec);
    if ($("liveRecHud")) $("liveRecHud").classList.toggle("hidden", !state.liveRec);
    state.recActiveKeys = {};
    if (state.liveRec) {
      showToast("🔴 Grabación en vivo activa: pulsa D F J K (o flechas) al ritmo. Mantén pulsado para Hold.");
    }
  }

  function handleLiveRecKeyDown(e) {
    if (!state.liveRec || !state.project || !state.project.chart || e.repeat) return false;
    const keyMap = {
      d: 0, f: 1, j: 2, k: 3,
      arrowleft: 0, arrowdown: 1, arrowup: 2, arrowright: 3,
    };
    const k = e.key.toLowerCase();
    if (!(k in keyMap)) return false;
    e.preventDefault();

    const lane4 = keyMap[k];
    const nowSec = getCurrentTime();
    const snappedSec = (state.workspaceView === "chart" && window.ChartEditorPro && window.ChartEditorPro.snapTime)
      ? window.ChartEditorPro.snapTime(nowSec)
      : snapTimeToNoteGrid(nowSec);
    const tMs = Math.round(snappedSec * 100000) / 100;
    const notes = state.project.chart.notes[state.diff] || (state.project.chart.notes[state.diff] = []);

    pushUndo();
    // Optional overwrite: erase nearby notes on target side(s)
    if (state.recReplace) {
      const wipeBf = state.recTarget === "bf" || state.recTarget === "duet";
      const wipeOpp = state.recTarget === "opp" || state.recTarget === "duet";
      state.project.chart.notes[state.diff] = notes.filter((n) => {
        if (Math.abs(n.t - tMs) > 90) return true;
        if (wipeBf && n.d < 4) return false;
        if (wipeOpp && n.d >= 4) return false;
        return true;
      });
    }

    const arr = state.project.chart.notes[state.diff];
    let bfNote = null;
    let oppNote = null;
    if (state.recTarget === "bf" || state.recTarget === "duet") {
      bfNote = { t: tMs, d: lane4 };
      arr.push(bfNote);
      state.receptorFlash[lane4] = 1.0;
    }
    if (state.recTarget === "opp" || state.recTarget === "duet") {
      const oppLane = state.recTarget === "duet" ? (4 + (3 - lane4)) : (4 + lane4);
      oppNote = { t: tMs, d: oppLane };
      arr.push(oppNote);
      state.receptorFlash[oppLane] = 1.0;
    }
    state.project.chart.notes[state.diff] = dedupeSortNotes(arr);
    // Re-locate inserted references for live hold extension on keyup
    const savedBf = bfNote ? state.project.chart.notes[state.diff].find((n) => n.t === bfNote.t && n.d === bfNote.d) : null;
    const savedOpp = oppNote ? state.project.chart.notes[state.diff].find((n) => n.t === oppNote.t && n.d === oppNote.d) : null;
    state.recActiveKeys[k] = { bfNote: savedBf, oppNote: savedOpp, startSec: nowSec };

    ensureAudioCtx();
    playHitsound(state.audioCtx.currentTime, state.recTarget !== "opp", state.recTarget === "duet");
    markCustomDirty(true);
    updateDifficultyPills();
    return true;
  }

  function handleLiveRecKeyUp(e) {
    const k = e.key.toLowerCase();
    const rec = state.recActiveKeys[k];
    if (!rec) return;
    delete state.recActiveKeys[k];
    const heldMs = Math.round((getCurrentTime() - rec.startSec) * 1000.0);
    if (heldMs >= 180) {
      const cleanL = Math.min(3500, Math.round(heldMs / 10) * 10);
      if (rec.bfNote) rec.bfNote.l = cleanL;
      if (rec.oppNote) rec.oppNote.l = cleanL;
      markCustomDirty(true);
      updateDifficultyPills();
    }
  }

  function setupNoteGridEvents() {
    const canvas = $("noteGridCanvas");

    function coordsToTimeLane(e) {
      const rect = canvas.getBoundingClientRect();
      const x = e.clientX - rect.left;
      const y = e.clientY - rect.top;
      const drawW = rect.width - GRID_LEFT_PAD;
      const dur = state.project.duration || 1;
      const tSec = Math.max(0, Math.min(dur, ((x - GRID_LEFT_PAD) / drawW) * dur));
      const row = Math.floor((y - GRID_TOP_PAD) / GRID_ROW_H);
      const d = (row >= 0 && row < 8) ? LANE_LABELS[row].d : -1;
      return { x, y, tSec, d, drawW, dur };
    }

    function findNoteHit(x, d, drawW, dur) {
      const notes = getActiveNotes();
      for (let i = 0; i < notes.length; i++) {
        if (notes[i].d !== d) continue;
        const nx = GRID_LEFT_PAD + (notes[i].t / 1000.0 / dur) * drawW;
        const xEnd = notes[i].l ? (GRID_LEFT_PAD + ((notes[i].t + notes[i].l) / 1000.0 / dur) * drawW) : nx;
        if (notes[i].l && Math.abs(x - xEnd) <= 8) return { idx: i, note: notes[i], part: "hold" };
        if (Math.abs(x - nx) <= 9) return { idx: i, note: notes[i], part: (x > nx + 4 ? "hold" : "head") };
        if (notes[i].l && x > nx && x < xEnd) return { idx: i, note: notes[i], part: "hold" };
      }
      return null;
    }

    function eraseAtPointer(e) {
      const { x, d, drawW, dur } = coordsToTimeLane(e);
      if (d < 0) return;
      const hit = findNoteHit(x, d, drawW, dur);
      if (hit) {
        state.project.chart.notes[state.diff].splice(hit.idx, 1);
        markCustomDirty(true);
        updateDifficultyPills();
      }
    }

    canvas.addEventListener("contextmenu", (e) => {
      e.preventDefault();
    });

    canvas.addEventListener("mousedown", (e) => {
      if (!state.project) return;
      const { x, y, tSec, d, drawW, dur } = coordsToTimeLane(e);

      // Right-click (or Eraser brush): fast sweep delete!
      if (e.button === 2 || state.noteTool === "erase") {
        if (x < GRID_LEFT_PAD || y < GRID_TOP_PAD) return;
        pushUndo();
        state.dragErase = true;
        eraseAtPointer(e);
        return;
      }

      if (y < GRID_TOP_PAD) { seekTo(tSec); return; }
      if (x < GRID_LEFT_PAD || d < 0) return;

      // Range selection tool
      if (state.noteTool === "range") {
        state.dragRange = { startSec: tSec, endSec: tSec };
        state.selectedRange = { t0: tSec, t1: tSec };
        updateRangeTargetLabel();
        return;
      }

      // Brush / Note tool
      const hit = findNoteHit(x, d, drawW, dur);
      if (hit && e.altKey) {
        pushUndo();
        state.project.chart.notes[state.diff].splice(hit.idx, 1);
        markCustomDirty(true);
        updateDifficultyPills();
        return;
      }
      if (hit) {
        pushUndo();
        state.dragNote = { note: hit.note, mode: (hit.part === "hold" || e.shiftKey) ? "hold" : "move" };
        return;
      }

      // Click empty slot -> Add new note snapped to beat grid!
      pushUndo();
      const snappedT = snapTimeToNoteGrid(tSec);
      const newNote = { t: Math.round(snappedT * 100000) / 100, d };
      if (!state.project.chart.notes[state.diff]) state.project.chart.notes[state.diff] = [];
      const arr = state.project.chart.notes[state.diff];
      arr.push(newNote);
      state.project.chart.notes[state.diff] = dedupeSortNotes(arr);
      const inserted = state.project.chart.notes[state.diff].find((n) => n.t === newNote.t && n.d === newNote.d);
      if (inserted) state.dragNote = { note: inserted, mode: "hold" }; // Drag right immediately to draw a Hold!
      markCustomDirty(true);
      updateDifficultyPills();
    });

    canvas.addEventListener("mousemove", (e) => {
      if (!state.project) return;
      if (state.dragErase) {
        eraseAtPointer(e);
        return;
      }
      if (state.dragRange) {
        const { tSec } = coordsToTimeLane(e);
        state.dragRange.endSec = tSec;
        state.selectedRange = {
          t0: Math.min(state.dragRange.startSec, tSec),
          t1: Math.max(state.dragRange.startSec, tSec),
        };
        updateRangeTargetLabel();
        return;
      }
      if (state.dragNote) {
        const { tSec, d } = coordsToTimeLane(e);
        if (state.dragNote.mode === "hold") {
          const snapped = snapTimeToNoteGrid(tSec);
          const lenMs = Math.round((snapped * 1000.0 - state.dragNote.note.t) * 100) / 100;
          if (lenMs >= 110) state.dragNote.note.l = Math.min(4000, lenMs);
          else delete state.dragNote.note.l;
        } else {
          if (d >= 0) state.dragNote.note.d = d;
          const snapped = snapTimeToNoteGrid(tSec);
          state.dragNote.note.t = Math.round(snapped * 100000) / 100;
        }
        markCustomDirty(true);
        return;
      }
      // Friendly hover cursor feedback
      const { x, y, d, drawW, dur } = coordsToTimeLane(e);
      if (state.noteTool === "erase") { canvas.style.cursor = "not-allowed"; return; }
      if (state.noteTool === "range") { canvas.style.cursor = "col-resize"; return; }
      if (y >= GRID_TOP_PAD && x >= GRID_LEFT_PAD && d >= 0) {
        const hit = findNoteHit(x, d, drawW, dur);
        canvas.style.cursor = hit ? (hit.part === "hold" ? "ew-resize" : "grab") : "crosshair";
      } else {
        canvas.style.cursor = "pointer";
      }
    });

    window.addEventListener("mouseup", () => {
      if (state.dragNote && state.project) {
        state.project.chart.notes[state.diff] = dedupeSortNotes(state.project.chart.notes[state.diff]);
        state.dragNote = null;
        updateDifficultyPills();
      }
      if (state.dragRange) {
        if (state.selectedRange && (state.selectedRange.t1 - state.selectedRange.t0) < 0.12) {
          state.selectedRange = null;
        }
        state.dragRange = null;
        updateRangeTargetLabel();
      }
      state.dragErase = false;
      state.dragScrub = false;
    });

    canvas.addEventListener("wheel", (e) => {
      if (!e.shiftKey || !state.project) return;
      const { x, d, drawW, dur } = coordsToTimeLane(e);
      if (d < 0) return;
      const hit = findNoteHit(x, d, drawW, dur);
      if (!hit) return;
      e.preventDefault();
      pushUndo();
      const curL = hit.note.l || 0;
      const nextL = Math.max(0, Math.min(3500, curL + (e.deltaY < 0 ? 100 : -100)));
      if (nextL < 80) delete hit.note.l;
      else hit.note.l = nextL;
      markCustomDirty(true);
    }, { passive: false });
  }

  // =========================================================================
  // MAIN ANIMATION LOOP
  // =========================================================================
  function animLoop() {
    if (state.project) {
      const cur = getCurrentTime();
      scheduleUpcomingHitsounds(cur);
      $("timeNow").textContent = fmtTime(cur);
      updateLiveLyrics(cur);

      const hit = findSectionAt(cur);
      const badge = $("liveSectionBadge");
      if (hit && badge) {
        const m = SEC_META[hit.sec.type] || SEC_META.silence;
        badge.textContent = m.label;
        badge.className = `sec-badge sec-${hit.sec.type}`;
      }

      if (state.workspaceView === "chart") {
        if (window.ChartEditorPro && window.ChartEditorPro.tick) {
          window.ChartEditorPro.tick(cur);
        }
      } else if (state.workspaceView === "studio") {
        renderHighway(cur);
        renderScrubber(cur);
        if (state.activeTab === "sections") {
          renderTimeline(cur);
          if (state.isPlaying && state.zoom > 1) autoScrollWrap("timelineScroll", cur, getTimelineWidth("timelineScroll"), 0);
        } else {
          renderNoteGrid(cur);
          if (state.isPlaying) {
            const totalW = Math.max(getTimelineWidth("noteGridScroll"), 900 * Math.max(2, state.zoom));
            autoScrollWrap("noteGridScroll", cur, totalW - GRID_LEFT_PAD, GRID_LEFT_PAD);
          }
        }
      }
    }
    requestAnimationFrame(animLoop);
  }

  function autoScrollWrap(wrapId, curSec, drawW, padL) {
    const sc = $(wrapId);
    const dur = Math.max(0.1, state.project.duration || 1);
    const px = padL + (curSec / dur) * drawW;
    if (px > sc.scrollLeft + sc.clientWidth * 0.84 || px < sc.scrollLeft + 24) {
      sc.scrollLeft = Math.max(0, px - sc.clientWidth * 0.22);
    }
  }

  // =========================================================================
  // API & UI MANAGEMENT
  // =========================================================================
  async function refreshStatus() {
    const res = await fetch("/api/status");
    const data = await res.json();
    if (!data.ok) return;
    state.stages = data.stages || [];
    state.characters = data.characters || { players: [], opponents: [], girlfriends: [] };
    state.customCharacters = data.customCharacters || [];
    state.chromatics = data.chromatics || [];
    state.particleThemes = data.particleThemes || [];
    state.miMusica = data.miMusica || [];
    state.modSongs = data.modSongs || [];
    state.playlists = data.playlists || [];
    state.runtime = data.runtime || {};
    if ($("plNavCount")) $("plNavCount").textContent = state.playlists.length;
    if ($("runtimeDeviceLabel") && state.runtime.device) {
      if (state.runtime.isCloud) {
        $("runtimeDeviceLabel").textContent = state.runtime.drivePersistent
          ? `Colab + Drive ☁️ · ${state.runtime.device}`
          : `Colab Privado 🔒 · ${state.runtime.device}`;
      } else {
        $("runtimeDeviceLabel").textContent = `${state.runtime.device} · Easy → Nightmare`;
      }
    }
    const persistEl = $("cloudPersistBanner");
    if ($("btnRestoreModZip")) {
      $("btnRestoreModZip").classList.toggle("hidden", !Boolean(state.runtime && state.runtime.isCloud));
    }
    if (persistEl) {
      if (state.runtime.isCloud) {
        persistEl.classList.remove("hidden", "ok", "warn");
        if (state.runtime.drivePersistent) {
          persistEl.classList.add("ok");
          persistEl.textContent = "☁️ Respaldo opcional en Google Drive activo (tus canciones y playlists se guardan en tu nube).";
        } else {
          persistEl.classList.add("ok");
          persistEl.textContent = "🔒 Modo Privado (sin permisos de Google Drive): descarga tu MiMusica.zip al terminar y úsalo en 'Cargar MiMusica.zip anterior' cuando regreses otro día.";
        }
      } else {
        persistEl.classList.add("hidden");
      }
    }
    if ($("btnAndroidModal") && state.runtime.isCloud) {
      $("btnAndroidModal").classList.add("pulse-cloud");
    }
    syncMobileDockState();

    populateStagesSelect($("selStage"));
    populateStagesSelect($("modSelStage"));
    populateCharSelect($("selPlayerChar"), state.characters.players, "bf");
    populateCharSelect($("modSelPlayerChar"), state.characters.players, "bf");
    populateCharSelect($("selOpponentChar"), state.characters.opponents, "dad");
    populateCharSelect($("modSelOpponentChar"), state.characters.opponents, "dad");
    populateCharSelect($("selGfChar"), state.characters.girlfriends, "gf");
    populateCharSelect($("modSelGfChar"), state.characters.girlfriends, "gf");
    populateChromaticSelects();
    renderCustomSkinsList();
    syncStudioCharPreviews();
    syncModalCharPreviews();
    if ($("skinGalleryBox") && !$("skinGalleryBox").classList.contains("hidden")) {
      renderSkinGallery(state.skinGalleryRole);
    }
    renderMiMusica();
    renderModSongs();
    if (window.PlaylistsUI && window.PlaylistsUI.onDataUpdated) {
      window.PlaylistsUI.onDataUpdated();
    }

    if (data.activeJobs && data.activeJobs.length > 0 && !state.activeJobId) {
      pollJob(data.activeJobs[0].id);
    }
  }

  function populateStagesSelect(sel) {
    if (!sel) return;
    const prev = sel.value;
    sel.innerHTML = "";
    for (const st of state.stages) {
      const opt = document.createElement("option");
      opt.value = st.id;
      opt.textContent = st.label;
      sel.appendChild(opt);
    }
    if (prev) sel.value = prev;
  }

  function populateCharSelect(sel, list, fallbackId) {
    if (!sel) return;
    const prev = sel.value;
    const items = (list && list.length) ? list : [{ id: fallbackId, label: fallbackId }];
    sel.innerHTML = "";
    for (const ch of items) {
      const opt = document.createElement("option");
      opt.value = ch.id;
      opt.textContent = ch.label;
      sel.appendChild(opt);
    }
    if (prev && items.some((c) => c.id === prev)) {
      sel.value = prev;
    } else if (fallbackId) {
      sel.value = fallbackId;
    }
  }

  // =========================================================================
  // VISUAL CHARACTER PREVIEWS, SKIN GALLERY, WHO SINGS & OPTIMIZATION (v8.5)
  // =========================================================================
  function setCharPreviewImg(imgId, charId) {
    const img = $(imgId);
    if (!img) return;
    const cid = charId || "bf";
    img.src = `/api/characters/${encodeURIComponent(cid)}/preview?v=${state.charPreviewVer}`;
    img.alt = cid;
  }

  // =========================================================================
  // LIVE VISUAL TV-HEAD CALIBRATOR (REAL RIVAL SPRITE + REAL CRT BEZEL!)
  // =========================================================================
  const tvCalib = {
    oppCharId: "",
    oppImg: null,
    bezelImg: null,
    geo: { tvScale: 0.90, tvCx: 0.48, tvCy: 0.27 },
  };

  function ensureTvBezelImg() {
    if (tvCalib.bezelImg) return;
    const im = new Image();
    im.onload = () => { tvCalib.bezelImg = im; renderTvCalibCanvas(); };
    im.src = "/api/tv-bezel?v=8.6";
  }

  function loadTvCalibForChar(charId) {
    const cid = charId || "dad";
    ensureTvBezelImg();
    if (tvCalib.oppCharId === cid && tvCalib.oppImg) {
      renderTvCalibCanvas();
      return;
    }
    tvCalib.oppCharId = cid;
    const im = new Image();
    im.onload = () => { tvCalib.oppImg = im; renderTvCalibCanvas(); };
    im.src = `/api/characters/${encodeURIComponent(cid)}/preview?v=8.6`;
    fetch(`/api/characters/${encodeURIComponent(cid)}/geometry`)
      .then((r) => r.json())
      .then((d) => {
        if (d && d.ok && d.geometry) {
          tvCalib.geo = d.geometry;
          renderTvCalibCanvas();
        }
      })
      .catch(() => {});
  }

  function renderTvCalibCanvas() {
    const canvas = $("tvCalibCanvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    // Stage floor reference line
    const floorY = h - 14;
    ctx.fillStyle = "rgba(236, 72, 153, 0.22)";
    ctx.fillRect(0, floorY, w, h - floorY);
    ctx.strokeStyle = "rgba(244, 114, 182, 0.55)";
    ctx.lineWidth = 1.5;
    ctx.beginPath();
    ctx.moveTo(0, floorY);
    ctx.lineTo(w, floorY);
    ctx.stroke();

    // Draw Rival's REAL character sprite standing on the floor
    const sprSz = 114;
    const sx = (w - sprSz) * 0.5;
    const sy = floorY - sprSz + 4;
    if (tvCalib.oppImg && tvCalib.oppImg.complete && tvCalib.oppImg.naturalWidth > 0) {
      ctx.drawImage(tvCalib.oppImg, sx, sy, sprSz, sprSz);
    }

    // Draw retro CRT TV overlay reflecting Auto + Manual sliders!
    const offX = parseFloat($("rngTvOffX") ? $("rngTvOffX").value : "0") || 0;
    const offY = parseFloat($("rngTvOffY") ? $("rngTvOffY").value : "0") || 0;
    const scMult = parseFloat($("rngTvScale") ? $("rngTvScale").value : "1.0") || 1.0;
    const baseSc = Number((tvCalib.geo && tvCalib.geo.tvScale) || 0.88);
    const totalSc = Math.max(0.45, Math.min(1.65, baseSc * scMult));

    const tvW = 54 * totalSc;
    const tvH = 37 * totalSc;
    // Preview coordinates center TV naturally on top head area of the framed 114px character sprite
    const headX = w * 0.5 + offX * 0.22;
    const headY = sy + sprSz * 0.24 + offY * 0.22;
    const bx = headX - tvW * 0.46;
    const by = headY - tvH * 0.55;

    // Glowing mini video screen inside CRT
    ctx.fillStyle = "#1d4ed8";
    ctx.fillRect(bx + tvW * 0.08, by + tvH * 0.22, tvW * 0.76, tvH * 0.67);
    ctx.fillStyle = "rgba(56, 189, 248, 0.65)";
    ctx.font = "700 8px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillText("VIDEO", bx + tvW * 0.46, by + tvH * 0.62);

    if (tvCalib.bezelImg && tvCalib.bezelImg.complete && tvCalib.bezelImg.naturalWidth > 0) {
      ctx.drawImage(tvCalib.bezelImg, bx, by, tvW, tvH);
    } else {
      ctx.strokeStyle = "#e2e8f0";
      ctx.lineWidth = 2;
      ctx.strokeRect(bx, by, tvW, tvH);
    }
  }

  function syncTvCalibLabels() {
    const ox = parseInt($("rngTvOffX") ? $("rngTvOffX").value : "0", 10) || 0;
    const oy = parseInt($("rngTvOffY") ? $("rngTvOffY").value : "0", 10) || 0;
    const sc = parseFloat($("rngTvScale") ? $("rngTvScale").value : "1.0") || 1.0;
    if ($("lblTvOffX")) $("lblTvOffX").textContent = `${ox >= 0 ? "+" : ""}${ox} px`;
    if ($("lblTvOffY")) $("lblTvOffY").textContent = `${oy >= 0 ? "+" : ""}${oy} px`;
    if ($("lblTvScale")) $("lblTvScale").textContent = `${sc.toFixed(2)}x`;
    renderTvCalibCanvas();
  }

  // =========================================================================
  // INTERACTIVE DIRECTOR IA CO-PILOT (CHAT + DIAGNOSTICS + TIME NOTE EDITS)
  // =========================================================================
  function formatAiReplyHtml(text) {
    let h = escapeHtml(String(text || ""));
    h = h.replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>");
    h = h.replace(/`([^`]+)`/g, "<code>$1</code>");
    h = h.replace(/\*([^*]+)\*/g, "<em>$1</em>");
    h = h.replace(/\n/g, "<br/>");
    return h;
  }

  function appendAiChatMessage(role, text, quickReplies = []) {
    const log = $("aiChatLog");
    if (!log) return;
    const wrap = document.createElement("div");
    wrap.className = `ai-msg ${role === "user" ? "ai-msg-user" : "ai-msg-bot"}`;
    const bubble = document.createElement("div");
    bubble.className = "ai-msg-bubble";
    bubble.innerHTML = role === "user" ? escapeHtml(text) : formatAiReplyHtml(text);
    wrap.appendChild(bubble);

    if (role !== "user" && Array.isArray(quickReplies) && quickReplies.length) {
      const qrBox = document.createElement("div");
      qrBox.className = "ai-msg-replies";
      for (const qr of quickReplies.slice(0, 4)) {
        const b = document.createElement("button");
        b.type = "button";
        b.textContent = qr;
        b.onclick = () => sendAiChatMessage(qr);
        qrBox.appendChild(b);
      }
      wrap.appendChild(qrBox);
    }
    log.appendChild(wrap);
    log.scrollTop = log.scrollHeight;
  }

  async function sendAiChatMessage(rawText) {
    const msg = String(rawText ?? ($("inpAiChat") ? $("inpAiChat").value : "")).trim();
    if (!msg) return;
    if ($("inpAiChat")) $("inpAiChat").value = "";
    appendAiChatMessage("user", msg);
    if ($("btnSendAiChat")) $("btnSendAiChat").disabled = true;

    try {
      const payload = {
        message: msg,
        songId: state.project ? state.project.id : "",
        diff: state.diff || "hard",
        curSec: getCurrentTime(),
        project: state.project || null,
      };
      const res = await fetch("/api/assistant/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      const d = await safeReadJson(res);
      if (!d.ok) throw new Error(d.error || "No se pudo consultar al Director IA");

      // Apply live note edits directly into the active chart (with full Undo support!)
      if (d.notesModified && Array.isArray(d.chartNotes) && state.project && state.project.chart) {
        pushUndo();
        state.project.chart.notes[state.diff] = d.chartNotes;
        markCustomDirty(true);
        updateDifficultyPills();
        if (window.ChartEditorPro && window.ChartEditorPro.onProjectLoaded) {
          window.ChartEditorPro.onProjectLoaded(state.project);
        }
      }

      // Apply live settings patches (Modo Ligero, Confeti, % Boyfriend, etc.)
      if (d.settingsPatch && typeof d.settingsPatch === "object") {
        const sp = d.settingsPatch;
        if (sp.perfMode) applyPerfPresetUI(sp.perfMode, false);
        if (sp.particlesTheme && $("selParticlesTheme")) $("selParticlesTheme").value = sp.particlesTheme;
        if (typeof sp.particlesEnabled === "boolean" && $("chkParticles")) $("chkParticles").checked = sp.particlesEnabled;
        if (typeof sp.discoLights === "boolean" && $("chkDisco")) $("chkDisco").checked = sp.discoLights;
        if (typeof sp.cameraDynamics === "boolean" && $("chkCamera")) $("chkCamera").checked = sp.cameraDynamics;
        if (typeof sp.tvHeadEnabled === "boolean" && $("chkTvHead")) $("chkTvHead").checked = sp.tvHeadEnabled;
        if (sp.stage && $("selStage")) $("selStage").value = sp.stage;
        if (sp.bfVocalRatio !== undefined) syncBfRatioUI(sp.bfVocalRatio, false);
      }

      if (typeof d.seekToSec === "number" && state.project) {
        seekTo(d.seekToSec);
      }

      appendAiChatMessage("bot", d.reply || "Listo.", d.quickReplies || []);

      if (d.rebuildSuggested && state.project && state.project.editableStems) {
        await runRebuild(true);
      }
    } catch (err) {
      appendAiChatMessage("bot", `⚠ ${err.message || "Error conectando con Director IA."}`, ["Diagnosticar esta canción"]);
    } finally {
      if ($("btnSendAiChat")) $("btnSendAiChat").disabled = false;
    }
  }

  function syncStudioCharPreviews() {
    if ($("selPlayerChar")) setCharPreviewImg("imgPlayerPrev", $("selPlayerChar").value || "bf");
    if ($("selOpponentChar")) setCharPreviewImg("imgOppPrev", $("selOpponentChar").value || "dad");
    if ($("selGfChar")) setCharPreviewImg("imgGfPrev", $("selGfChar").value || "gf");
  }

  function syncModalCharPreviews() {
    if ($("modSelPlayerChar")) setCharPreviewImg("imgModPlayerPrev", $("modSelPlayerChar").value || "bf");
    if ($("modSelOpponentChar")) setCharPreviewImg("imgModOppPrev", $("modSelOpponentChar").value || "dad");
    if ($("modSelGfChar")) setCharPreviewImg("imgModGfPrev", $("modSelGfChar").value || "gf");
  }

  function renderSkinGallery(role = state.skinGalleryRole) {
    const grid = $("skinGalleryGrid");
    if (!grid) return;
    state.skinGalleryRole = role;
    document.querySelectorAll("#skinGalleryTabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.sgrole === role);
    });
    const list = (state.characters && state.characters[role]) || [];
    const selId = role === "players" ? "selPlayerChar" : (role === "opponents" ? "selOpponentChar" : "selGfChar");
    const curVal = $(selId) ? $(selId).value : "";
    grid.innerHTML = "";
    for (const ch of list) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "skin-card" + (ch.id === curVal ? " active" : "");
      btn.title = `${ch.label} (${ch.id})`;
      btn.innerHTML = `<img src="/api/characters/${encodeURIComponent(ch.id)}/preview?v=${state.charPreviewVer}" alt="${escapeHtml(ch.label)}" loading="lazy" /><span>${escapeHtml(ch.label)}</span>`;
      btn.onclick = () => {
        if ($(selId)) $(selId).value = ch.id;
        syncStudioCharPreviews();
        renderSkinGallery(role);
        showToast(`Skin seleccionada: ${ch.label}. Pulsa "Guardar en FNF" para aplicarla.`);
      };
      grid.appendChild(btn);
    }
  }

  function syncBfRatioUI(rawVal, forceCustom = false) {
    const sel = $("selBfVocalRatio");
    const wrap = $("bfRatioSliderWrap");
    const rng = $("rngBfVocalRatio");
    const lbl = $("lblBfRatioVal");
    if (!sel || !lbl) return;
    const s = String(rawVal == null ? "auto" : rawVal).trim().toLowerCase();
    const presets = {
      auto: "Auto (IA)",
      "100": "100% Boyfriend",
      "80": "80% BF / 20% Rival",
      "65": "65% BF / 35% Rival",
      "50": "50% BF / 50% Rival",
      duet: "Dueto Completo",
    };
    if (!forceCustom && (s in presets)) {
      sel.value = s;
      if (wrap) wrap.classList.add("hidden");
      lbl.textContent = presets[s];
      return;
    }
    const parsed = parseInt(s, 10);
    const num = Number.isFinite(parsed) ? Math.max(0, Math.min(100, parsed)) : 80;
    sel.value = "custom";
    if (rng) rng.value = num;
    if (wrap) wrap.classList.remove("hidden");
    lbl.textContent = `${num}% BF / ${100 - num}% Rival`;
  }

  function readBfRatioValue() {
    const sel = $("selBfVocalRatio");
    if (!sel) return "auto";
    if (sel.value === "custom") {
      const rng = $("rngBfVocalRatio");
      const parsed = parseInt(rng ? rng.value : "80", 10);
      const val = Number.isFinite(parsed) ? Math.max(0, Math.min(100, parsed)) : 80;
      return String(val);
    }
    return sel.value || "auto";
  }

  function applyPerfPresetUI(mode, mutateToggles = true) {
    const clean = ["lite", "balanced", "full"].includes(mode) ? mode : "full";
    state.perfMode = clean;
    document.querySelectorAll("#perfPresetGroup button").forEach((b) => {
      b.classList.toggle("active", b.dataset.perf === clean);
    });
    if (!mutateToggles) return;
    if (clean === "lite") {
      if ($("chkParticles")) $("chkParticles").checked = false;
      if ($("chkDisco")) $("chkDisco").checked = false;
      if ($("chkCamera")) $("chkCamera").checked = false;
      if ($("chkTvHead")) $("chkTvHead").checked = false;
      if ($("selParticlesTheme")) $("selParticlesTheme").value = "off";
      if ($("selStage")) $("selStage").value = "mainStage";
    } else if (clean === "balanced") {
      if ($("chkParticles")) $("chkParticles").checked = true;
      if ($("chkDisco")) $("chkDisco").checked = false;
      if ($("chkCamera")) $("chkCamera").checked = true;
      if ($("selParticlesTheme") && $("selParticlesTheme").value === "off") $("selParticlesTheme").value = "auto";
    } else {
      if ($("chkParticles")) $("chkParticles").checked = true;
      if ($("chkDisco")) $("chkDisco").checked = true;
      if ($("chkCamera")) $("chkCamera").checked = true;
      if ($("chkTvHead")) $("chkTvHead").checked = true;
      if ($("selParticlesTheme") && $("selParticlesTheme").value === "off") $("selParticlesTheme").value = "auto";
    }
  }

  // =========================================================================
  // TERRARIA-STYLE MULTI-STAGE LIVE PROGRESS BANNER (PINNED ON PC & MOBILE)
  // =========================================================================
  function computeTerrariaStep(pct, stageText = "") {
    const low = String(stageText || "").toLowerCase();
    if (low.includes("subiendo") || low.includes("descargando") || pct < 8) return 1;
    if (low.includes("pista") || low.includes("demucs") || low.includes("separ") || pct < 46) return 2;
    if (low.includes("ritmo") || low.includes("bpm") || low.includes("neural") || pct < 56) return 3;
    if (low.includes("letra") || low.includes("lrclib") || low.includes("whisper") || pct < 70) return 4;
    if (low.includes("turno") || low.includes("duet") || low.includes("voz") || pct < 80) return 5;
    if (low.includes("flecha") || low.includes("chart") || low.includes("patrón") || pct < 93) return 6;
    return 7;
  }

  function updateTerrariaElapsed() {
    const el = $("jobElapsed");
    if (!el || !state.jobStartMs) return;
    const sec = Math.max(0, Math.floor((Date.now() - state.jobStartMs) / 1000));
    el.textContent = fmtShort(sec);
  }

  function showTerrariaJob(title, stage, pct = 0, stepOverride = null) {
    const banner = $("jobBanner");
    if (!banner) return;
    if (state.jobHideTimer) { clearTimeout(state.jobHideTimer); state.jobHideTimer = null; }
    banner.classList.remove("hidden", "tj-error", "tj-done");
    if (!state.jobStartMs) state.jobStartMs = Date.now();
    if (!state.jobTimer) {
      updateTerrariaElapsed();
      state.jobTimer = setInterval(updateTerrariaElapsed, 1000);
    }
    if (title) state.jobTitleText = title;
    if ($("jobTitle")) $("jobTitle").textContent = state.jobTitleText || "Procesando canción...";
    if ($("jobStage")) $("jobStage").textContent = stage || "Preparando motor IA...";
    const cleanPct = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    if ($("jobPct")) $("jobPct").textContent = `${cleanPct}%`;
    if ($("jobBar")) $("jobBar").style.width = `${Math.max(2, cleanPct)}%`;

    const step = stepOverride || computeTerrariaStep(cleanPct, stage);
    document.querySelectorAll("#jobSteps span[data-tstep]").forEach((sp) => {
      const n = parseInt(sp.dataset.tstep, 10) || 1;
      sp.classList.toggle("done", n < step);
      sp.classList.toggle("active", n === step);
    });
  }

  function finishTerrariaJob(isError, title, stage, hideDelayMs = 3000) {
    const banner = $("jobBanner");
    if (state.jobTimer) { clearInterval(state.jobTimer); state.jobTimer = null; }
    state.jobStartMs = 0;
    if (!banner) return;
    banner.classList.remove("hidden", "tj-error", "tj-done");
    banner.classList.add(isError ? "tj-error" : "tj-done");
    if (title && $("jobTitle")) $("jobTitle").textContent = title;
    if (stage && $("jobStage")) $("jobStage").textContent = stage;
    if ($("jobPct")) $("jobPct").textContent = isError ? "Aviso" : "100%";
    if ($("jobBar")) $("jobBar").style.width = "100%";
    document.querySelectorAll("#jobSteps span[data-tstep]").forEach((sp) => {
      sp.classList.toggle("done", !isError);
      sp.classList.remove("active");
    });
    if (hideDelayMs > 0) {
      state.jobHideTimer = setTimeout(() => {
        if (!state.activeJobId) banner.classList.add("hidden");
      }, hideDelayMs);
    }
  }

  function xhrUploadBinary(url, file, headers = {}, onProgress = null) {
    return new Promise((resolve, reject) => {
      const xhr = new XMLHttpRequest();
      xhr.open("POST", url, true);
      for (const [k, v] of Object.entries(headers || {})) {
        xhr.setRequestHeader(k, v);
      }
      if (xhr.upload && typeof onProgress === "function") {
        xhr.upload.onprogress = (ev) => {
          if (ev.lengthComputable && ev.total > 0) {
            onProgress(Math.round((ev.loaded / ev.total) * 100), ev.loaded, ev.total);
          }
        };
      }
      xhr.onerror = () => reject(new Error("Error de red al subir el archivo. Verifica tu conexión o que el servidor siga abierto."));
      xhr.ontimeout = () => reject(new Error("Tiempo de espera agotado al subir el archivo."));
      xhr.onload = () => {
        const raw = (xhr.responseText || "").trim();
        if (!raw || raw.startsWith("<")) {
          if (state.runtime && state.runtime.isCloud) {
            reject(new Error(`La sesión de Google Colab se desconectó (HTTP ${xhr.status}). Toca ▶ Play en Colab y vuelve a abrir el enlace.`));
          } else {
            reject(new Error(`Respuesta inesperada del servidor al subir (HTTP ${xhr.status}).`));
          }
          return;
        }
        try {
          const data = JSON.parse(raw);
          if (xhr.status >= 400 || !data.ok) {
            reject(new Error(data.error || `Error HTTP ${xhr.status}`));
          } else {
            resolve(data);
          }
        } catch (_) {
          reject(new Error(`Respuesta inválida del servidor (HTTP ${xhr.status}).`));
        }
      };
      xhr.send(file);
    });
  }

  function renderMiMusica() {
    const box = $("miMusicaList");
    $("filesCountBadge").textContent = state.miMusica.length;
    const q = state.sidebarQuery.trim().toLowerCase();
    const list = q ? state.miMusica.filter((f) => f.filename.toLowerCase().includes(q)) : state.miMusica;

    if (!list.length) {
      box.innerHTML = `<div class="empty-hint">${q ? "Sin resultados en Mi Musica/." : "Pega tus canciones en <code>Mi Musica/</code> o arrástralas arriba."}</div>`;
      return;
    }
    box.innerHTML = "";
    for (const f of list) {
      const row = document.createElement("div");
      row.className = "file-item";
      row.innerHTML = `<span class="file-name" title="${escapeHtml(f.filename)}">${escapeHtml(f.filename)}</span><button class="btn-mini">Importar</button>`;
      row.querySelector("button").onclick = () => openImportModal(f.filename);
      box.appendChild(row);
    }
  }

  function syncMobileDockState() {
    const isCloud = Boolean(state.runtime && state.runtime.isCloud);
    const mobSave = $("btnMobSave");
    const mobAnd = $("btnMobAndroid");
    if (mobSave) {
      mobSave.classList.toggle("hidden", isCloud);
      mobSave.disabled = Boolean($("btnSaveMod") && $("btnSaveMod").disabled);
    }
    if (mobAnd) {
      mobAnd.classList.toggle("pulse-cloud", isCloud);
    }
  }

  function renderModSongs() {
    const box = $("modSongList");
    $("modCountBadge").textContent = state.modSongs.length;
    if ($("mobSongCount")) $("mobSongCount").textContent = state.modSongs.length;
    const q = state.sidebarQuery.trim().toLowerCase();
    const list = q
      ? state.modSongs.filter((s) => (s.title || "").toLowerCase().includes(q) || (s.artist || "").toLowerCase().includes(q))
      : state.modSongs;

    if (!list.length) {
      box.innerHTML = `<div class="empty-hint">${q ? "Sin coincidencias." : "Todavía no hay canciones instaladas."}</div>`;
      return;
    }
    box.innerHTML = "";
    list.forEach((s) => {
      const realIdx = state.modSongs.findIndex((x) => x.id === s.id);
      const card = document.createElement("div");
      card.className = "song-item" + (state.project && state.project.id === s.id ? " active" : "");
      const tvBadge = s.hasVideo ? `<span class="tag-mini tag-tv">TV</span>` : "";
      const diffBadge = s.hasErect ? `<span class="tag-mini">5D</span>` : `<span class="tag-mini">3D</span>`;
      card.innerHTML = `
        <div class="song-info">
          <div class="song-name" title="${escapeHtml(s.title)}">${escapeHtml(s.title)}</div>
          <div class="song-sub">
            <span>${Math.round(s.bpm)} BPM · ${s.hardNotes}n</span>
            ${diffBadge}${tvBadge}
          </div>
        </div>
        <div class="song-actions">
          <button class="mini-act" data-act="up" title="Subir en la Week">↑</button>
          <button class="mini-act" data-act="down" title="Bajar en la Week">↓</button>
          <button class="mini-act del" data-act="del" title="Quitar del mod">✕</button>
        </div>
      `;
      card.onclick = (e) => {
        const btn = e.target.closest("button");
        if (btn) {
          e.stopPropagation();
          const act = btn.dataset.act;
          if (act === "up" && realIdx > 0) reorderSongs(realIdx, realIdx - 1);
          if (act === "down" && realIdx < state.modSongs.length - 1) reorderSongs(realIdx, realIdx + 1);
          if (act === "del") confirmDeleteSong(s);
          return;
        }
        openProject(s.id);
      };
      box.appendChild(card);
    });
  }

  async function reorderSongs(fromIdx, toIdx) {
    const ids = state.modSongs.map((s) => s.id);
    const [moved] = ids.splice(fromIdx, 1);
    ids.splice(toIdx, 0, moved);
    const res = await fetch("/api/mod/reorder", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ songs: ids }),
    });
    const d = await res.json();
    if (d.ok) { state.modSongs = d.modSongs; renderModSongs(); showToast("Orden de la Week actualizado."); }
  }

  async function confirmDeleteSong(song) {
    if (!confirm(`¿Quitar "${song.title}" del mod de Friday Night Funkin'?`)) return;
    const res = await fetch(`/api/mod/songs/${encodeURIComponent(song.id)}`, { method: "DELETE" });
    const d = await res.json();
    if (d.ok) {
      if (state.project && state.project.id === song.id) {
        stopAudio();
        state.project = null;
        $("editorBody").classList.add("hidden");
        $("emptyState").classList.remove("hidden");
      }
      state.modSongs = d.modSongs;
      renderModSongs();
      showToast(`"${song.title}" quitada del mod.`);
    }
  }

  async function openProject(songId) {
    stopAudio();
    try {
      const res = await fetch(`/api/projects/${encodeURIComponent(songId)}`);
      const d = await res.json();
      if (!d.ok) throw new Error(d.error || "Error cargando proyecto");
      state.project = d.project;
      state.playOffset = 0;
      state.selectedSecIdx = 0;
      state.undoStack = [];
      markCustomDirty(false);
      applyProjectToUI();
      renderModSongs();
      await loadProjectAudio(songId);
    } catch (err) {
      showToast(err.message, true);
    }
  }

  function setDifficulty(diff) {
    if (!ALL_DIFFS.includes(diff)) return;
    state.diff = diff;
    document.querySelectorAll("#diffTabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.diff === diff);
    });
    updateDifficultyPills();
    if (window.ChartEditorPro && window.ChartEditorPro.onDifficultyChange) {
      window.ChartEditorPro.onDifficultyChange(diff);
    }
  }

  function setWorkspaceView(view) {
    if (!["studio", "chart", "playlists"].includes(view)) view = "studio";
    state.workspaceView = view;
    document.querySelectorAll("#workspaceNav button").forEach((b) => {
      b.classList.toggle("active", b.dataset.view === view);
    });
    document.querySelectorAll("#mobileBottomDock [data-mobview]").forEach((b) => {
      b.classList.toggle("active", b.dataset.mobview === view);
    });
    const hasProj = Boolean(state.project);
    $("emptyState").classList.toggle("hidden", view !== "studio" || hasProj);
    $("editorBody").classList.toggle("hidden", view !== "studio" || !hasProj);
    $("chartProWorkspace").classList.toggle("hidden", view !== "chart");
    $("playlistsWorkspace").classList.toggle("hidden", view !== "playlists");
    const row2 = document.querySelector(".topbar-row2");
    if (row2) row2.classList.toggle("hidden", view === "playlists");

    if (view === "chart") {
      if ($("ceNoSongState")) $("ceNoSongState").classList.toggle("hidden", hasProj);
      if ($("ceActiveShell")) $("ceActiveShell").classList.toggle("hidden", !hasProj);
      if (window.ChartEditorPro && window.ChartEditorPro.onOpen) window.ChartEditorPro.onOpen();
    } else if (view === "playlists") {
      if (window.PlaylistsUI && window.PlaylistsUI.onOpen) window.PlaylistsUI.onOpen();
    }
  }

  function applyProjectToUI() {
    const p = state.project;
    if (!p) return;
    setWorkspaceView(state.workspaceView);

    $("activeSongTitle").textContent = p.title;
    $("pillBpm").textContent = `${p.bpm} BPM`;
    $("pillDur").textContent = fmtShort(p.duration);
    $("timeTotal").textContent = fmtTime(p.duration);

    const has5 = Boolean(p.chart && p.chart.notes && p.chart.notes.erect && p.chart.notes.nightmare);
    $("pillEngine").textContent = has5
      ? (p.effectiveSource === "melody" ? "IA v10.0 · Puro Ritmo" : "IA v10.0 · 5 Dificultades")
      : "IA anterior · Pulsa Re-analizar";

    const ai = p.analysisInfo || {};
    const vCnt = ai.detectedVoices ?? (p.effectiveSource === "melody" ? 0 : 1);
    $("pillVoices").textContent = p.effectiveSource === "melody"
      ? `Electrónica (${Math.round((ai.electronicScore || 0.7) * 100)}%)`
      : (ai.rapBattleMode ? `Rap 1v1 (${vCnt} voces)` : (vCnt >= 2 ? `${vCnt} voces` : "1 voz"));
    const dropCnt = (p.sections || []).filter((s) => s.type === "disco" || s.type === "strobe").length;
    $("pillDrops").textContent = `${dropCnt} drops`;
    const burstCnt = (p.fastBursts || []).length;
    $("pillBursts").textContent = `${burstCnt} ráfagas`;

    const canEdit = Boolean(p.editableStems);
    $("btnUpgradeAI").disabled = !canEdit;
    $("btnQuickPreview").disabled = !canEdit;
    $("btnSaveMod").disabled = !canEdit;
    syncMobileDockState();

    const cfg = p.settings || {};
    $("inpTitle").value = p.title || "";
    updateTitleCounter();
    $("inpArtist").value = p.artist || "";
    $("inpBpm").value = p.bpm || 120;
    $("selChartSource").value = cfg.chartSource || "auto";
    $("selStage").value = cfg.stage || "mainStageErect";
    if ($("selPlayerChar")) $("selPlayerChar").value = cfg.playerChar || "bf";
    if ($("selOpponentChar")) $("selOpponentChar").value = cfg.opponentChar || "dad";
    if ($("selGfChar")) $("selGfChar").value = cfg.gfChar || "gf";
    syncStudioCharPreviews();
    if ($("skinGalleryBox") && !$("skinGalleryBox").classList.contains("hidden")) {
      renderSkinGallery(state.skinGalleryRole);
    }
    syncBfRatioUI(cfg.bfVocalRatio || "auto");
    syncVoiceMixUI(cfg.voiceMixMode || "original", cfg.bfChromaticId || "rvc_bf_kits", cfg.rivalChromaticId || "auto_rival", cfg.rvcPitchShift || "auto");
    $("selSensitivity").value = cfg.sensitivity || "balanced";
    $("selVoiceMode").value = cfg.voiceMode || "auto";

    const offMs = Number(cfg.syncOffsetMs || 0);
    $("rngSyncOffset").value = offMs;
    $("lblSyncOffset").textContent = `${offMs >= 0 ? "+" : ""}${offMs} ms`;

    const sp = Object.assign({}, DEFAULT_SPEEDS, cfg.scrollSpeed || {}, (p.chart && p.chart.scrollSpeed) || {});
    $("inpSpEasy").value = sp.easy;
    $("inpSpNormal").value = sp.normal;
    $("inpSpHard").value = sp.hard;
    $("inpSpErect").value = sp.erect;
    $("inpSpNightmare").value = sp.nightmare;

    applyPerfPresetUI(cfg.perfMode || "full", false);
    if ($("selParticlesTheme")) $("selParticlesTheme").value = cfg.particlesTheme || "auto";
    if ($("chkParticles")) $("chkParticles").checked = cfg.particlesEnabled !== false;
    $("chkBeatSnap").checked = cfg.beatSnap !== false;
    $("chkDisco").checked = cfg.discoLights !== false;
    $("chkCamera").checked = cfg.cameraDynamics !== false;
    $("chkChords").checked = cfg.hardChords !== false;
    $("chkMirror").checked = cfg.duetMirror !== false;
    $("chkShowTimer").checked = cfg.showTimer !== false;
    $("chkShowSubs").checked = cfg.showSubtitles !== false;
    $("chkTvHead").checked = cfg.tvHeadEnabled !== false;
    if ($("rngTvOffX")) $("rngTvOffX").value = Number(cfg.tvOffsetX || 0);
    if ($("rngTvOffY")) $("rngTvOffY").value = Number(cfg.tvOffsetY || 0);
    if ($("rngTvScale")) $("rngTvScale").value = Number(cfg.tvScaleMult || 1.0);
    loadTvCalibForChar(cfg.opponentChar || "dad");
    syncTvCalibLabels();
    $("inpTrimStart").value = p.trimStart ?? 0;
    $("inpTrimEnd").value = p.trimEnd ?? p.duration;

    // Populate Banner & TV-Head tab
    const b = p.banner || {};
    $("inpBannerTitle").value = b.title || p.title || "";
    $("inpBannerSub").value = b.subtitle || p.artist || "MI MÚSICA";
    $("inpColorPrimary").value = b.primaryColor || "#3b82f6";
    $("inpColorSecondary").value = b.secondaryColor || "#00e5ff";
    $("imgBannerPreview").src = `/api/projects/${encodeURIComponent(p.id)}/banner?v=${Date.now()}`;
    $("inpTvUrl").value = p.sourceUrl || "";
    updateTvStatusUI(Boolean(p.hasVideo));

    // Populate Exact Synced Lyrics tab
    $("txtLyricsLrc").value = p.lrcText || "";
    updateLyricsSourceBadge(p.lyricsSource, (p.syncedLyrics || []).length);

    // Populate AI Director controls
    const dir = cfg.aiDirectives || {};
    $("selDirDuet").value = dir.duetFrequency || "auto";
    $("selDirLead").value = dir.leadSinger || "auto";
    $("selDirChords").value = dir.chordDensity || "normal";
    $("selDirHolds").value = dir.holdStyle || "auto";
    $("selDirPattern").value = dir.patternStyle || "official";
    const dens = Number(dir.noteDensity || 1.0);
    $("rngDirDensity").value = dens;
    $("lblDirDensity").textContent = `${dens.toFixed(2)}x`;
    $("txtDirPrompt").value = dir.prompt || "";
    renderAppliedDirectives(p.appliedDirectives || []);
    if (window.ChartEditorPro && window.ChartEditorPro.onProjectLoaded) {
      window.ChartEditorPro.onProjectLoaded(p);
    }

    state.selectedRange = null;
    updateDifficultyPills();
    updateSectionInspector();
    updateRangeTargetLabel();
  }

  function updateTitleCounter() {
    const el = $("lblTitleCount");
    if (!el) return;
    const len = ($("inpTitle").value || "").trim().length;
    el.textContent = `${len}/24`;
    el.classList.toggle("over", len > 24);
  }

  function updateTvStatusUI(hasVid) {
    const pill = $("lblTvStatus");
    const rmBtn = $("btnRemoveTvVideo");
    if (pill) {
      pill.textContent = hasVid ? "Video activo" : "Sin video";
      pill.classList.toggle("active", hasVid);
    }
    if (rmBtn) rmBtn.classList.toggle("hidden", !hasVid);
  }

  function updateLyricsSourceBadge(src, count) {
    const el = $("lblLyricsSource");
    if (!el) return;
    const labels = {
      lrclib_synced: `LRCLIB Exacta · ${count} líneas`,
      lrclib_plain: `LRCLIB Alineada · ${count} líneas`,
      manual: `Manual · ${count} líneas`,
      whisper_fallback: `Whisper · ${count} líneas`,
    };
    el.textContent = count > 0 ? (labels[src] || `${count} líneas`) : "Sin letra";
  }

  function renderAppliedDirectives(list) {
    const box = $("appliedDirTags");
    if (!box) return;
    if (!list || !list.length) {
      box.innerHTML = "";
      box.classList.add("hidden");
      return;
    }
    box.innerHTML = list.map((txt) => `<span class="applied-tag">✓ ${escapeHtml(txt)}</span>`).join("");
    box.classList.remove("hidden");
  }

  function updateDifficultyPills() {
    if (!state.project || !state.project.chart) return;
    const notesMap = state.project.chart.notes || {};

    // Update note counts inside ALL 5 difficulty tabs
    for (const d of ALL_DIFFS) {
      const el = document.querySelector(`[data-cnt="${d}"]`);
      if (el) el.textContent = (notesMap[d] || []).length;
    }

    const notes = notesMap[state.diff] || [];
    const bfSet = new Set();
    const opSet = new Set();
    let bfTotal = 0;
    let holds = 0;
    for (const n of notes) {
      if (n.l && n.l > 0) holds++;
      if (n.d < 4) { bfSet.add(Math.round(n.t)); bfTotal++; }
      else opSet.add(Math.round(n.t));
    }
    let duets = 0;
    for (const t of bfSet) if (opSet.has(t)) duets++;
    const chords = Math.max(0, bfTotal - bfSet.size);

    const sp = (state.project.chart.scrollSpeed && state.project.chart.scrollSpeed[state.diff]) || DEFAULT_SPEEDS[state.diff];

    $("pillNotes").textContent = `${notes.length} notas`;
    $("pillHolds").textContent = `${holds} holds`;
    $("pillDuets").textContent = `${duets} duetos`;
    $("pillChords").textContent = `${chords} acordes`;
    $("pillSpeed").textContent = `${Number(sp).toFixed(2)}x`;

    const liveDiff = $("liveDiffBadge");
    liveDiff.textContent = DIFF_LABELS[state.diff] || state.diff.toUpperCase();
    liveDiff.className = `live-diff-pill diff-${state.diff}`;
    $("noteEditingDiffTag").textContent = `Editando: ${DIFF_LABELS[state.diff]}`;
  }

  function syncSelectionToTime(tSec) {
    const hit = findSectionAt(tSec);
    if (hit) {
      state.selectedSecIdx = hit.idx;
      updateSectionInspector();
      updateRangeTargetLabel();
    }
  }

  function updateSectionInspector() {
    if (!state.project || !state.project.sections || !state.project.sections.length) return;
    state.selectedSecIdx = Math.max(0, Math.min(state.project.sections.length - 1, state.selectedSecIdx));
    const sec = state.project.sections[state.selectedSecIdx];
    $("inspRange").textContent = `#${state.selectedSecIdx + 1} · ${fmtTime(sec.t0)} → ${fmtTime(sec.t1)} (${(sec.t1 - sec.t0).toFixed(1)}s)`;
    $("inspIntensity").value = String(sec.intensity ?? 1);
    document.querySelectorAll("#inspTypeBtns button").forEach((b) => {
      b.classList.toggle("active", b.dataset.type === sec.type);
    });
  }

  function collectSettingsPayload(extra = {}) {
    const p = state.project;
    return {
      title: $("inpTitle").value.trim() || p.title,
      artist: $("inpArtist").value.trim() || "Mi Música",
      bpm: parseFloat($("inpBpm").value) || p.bpm,
      trimStart: parseFloat($("inpTrimStart").value) || 0,
      trimEnd: parseFloat($("inpTrimEnd").value) || p.totalDuration || p.duration,
      sections: p.sections,
      settings: {
        stage: $("selStage").value,
        playerChar: $("selPlayerChar") ? $("selPlayerChar").value : "bf",
        opponentChar: $("selOpponentChar") ? $("selOpponentChar").value : "dad",
        gfChar: $("selGfChar") ? $("selGfChar").value : "gf",
        bfVocalRatio: readBfRatioValue(),
        voiceMixMode: $("selVoiceMixMode") ? $("selVoiceMixMode").value : "original",
        bfChromaticId: $("selBfChromatic") ? $("selBfChromatic").value : "rvc_bf_kits",
        rivalChromaticId: $("selRivalChromatic") ? $("selRivalChromatic").value : "auto_rival",
        rvcPitchShift: $("selRvcPitch") ? $("selRvcPitch").value : "auto",
        perfMode: state.perfMode || "full",
        particlesEnabled: $("chkParticles") ? $("chkParticles").checked : true,
        particlesTheme: $("selParticlesTheme") ? $("selParticlesTheme").value : "auto",
        chartSource: $("selChartSource").value,
        sensitivity: $("selSensitivity").value,
        voiceMode: $("selVoiceMode").value,
        syncOffsetMs: parseInt($("rngSyncOffset").value, 10) || 0,
        beatSnap: $("chkBeatSnap").checked,
        hardChords: $("chkChords").checked,
        duetMirror: $("chkMirror").checked,
        discoLights: $("chkDisco").checked,
        cameraDynamics: $("chkCamera").checked,
        showTimer: $("chkShowTimer").checked,
        showSubtitles: $("chkShowSubs").checked,
        tvHeadEnabled: $("chkTvHead").checked,
        tvOffsetX: $("rngTvOffX") ? (parseInt($("rngTvOffX").value, 10) || 0) : 0,
        tvOffsetY: $("rngTvOffY") ? (parseInt($("rngTvOffY").value, 10) || 0) : 0,
        tvScaleMult: $("rngTvScale") ? (parseFloat($("rngTvScale").value) || 1.0) : 1.0,
        scrollSpeed: {
          easy: parseFloat($("inpSpEasy").value) || 1.9,
          normal: parseFloat($("inpSpNormal").value) || 2.4,
          hard: parseFloat($("inpSpHard").value) || 3.15,
          erect: parseFloat($("inpSpErect").value) || 3.45,
          nightmare: parseFloat($("inpSpNightmare").value) || 3.75,
        },
        aiDirectives: {
          prompt: $("txtDirPrompt").value.trim(),
          duetFrequency: $("selDirDuet").value,
          leadSinger: $("selDirLead").value,
          noteDensity: parseFloat($("rngDirDensity").value) || 1.0,
          chordDensity: $("selDirChords").value,
          holdStyle: $("selDirHolds").value,
          patternStyle: $("selDirPattern").value,
        },
      },
      ...extra,
    };
  }

  function setBfMixProgress(visible, stage = "", pct = 0) {
    const wrap = $("bfMixProgWrap");
    if (!wrap) return;
    wrap.classList.toggle("hidden", !visible);
    if (!visible) return;
    const cleanPct = Math.max(0, Math.min(100, Math.round(Number(pct) || 0)));
    if ($("bfMixProgStage")) $("bfMixProgStage").textContent = stage || "Sintetizando voz cromática...";
    if ($("bfMixProgPct")) $("bfMixProgPct").textContent = `${cleanPct}%`;
    if ($("bfMixProgBar")) $("bfMixProgBar").style.width = `${cleanPct}%`;
  }

  async function runRebuild(chartOnly, extra = {}) {
    if (!state.project) return;
    const prevTime = getCurrentTime();
    const wasPlaying = state.isPlaying;
    stopAudio();

    const vmixNow = $("selVoiceMixMode") ? $("selVoiceMixMode").value : "original";
    const isBfMix = vmixNow !== "original";
    const useAsyncProgress = !chartOnly && !extra.saveCustomNotesOnly;

    $("btnQuickPreview").disabled = true;
    $("btnSaveMod").disabled = true;
    $("btnUpgradeAI").disabled = true;
    if ($("btnApplyBfMix")) $("btnApplyBfMix").disabled = true;
    syncMobileDockState();

    const jobTitle = isBfMix
      ? `Sintetizando Boyfriend Mix: ${state.project.title}`
      : `Guardando en FNF: ${state.project.title}`;

    try {
      const payload = collectSettingsPayload({ songId: state.project.id, chartOnly, ...extra });
      let updatedProj = null;

      if (useAsyncProgress) {
        state.jobStartMs = Date.now();
        const initStage = isBfMix
          ? "Iniciando motor cromático Boyfriend Mix..."
          : "Exportando 5 dificultades y pistas OGG...";
        showTerrariaJob(jobTitle, initStage, 6);
        if (isBfMix) setBfMixProgress(true, initStage, 6);

        const res = await fetch("/api/jobs/rebuild", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const startData = await safeReadJson(res);
        if (!startData.ok || !startData.jobId) {
          throw new Error(startData.error || "No se pudo iniciar el guardado");
        }

        // Poll real backend progress until done or error!
        const jid = startData.jobId;
        while (true) {
          await new Promise((r) => setTimeout(r, 350));
          const pr = await fetch(`/api/jobs/${encodeURIComponent(jid)}`, { cache: "no-store" });
          const pd = await safeReadJson(pr);
          if (!pd.ok || !pd.job) throw new Error(pd.error || "Trabajo interrumpido");
          const jb = pd.job;
          const pct = Number(jb.percent || 0);
          const stg = jb.stage || "Procesando...";
          showTerrariaJob(jobTitle, stg, pct);
          if (isBfMix) setBfMixProgress(true, stg, pct);
          if (jb.status === "done") {
            updatedProj = jb.project;
            finishTerrariaJob(false, isBfMix ? "¡Boyfriend Mix listo!" : "¡Guardado en FNF!", stg, 3200);
            if (isBfMix) {
              setBfMixProgress(true, "✅ ¡Listo! Pulsa ▶ Reproducir para escucharlo.", 100);
              setTimeout(() => setBfMixProgress(false), 3600);
            }
            break;
          }
          if (jb.status === "error") {
            finishTerrariaJob(true, "Error al procesar", jb.error || stg, 5500);
            setBfMixProgress(false);
            throw new Error(jb.error || stg);
          }
        }
      } else {
        showToast(
          extra.saveCustomNotesOnly
            ? "Guardando tus notas manuales en FNF..."
            : "Recalculando las 5 dificultades (Easy → Nightmare)..."
        );
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/rebuild`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify(payload),
        });
        const d = await safeReadJson(res);
        if (!d.ok) throw new Error(d.error || "Error al regenerar");
        updatedProj = d.project;
      }

      if (updatedProj) {
        state.project = updatedProj;
        markCustomDirty(false);
        applyProjectToUI();
        if (updatedProj.audioReloaded) await loadProjectAudio(state.project.id);
        state.playOffset = Math.min(prevTime, Math.max(0, state.project.duration - 0.1));
        if (wasPlaying) startAudio(state.playOffset);
      }
      if (!chartOnly || extra.saveCustomNotesOnly) {
        await refreshStatus();
        showToast(
          isBfMix
            ? "✅ ¡BF Mix listo! Pulsa ▶ Reproducir para escucharlo o F5 en FNF."
            : "✅ Guardado (Easy → Nightmare) en mods/MiMusica. Pulsa F5 en FNF."
        );
      } else {
        showToast("⚡ Vista previa de las 5 dificultades lista. Pulsa '💾 Guardar en FNF'.");
      }
    } catch (err) {
      setBfMixProgress(false);
      showToast(err.message || "Error al guardar", true);
    } finally {
      const can = Boolean(state.project && state.project.editableStems);
      $("btnQuickPreview").disabled = !can;
      $("btnSaveMod").disabled = !can;
      $("btnUpgradeAI").disabled = !can;
      if ($("btnApplyBfMix")) $("btnApplyBfMix").disabled = !can;
      syncMobileDockState();
    }
  }

  async function runReanalyzeAI() {
    if (!state.project || !state.project.editableStems) return;
    stopAudio();
    const payload = collectSettingsPayload({ songId: state.project.id });
    const res = await fetch("/api/jobs/reanalyze", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    const d = await res.json();
    if (!d.ok) { showToast(d.error || "Error iniciando IA v5", true); return; }
    pollJob(d.jobId);
  }

  // =========================================================================
  // IMPORT & UPLOAD (LOCAL FILE / MULTI-FILE BATCH / YOUTUBE / MODDER STEMS)
  // =========================================================================
  function closeMobileDrawerGlobal() {
    if ($("appSidebar")) $("appSidebar").classList.remove("mobile-open");
    if ($("sidebarBackdrop")) $("sidebarBackdrop").classList.add("hidden");
  }

  function resetModderStemsUI() {
    state.modderToken = "";
    state.modderStems = { inst: null, bf: null, opp: null };
    const defaults = {
      inst: { slot: "slotStemInst", lbl: "lblStemInst", txt: "Opcional · Toca para elegir" },
      bf:   { slot: "slotStemBf",   lbl: "lblStemBf",   txt: "Recomendado · Toca para elegir" },
      opp:  { slot: "slotStemOpp",  lbl: "lblStemOpp",  txt: "Recomendado · Toca para elegir" },
    };
    for (const cfg of Object.values(defaults)) {
      if ($(cfg.slot)) $(cfg.slot).classList.remove("loaded", "uploading");
      if ($(cfg.lbl)) $(cfg.lbl).textContent = cfg.txt;
    }
  }

  function syncModFileSlotUI() {
    const slot = $("slotModFile");
    const titleEl = $("lblModFileTitle");
    const subEl = $("lblModFileSub");
    if (!slot || !titleEl || !subEl) return;
    const batch = (state.pendingBatchFiles || []).filter(Boolean);
    if (batch.length > 1) {
      slot.classList.remove("uploading");
      slot.classList.add("loaded");
      titleEl.textContent = `✓ ${batch.length} canciones listas para procesar`;
      subEl.textContent = "Toca aquí si quieres cambiar o elegir otros archivos";
    } else if (state.pendingImportFile) {
      slot.classList.remove("uploading");
      slot.classList.add("loaded");
      titleEl.textContent = `✓ ${state.pendingImportFile}`;
      subEl.textContent = "Toca aquí para cambiar el archivo de audio";
    } else {
      slot.classList.remove("loaded", "uploading");
      titleEl.textContent = "Elegir 1 o varios audios (MP3, WAV, OGG, FLAC)";
      subEl.textContent = "Toca aquí o arrastra tu canción — también puedes elegir varios a la vez";
    }
  }

  async function uploadFilesInsideModal(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    const slot = $("slotModFile");
    const titleEl = $("lblModFileTitle");
    const subEl = $("lblModFileSub");
    if (slot) { slot.classList.remove("loaded"); slot.classList.add("uploading"); }
    const uploaded = [];
    try {
      for (let i = 0; i < files.length; i++) {
        const f = files[i];
        if (titleEl) titleEl.textContent = files.length > 1 ? `Subiendo (${i + 1}/${files.length}): ${f.name}` : `Subiendo ${f.name}...`;
        if (subEl) subEl.textContent = "Enviando 0%...";
        const d = await xhrUploadBinary(
          "/api/upload",
          f,
          { "X-Filename": encodeURIComponent(f.name) },
          (pct) => { if (subEl) subEl.textContent = `Subiendo ${pct}%...`; }
        );
        uploaded.push(d.filename);
      }
      await refreshStatus();
      state.pendingBatchFiles = uploaded;
      state.pendingImportFile = uploaded[0] || null;
      if (uploaded.length === 1) {
        $("modInpTitle").value = uploaded[0].replace(/\.[^.]+$/, "");
        if (!$("modInpArtist").value.trim() || $("modInpArtist").value.trim() === "FNF Modder") {
          $("modInpArtist").value = "Mi Música";
        }
      } else if (uploaded.length > 1) {
        $("modInpTitle").value = `(Automático — ${uploaded.length} archivos)`;
        if ($("modBatchNote")) {
          const previewNames = uploaded.slice(0, 4).map((f) => f.replace(/\.[^.]+$/, "")).join(", ");
          const more = uploaded.length > 4 ? ` y ${uploaded.length - 4} más` : "";
          $("modBatchNote").textContent = `📦 Lote de ${uploaded.length} canciones listas: ${previewNames}${more}.`;
        }
      }
      setImportModalMode("file");
      showToast(uploaded.length > 1 ? `✓ ${uploaded.length} audios cargados.` : `✓ Audio cargado: ${uploaded[0]}`);
    } catch (err) {
      if (slot) slot.classList.remove("uploading", "loaded");
      if (titleEl) titleEl.textContent = "⚠ Error al subir — toca para reintentar";
      if (subEl) subEl.textContent = err.message || "Inténtalo de nuevo";
      showToast(err.message || "Error al subir el archivo", true);
    }
  }

  function setImportModalMode(mode) {
    if (!["file", "url", "modder"].includes(mode)) mode = "file";
    state.pendingImportMode = mode;
    document.querySelectorAll("#modImportTabs button").forEach((b) => {
      b.classList.toggle("active", b.dataset.impmode === mode);
    });
    const isFile = mode === "file";
    const isUrl = mode === "url";
    const isModder = mode === "modder";

    if ($("modFileBlock")) $("modFileBlock").classList.toggle("hidden", !isFile);
    if ($("modUrlBlock")) $("modUrlBlock").classList.toggle("hidden", !isUrl);
    if ($("modStemsBlock")) $("modStemsBlock").classList.toggle("hidden", !isModder);
    if ($("modStandardAudioOpts")) $("modStandardAudioOpts").classList.toggle("hidden", isModder);
    if ($("modTvRow")) $("modTvRow").classList.toggle("hidden", !isUrl);

    if (isFile) {
      const batchLen = (state.pendingBatchFiles && state.pendingBatchFiles.length) || 0;
      $("modalImportTitle").textContent = batchLen > 1 ? `Importar lote (${batchLen} canciones)` : "Importar canción local";
      if ($("modalFileLabel")) $("modalFileLabel").classList.add("hidden");
      if ($("modBatchNote")) $("modBatchNote").classList.toggle("hidden", batchLen <= 1);
      if ($("modInpArtist") && $("modInpArtist").value.trim() === "FNF Modder") $("modInpArtist").value = "Mi Música";
      syncModFileSlotUI();
      $("btnConfirmImport").textContent = batchLen > 1 ? `Procesar ${batchLen} canciones en fila` : "Procesar con IA v8.8";
    } else if (isUrl) {
      $("modalImportTitle").textContent = "Importar desde YouTube / URL";
      if ($("modalFileLabel")) $("modalFileLabel").classList.add("hidden");
      if ($("modBatchNote")) $("modBatchNote").classList.add("hidden");
      if ($("modInpArtist") && $("modInpArtist").value.trim() === "FNF Modder") $("modInpArtist").value = "";
      $("btnConfirmImport").textContent = "Descargar e integrar con IA v10.0";
    } else {
      $("modalImportTitle").textContent = "Modo Modder — Pistas separadas (BF / Rival / Inst)";
      if ($("modalFileLabel")) $("modalFileLabel").classList.add("hidden");
      if ($("modBatchNote")) $("modBatchNote").classList.add("hidden");
      if ($("modInpArtist") && (!$("modInpArtist").value.trim() || $("modInpArtist").value.trim() === "Mi Música")) {
        $("modInpArtist").value = "FNF Modder";
      }
      $("btnConfirmImport").textContent = "Generar chart Modder al 100%";
    }
    syncModalCharPreviews();
  }

  function openImportModal(filename) {
    closeMobileDrawerGlobal();
    state.pendingBatchFiles = [filename];
    state.pendingImportFile = filename;
    $("modalFileLabel").textContent = `Archivo: ${filename}`;
    $("modInpTitle").value = filename.replace(/\.[^.]+$/, "");
    $("modInpArtist").value = "Mi Música";
    setImportModalMode("file");
    $("importModal").classList.remove("hidden");
  }

  function openBatchImportModal(filenames) {
    closeMobileDrawerGlobal();
    const list = (filenames || []).filter(Boolean);
    if (list.length <= 1) {
      if (list[0]) openImportModal(list[0]);
      return;
    }
    state.pendingBatchFiles = list;
    state.pendingImportFile = list[0];
    $("modInpTitle").value = `(Automático — ${list.length} archivos)`;
    $("modInpArtist").value = "Mi Música";
    if ($("modBatchNote")) {
      const previewNames = list.slice(0, 4).map((f) => f.replace(/\.[^.]+$/, "")).join(", ");
      const more = list.length > 4 ? ` y ${list.length - 4} más` : "";
      $("modBatchNote").textContent = `📦 Lote de ${list.length} canciones listas: ${previewNames}${more}. Se procesarán en fila automáticamente con los ajustes de abajo.`;
    }
    setImportModalMode("file");
    $("importModal").classList.remove("hidden");
  }

  function openUrlImportModal(initialUrl = "") {
    closeMobileDrawerGlobal();
    state.pendingImportFile = null;
    state.pendingBatchFiles = [];
    $("urlPreviewCard").classList.add("hidden");
    $("urlProbeStatus").classList.add("hidden");
    $("modInpUrl").value = (initialUrl || "").trim();
    $("modInpTitle").value = "";
    $("modInpArtist").value = "";
    setImportModalMode("url");
    $("importModal").classList.remove("hidden");
    if ($("modInpUrl").value) {
      probeUrlInModal($("modInpUrl").value);
    } else {
      setTimeout(() => $("modInpUrl").focus(), 40);
    }
  }

  function openModderImportModal() {
    closeMobileDrawerGlobal();
    state.pendingImportFile = null;
    state.pendingBatchFiles = [];
    resetModderStemsUI();
    $("modInpTitle").value = "";
    $("modInpArtist").value = "FNF Modder";
    setImportModalMode("modder");
    $("importModal").classList.remove("hidden");
  }

  async function uploadModderStem(role, file) {
    if (!file) return;
    const slotMap = {
      inst: { slot: "slotStemInst", lbl: "lblStemInst" },
      bf:   { slot: "slotStemBf",   lbl: "lblStemBf" },
      opp:  { slot: "slotStemOpp",  lbl: "lblStemOpp" },
    };
    const ui = slotMap[role];
    if (!ui) return;
    if (!state.modderToken) {
      state.modderToken = `mod_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 7)}`;
    }
    const slotEl = $(ui.slot);
    const lblEl = $(ui.lbl);
    if (slotEl) { slotEl.classList.remove("loaded"); slotEl.classList.add("uploading"); }
    if (lblEl) lblEl.textContent = "Subiendo 0%...";

    try {
      const data = await xhrUploadBinary(
        "/api/modder/upload-stem",
        file,
        {
          "X-Filename": encodeURIComponent(file.name),
          "X-Stem-Role": role,
          "X-Modder-Token": state.modderToken,
        },
        (pct) => {
          if (lblEl) lblEl.textContent = `Subiendo ${pct}%...`;
        }
      );
      state.modderToken = data.token || state.modderToken;
      state.modderStems[role] = data.filename || file.name;
      if (slotEl) { slotEl.classList.remove("uploading"); slotEl.classList.add("loaded"); }
      if (lblEl) lblEl.textContent = `✓ ${file.name}`;
      if (!$("modInpTitle").value.trim()) {
        const guess = file.name
          .replace(/\.[^.]+$/, "")
          .replace(/[-_ ]*(voices|vocal|vocals|inst|instrumental|bf|boyfriend|dad|opp|opponent|rival)[-_ ]*/ig, " ")
          .replace(/\s+/g, " ")
          .trim();
        if (guess) $("modInpTitle").value = guess;
      }
      showToast(`Pista ${role.toUpperCase()} cargada: ${file.name}`);
    } catch (err) {
      if (slotEl) slotEl.classList.remove("uploading", "loaded");
      if (lblEl) lblEl.textContent = "⚠ Error — toca para reintentar";
      showToast(err.message || "Error subiendo pista Modder", true);
    }
  }

  async function safeReadJson(res) {
    const raw = await res.text();
    const trimmed = (raw || "").trim();
    if (!trimmed || trimmed.startsWith("<")) {
      const code = res ? res.status : 0;
      if (state.runtime && state.runtime.isCloud) {
        throw new Error(
          `La sesión de Google Colab se desconectó o el túnel expiró (HTTP ${code || "HTML"}). ` +
          `Vuelve a la pestaña de Colab, toca ▶ Play de nuevo y abre el nuevo enlace verde (no cierres Colab mientras usas el Studio).`
        );
      }
      throw new Error(
        `El servidor devolvió una respuesta inesperada (HTTP ${code || "HTML"}). Verifica que FNF MiMusica Studio siga abierto y recarga la página.`
      );
    }
    try {
      return JSON.parse(trimmed);
    } catch (_) {
      throw new Error(`Respuesta inválida del servidor (HTTP ${res ? res.status : 0}). Inténtalo de nuevo.`);
    }
  }

  async function probeUrlInModal(rawUrl) {
    const u = (rawUrl || $("modInpUrl").value || "").trim();
    if (!u) return;
    const st = $("urlProbeStatus");
    st.textContent = "⏳ Detectando título, artista y duración...";
    st.className = "url-probe-status";
    st.classList.remove("hidden");
    $("urlPreviewCard").classList.add("hidden");
    $("btnProbeUrl").disabled = true;
    try {
      const res = await fetch("/api/url/probe", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ url: u }),
      });
      const d = await safeReadJson(res);
      if (!d.ok) throw new Error(d.error || "No se pudo detectar el enlace");
      const info = d.info;
      $("modInpUrl").value = info.url || u;
      $("modInpTitle").value = info.title || "";
      $("modInpArtist").value = info.artist || "Mi Música";
      $("urlPrevTitle").textContent = info.title || "Audio detectado";
      const durLbl = info.duration > 0 ? ` · ${fmtShort(info.duration)}` : "";
      $("urlPrevSub").textContent = `${info.extractor || "Web"}${durLbl} · ${info.artist || ""}`;
      if (info.thumbnail) {
        $("urlThumb").src = info.thumbnail;
        $("urlThumb").classList.remove("hidden");
      } else {
        $("urlThumb").classList.add("hidden");
      }
      $("urlPreviewCard").classList.remove("hidden");
      st.classList.add("hidden");
    } catch (err) {
      st.textContent = `⚠ ${err.message}`;
      st.className = "url-probe-status error";
    } finally {
      $("btnProbeUrl").disabled = false;
    }
  }

  async function uploadFiles(fileList) {
    const files = Array.from(fileList || []).filter(Boolean);
    if (!files.length) return;
    closeMobileDrawerGlobal();
    window.scrollTo({ top: 0, behavior: "smooth" });
    state.jobStartMs = Date.now();
    const uploaded = [];
    const total = files.length;

    try {
      for (let i = 0; i < total; i++) {
        const f = files[i];
        const prefix = total > 1 ? `(${i + 1}/${total}) ` : "";
        showTerrariaJob(
          `Subiendo ${prefix}${f.name}`,
          `Enviando audio al servidor... 0%`,
          Math.max(2, Math.round((i / total) * 100)),
          1
        );
        const d = await xhrUploadBinary(
          "/api/upload",
          f,
          { "X-Filename": encodeURIComponent(f.name) },
          (pct) => {
            const overall = Math.round(((i + pct / 100) / total) * 100);
            showTerrariaJob(
              `Subiendo ${prefix}${f.name}`,
              `Subiendo archivo (${pct}%) — no cierres la pestaña...`,
              overall,
              1
            );
          }
        );
        uploaded.push(d.filename);
      }
      finishTerrariaJob(false, "¡Audio subido!", `${uploaded.length} archivo(s) listo(s) para procesar`, 900);
      await refreshStatus();
      if (uploaded.length === 1) openImportModal(uploaded[0]);
      else if (uploaded.length > 1) openBatchImportModal(uploaded);
    } catch (err) {
      finishTerrariaJob(true, "Error al subir audio", err.message || "Error al subir el archivo", 6500);
      showToast(err.message || "Error al subir el archivo", true);
    }
  }

  function uploadFile(file) {
    return uploadFiles(file ? [file] : []);
  }

  async function startNextBatchSong() {
    if (!state.batchQueue.length) {
      state.batchSettings = null;
      state.batchTotal = 0;
      state.batchIndex = 0;
      return false;
    }
    const nextFile = state.batchQueue.shift();
    state.batchIndex += 1;
    const baseTitle = nextFile.replace(/\.[^.]+$/, "");
    const label = state.batchTotal > 1
      ? `[${state.batchIndex}/${state.batchTotal}] ${baseTitle}`
      : baseTitle;
    state.jobStartMs = Date.now();
    showTerrariaJob(`Procesando ${label}`, "Iniciando motor IA v10.0...", 4, 1);

    try {
      const res = await fetch("/api/jobs/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: nextFile,
          title: baseTitle,
          artist: (state.batchSettings && state.batchSettings._artist) || "Mi Música",
          settings: state.batchSettings || {},
        }),
      });
      const d = await safeReadJson(res);
      if (!d.ok) throw new Error(d.error || "No se pudo iniciar la canción del lote");
      pollJob(d.jobId, label);
      return true;
    } catch (err) {
      finishTerrariaJob(true, `Error en ${label}`, err.message || "Error iniciando lote", 6500);
      showToast(err.message || "Error iniciando canción del lote", true);
      return false;
    }
  }

  async function confirmImport() {
    closeMobileDrawerGlobal();
    const perfMode = $("modSelPerfMode") ? $("modSelPerfMode").value : "full";
    const partTheme = $("modSelParticlesTheme") ? $("modSelParticlesTheme").value : "auto";
    const isLite = perfMode === "lite";
    const commonSettings = {
      chartSource: $("modSelSource") ? $("modSelSource").value : "auto",
      voiceMode: $("modSelVoice") ? $("modSelVoice").value : "auto",
      bfVocalRatio: $("modSelBfRatio") ? $("modSelBfRatio").value : "auto",
      voiceMixMode: $("modSelVoiceMixMode") ? $("modSelVoiceMixMode").value : "original",
      processingMode: $("modSelProcMode") ? $("modSelProcMode").value : "balanced",
      perfMode,
      particlesEnabled: !isLite && partTheme !== "off",
      particlesTheme: isLite ? "off" : partTheme,
      stage: isLite ? "mainStage" : ($("modSelStage") ? $("modSelStage").value : "mainStageErect"),
      playerChar: $("modSelPlayerChar") ? $("modSelPlayerChar").value : "bf",
      opponentChar: $("modSelOpponentChar") ? $("modSelOpponentChar").value : "dad",
      gfChar: $("modSelGfChar") ? $("modSelGfChar").value : "gf",
      discoLights: isLite ? false : ($("modChkDisco") ? $("modChkDisco").checked : true),
      cameraDynamics: !isLite,
      tvHeadEnabled: isLite ? false : ($("modChkVideo") ? $("modChkVideo").checked : true),
    };

    try {
      if (state.pendingImportMode === "modder") {
        if (!state.modderToken || (!state.modderStems.bf && !state.modderStems.opp)) {
          showToast("Sube primero al menos la pista de Voz Boyfriend o Voz Rival.", true);
          return;
        }
        const mTitle = $("modInpTitle").value.trim() || "Mi Mod FNF";
        const mArtist = $("modInpArtist").value.trim() || "FNF Modder";
        $("importModal").classList.add("hidden");
        window.scrollTo({ top: 0, behavior: "smooth" });
        state.jobStartMs = Date.now();
        showTerrariaJob(`Modo Modder: ${mTitle}`, "Alineando pistas separadas (BF / Rival / Inst)...", 6, 2);
        const res = await fetch("/api/jobs/process-modder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            token: state.modderToken,
            title: mTitle,
            artist: mArtist,
            settings: commonSettings,
          }),
        });
        const d = await safeReadJson(res);
        if (!d.ok) {
          finishTerrariaJob(true, "Error Modo Modder", d.error || "No se pudo procesar", 6500);
          showToast(d.error || "No se pudo iniciar el Modo Modder", true);
          return;
        }
        resetModderStemsUI();
        pollJob(d.jobId, `Modo Modder: ${mTitle}`);
        return;
      }

      if (state.pendingImportMode === "url") {
        const url = $("modInpUrl").value.trim();
        if (!url) { showToast("Pega una URL de YouTube válida primero.", true); return; }
        const uTitle = $("modInpTitle").value.trim() || "Descarga de YouTube";
        $("importModal").classList.add("hidden");
        $("inpUrlQuick").value = "";
        window.scrollTo({ top: 0, behavior: "smooth" });
        state.jobStartMs = Date.now();
        showTerrariaJob(uTitle, "Descargando audio, portada y video desde YouTube...", 4, 1);
        const res = await fetch("/api/jobs/process-url", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url,
            title: $("modInpTitle").value.trim(),
            artist: $("modInpArtist").value.trim(),
            settings: commonSettings,
            downloadVideo: !isLite && $("modChkVideo").checked,
          }),
        });
        const d = await safeReadJson(res);
        if (!d.ok) {
          finishTerrariaJob(true, "Error de YouTube", d.error || "No se pudo iniciar la descarga", 7500);
          showToast(d.error || "No se pudo iniciar la descarga", true);
          return;
        }
        showToast("Descargando audio, portada y video desde YouTube...");
        pollJob(d.jobId, uTitle);
        return;
      }

      // Multi-file sequential batch mode!
      if (state.pendingBatchFiles && state.pendingBatchFiles.length > 1) {
        $("importModal").classList.add("hidden");
        window.scrollTo({ top: 0, behavior: "smooth" });
        state.batchQueue = state.pendingBatchFiles.slice();
        state.batchTotal = state.batchQueue.length;
        state.batchIndex = 0;
        state.batchSettings = Object.assign({}, commonSettings, {
          _artist: $("modInpArtist").value.trim() || "Mi Música",
        });
        state.pendingBatchFiles = [];
        await startNextBatchSong();
        return;
      }

      if (!state.pendingImportFile) {
        showToast("Sube o selecciona primero un archivo de audio.", true);
        return;
      }
      const sTitle = $("modInpTitle").value.trim() || state.pendingImportFile.replace(/\.[^.]+$/, "");
      $("importModal").classList.add("hidden");
      window.scrollTo({ top: 0, behavior: "smooth" });
      state.jobStartMs = Date.now();
      showTerrariaJob(sTitle, "Iniciando motor IA v10.0...", 4, 1);
      const res = await fetch("/api/jobs/process", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          filename: state.pendingImportFile,
          title: sTitle,
          artist: $("modInpArtist").value.trim() || "Mi Música",
          settings: commonSettings,
        }),
      });
      const d = await safeReadJson(res);
      if (!d.ok) {
        finishTerrariaJob(true, "Error al iniciar", d.error || "No se pudo iniciar", 6500);
        showToast(d.error || "No se pudo iniciar", true);
        return;
      }
      pollJob(d.jobId, sTitle);
    } catch (err) {
      finishTerrariaJob(true, "Error de conexión", err.message || "Error de conexión", 6500);
      showToast(err.message || "Error de conexión con el servidor", true);
    }
  }

  function pollJob(jobId, jobTitle = null) {
    state.activeJobId = jobId;
    if (!state.jobStartMs) state.jobStartMs = Date.now();
    showTerrariaJob(jobTitle || state.jobTitleText || "Procesando canción...", "Conectando con motor IA...", 5);
    const tick = async () => {
      try {
        const res = await fetch(`/api/jobs/${jobId}`, { cache: "no-store" });
        const d = await res.json();
        if (!d.ok) return;
        const job = d.job;
        const pct = Number(job.percent || 0);
        const stage = job.stage || "Procesando...";
        showTerrariaJob(jobTitle || state.jobTitleText || "Procesando canción...", stage, pct);

        if (job.status === "done") {
          state.activeJobId = null;
          await refreshStatus();
          if (state.batchQueue && state.batchQueue.length > 0) {
            showToast(`✅ [${state.batchIndex}/${state.batchTotal}] lista! Continuando con la siguiente...`);
            await startNextBatchSong();
            return;
          }
          finishTerrariaJob(false, "¡Canción integrada en FNF!", stage, 3200);
          const tot = (state.modSongs || []).length;
          const isMob = Boolean(state.runtime && state.runtime.isCloud) || window.innerWidth <= 920;
          showToast(
            isMob
              ? `✅ ¡Canción lista! (${tot} en tu mod). Toca "＋ Canción" para sumar más o "Android ZIP" para descargar.`
              : `✅ ¡Listo con IA v10.0 (${tot} canciones en tu mod)! Pulsa F5 en FNF.`
          );
          if (job.songId) openProject(job.songId);
          return;
        }
        if (job.status === "error") {
          state.activeJobId = null;
          state.batchQueue = [];
          finishTerrariaJob(true, "Proceso detenido", `⚠ ${job.error || "No se pudo completar el proceso"}`, 10500);
          showToast(job.error || "Error al procesar la canción", true, 10500);
          return;
        }
      } catch (_) {}
      setTimeout(tick, 800);
    };
    tick();
  }

  // =========================================================================
  // SCRUBBER & TIMELINE INTERACTION
  // =========================================================================
  function setupScrubberEvents() {
    const canvas = $("scrubberCanvas");
    const jump = (clientX) => {
      if (!state.project) return;
      const rect = canvas.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (clientX - rect.left) / Math.max(1, rect.width)));
      seekTo(frac * (state.project.duration || 1));
    };
    canvas.addEventListener("mousedown", (e) => {
      state.dragScrub = true;
      jump(e.clientX);
    });
    window.addEventListener("mousemove", (e) => {
      if (state.dragScrub) jump(e.clientX);
    });
  }

  function setupTimelineEvents() {
    const canvas = $("timelineCanvas");
    const xToSec = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      return Math.max(0, Math.min(rect.width, clientX - rect.left)) / rect.width * (state.project.duration || 1);
    };
    const findDividerNear = (clientX) => {
      const rect = canvas.getBoundingClientRect();
      const x = clientX - rect.left;
      const secs = (state.project && state.project.sections) || [];
      const dur = (state.project && state.project.duration) || 1;
      for (let i = 1; i < secs.length; i++) {
        if (Math.abs(x - (secs[i].t0 / dur) * rect.width) <= 7) return i;
      }
      return -1;
    };

    canvas.addEventListener("mousemove", (e) => {
      if (!state.project) return;
      if (state.dragDividerIdx > 0) {
        const t = Math.round(xToSec(e.clientX) * 20) / 20;
        const secs = state.project.sections;
        const prev = secs[state.dragDividerIdx - 1];
        const cur = secs[state.dragDividerIdx];
        const clamped = Math.max(prev.t0 + 0.5, Math.min(cur.t1 - 0.5, t));
        prev.t1 = clamped;
        cur.t0 = clamped;
        updateSectionInspector();
        return;
      }
      canvas.style.cursor = findDividerNear(e.clientX) > 0 ? "ew-resize" : "crosshair";
    });

    canvas.addEventListener("mousedown", (e) => {
      if (!state.project) return;
      const div = findDividerNear(e.clientX);
      if (div > 0) {
        state.dragDividerIdx = div;
        state.selectedSecIdx = div;
        updateSectionInspector();
        return;
      }
      seekTo(xToSec(e.clientX));
    });

    window.addEventListener("mouseup", () => { state.dragDividerIdx = -1; });
  }

  function splitSectionAtCursor() {
    if (!state.project) return;
    const t = Math.round(getCurrentTime() * 20) / 20;
    const hit = findSectionAt(t);
    if (!hit) return;
    const s = hit.sec;
    if (t - s.t0 < 0.6 || s.t1 - t < 0.6) {
      showToast("Coloca el cursor al menos 0.6s dentro de la sección.", true);
      return;
    }
    const nextType = s.type === "opp" ? "bf" : (s.type === "bf" ? "opp" : s.type);
    const newSec = { id: `sec_${Date.now()}`, t0: t, t1: s.t1, type: nextType, intensity: s.intensity };
    s.t1 = t;
    state.project.sections.splice(hit.idx + 1, 0, newSec);
    state.selectedSecIdx = hit.idx + 1;
    updateSectionInspector();
    showToast("Sección dividida. Pulsa '⚡ Vista previa' o '💾 Guardar en FNF'.");
  }

  function mergeWithNext() {
    if (!state.project) return;
    const secs = state.project.sections;
    const i = state.selectedSecIdx;
    if (i < 0 || i >= secs.length - 1) { showToast("No hay sección siguiente.", true); return; }
    secs[i].t1 = secs[i + 1].t1;
    secs.splice(i + 1, 1);
    updateSectionInspector();
  }

  // =========================================================================
  // BIND EVENTS & KEYBOARD SHORTCUTS
  // =========================================================================
  function bindEvents() {
    $("btnRefreshFiles").onclick = refreshStatus;

    // Sidebar library tabs + search
    $("sidebarTabGroup").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.sidebarTab = btn.dataset.stab;
      document.querySelectorAll("#sidebarTabGroup button").forEach((b) => b.classList.toggle("active", b === btn));
      $("sidebarModPane").classList.toggle("hidden", state.sidebarTab !== "mod");
      $("sidebarFilesPane").classList.toggle("hidden", state.sidebarTab !== "files");
    };
    $("inpSidebarSearch").oninput = (e) => {
      state.sidebarQuery = e.target.value || "";
      renderModSongs();
      renderMiMusica();
    };

    // Settings panel tabs (5 tabs: Canción | Portada & TV | Letra | Director IA | Avanzado)
    $("settingsTabGroup").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.settingsTab = btn.dataset.cfgtab;
      document.querySelectorAll("#settingsTabGroup button").forEach((b) => b.classList.toggle("active", b === btn));
      $("cfgPaneAi").classList.toggle("hidden", state.settingsTab !== "ai");
      $("cfgPaneMedia").classList.toggle("hidden", state.settingsTab !== "media");
      $("cfgPaneLyrics").classList.toggle("hidden", state.settingsTab !== "lyrics");
      $("cfgPaneDirector").classList.toggle("hidden", state.settingsTab !== "director");
      $("cfgPaneFx").classList.toggle("hidden", state.settingsTab !== "fx");
    };

    $("inpTitle").oninput = updateTitleCounter;

    // Banner / Custom Album Cover Controls
    $("btnUploadBanner").onclick = () => $("bannerFileInput").click();
    $("bannerFileInput").onchange = async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f || !state.project) return;
      showToast("Subiendo imagen y extrayendo colores principales...");
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/banner/upload`, {
          method: "POST",
          body: f,
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "Error subiendo imagen");
        state.project.banner = d.banner;
        $("inpColorPrimary").value = d.banner.primaryColor || "#3b82f6";
        $("inpColorSecondary").value = d.banner.secondaryColor || "#00e5ff";
        $("imgBannerPreview").src = `/api/projects/${encodeURIComponent(state.project.id)}/banner?v=${Date.now()}`;
        showToast("Portada y colores principales actualizados en FNF.");
      } catch (err) {
        showToast(err.message, true);
      }
    };
    $("btnApplyBanner").onclick = async () => {
      if (!state.project) return;
      showToast("Generando álbum oficial y colores de Freeplay...");
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/banner/update`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: $("inpBannerTitle").value.trim(),
            subtitle: $("inpBannerSub").value.trim(),
            primaryColor: $("inpColorPrimary").value,
            secondaryColor: $("inpColorSecondary").value,
            customColors: true,
          }),
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "Error actualizando portada");
        state.project.banner = d.banner;
        $("imgBannerPreview").src = `/api/projects/${encodeURIComponent(state.project.id)}/banner?v=${Date.now()}`;
        showToast("Portada y paleta guardadas en FNF. Pulsa F5 en el juego.");
      } catch (err) {
        showToast(err.message, true);
      }
    };

    // TV-Head Video Attachment Controls
    $("btnAttachTvUrl").onclick = async () => {
      if (!state.project) return;
      const url = $("inpTvUrl").value.trim();
      if (!url) { showToast("Pega una URL de YouTube válida.", true); return; }
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/video/attach-url`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ url }),
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "Error iniciando descarga de video");
        showToast("Descargando video 480p silencioso para TV-Head Rival...");
        pollJob(d.jobId);
      } catch (err) {
        showToast(err.message, true);
      }
    };
    $("btnUploadTvVideo").onclick = () => $("tvFileInput").click();
    $("tvFileInput").onchange = async (e) => {
      const f = e.target.files && e.target.files[0];
      e.target.value = "";
      if (!f || !state.project) return;
      showToast(`Procesando ${f.name} para pantalla TV-Head...`);
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/video/upload`, {
          method: "POST",
          body: f,
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "Error procesando video");
        state.project.hasVideo = true;
        updateTvStatusUI(true);
        await refreshStatus();
        showToast("Video TV-Head sincronizado e instalado en FNF.");
      } catch (err) {
        showToast(err.message, true);
      }
    };
    $("btnRemoveTvVideo").onclick = async () => {
      if (!state.project) return;
      if (!confirm("¿Quitar el video TV-Head de esta canción?")) return;
      const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/video`, { method: "DELETE" });
      const d = await res.json();
      if (d.ok) {
        state.project.hasVideo = false;
        updateTvStatusUI(false);
        await refreshStatus();
        showToast("Video TV-Head removido.");
      }
    };

    // Exact Synced Lyrics Controls (LRCLIB + Manual Editor)
    $("btnFetchLyrics").onclick = async () => {
      if (!state.project) return;
      $("btnFetchLyrics").disabled = true;
      showToast("Buscando letra exacta en LRCLIB y alineando con la voz...");
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/lyrics/fetch`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            title: $("inpTitle").value.trim() || state.project.title,
            artist: $("inpArtist").value.trim() || state.project.artist,
          }),
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "No se encontró letra");
        state.project.syncedLyrics = d.lines || [];
        state.project.lyricsSource = d.source || "none";
        state.project.lrcText = d.lrcText || "";
        $("txtLyricsLrc").value = state.project.lrcText;
        updateLyricsSourceBadge(state.project.lyricsSource, state.project.syncedLyrics.length);
        showToast(
          d.source === "lrclib_synced"
            ? `Letra exacta sincronizada (${d.lines.length} líneas, ajuste ${d.offsetApplied}s) y guardada en FNF.`
            : `Letra encontrada (${d.lines.length} líneas) y sincronizada con el audio.`
        );
      } catch (err) {
        showToast(err.message, true);
      } finally {
        $("btnFetchLyrics").disabled = false;
      }
    };
    $("btnImportLyricsUrl").onclick = async () => {
      if (!state.project) return;
      const url = ($("inpLyricsUrl").value || "").trim();
      if (!url) { showToast("Pega primero el enlace (URL) de la página con la letra.", true); return; }
      $("btnImportLyricsUrl").disabled = true;
      showToast("Extrayendo letra exacta desde la URL y alineando con la voz...");
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/lyrics/import-url`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            url,
            applyTurns: Boolean($("chkApplyLyricTurns") && $("chkApplyLyricTurns").checked),
          }),
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "No se pudo extraer la letra de esa página");
        state.project.syncedLyrics = d.lines || [];
        state.project.lyricsSource = "url_aligned";
        state.project.lrcText = d.lrcText || "";
        $("txtLyricsLrc").value = state.project.lrcText;
        updateLyricsSourceBadge("manual", d.count || 0);
        if (d.sectionsUpdated && d.project) {
          applyLoadedProject(d.project);
          showToast(`Letra importada (${d.count} líneas) y turnos 1v1 actualizados en FNF.`);
        } else {
          showToast(`Letra importada y alineada (${d.count} líneas exactas, ${d.matchedAnchors || 0} anclas de voz) en FNF.`);
        }
      } catch (err) {
        showToast(err.message, true);
      } finally {
        $("btnImportLyricsUrl").disabled = false;
      }
    };

    const saveOrAlignLyrics = async (forceRealign) => {
      if (!state.project) return;
      const rawTxt = $("txtLyricsLrc").value || "";
      if (!rawTxt.trim()) { showToast("Pega o busca una letra primero.", true); return; }
      $("btnSaveLyrics").disabled = true;
      $("btnForceAlignLyrics").disabled = true;
      showToast(forceRealign ? "Re-alineando tu letra exacta palabra por palabra con la voz..." : "Sincronizando y guardando subtítulos exactos en FNF...");
      try {
        const res = await fetch(`/api/projects/${encodeURIComponent(state.project.id)}/lyrics/save`, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            lrcText: rawTxt,
            forceRealign: Boolean(forceRealign),
            applyTurns: Boolean($("chkApplyLyricTurns") && $("chkApplyLyricTurns").checked),
          }),
        });
        const d = await res.json();
        if (!d.ok) throw new Error(d.error || "Error guardando letra");
        state.project.syncedLyrics = d.lines || [];
        state.project.lyricsSource = "manual";
        state.project.lrcText = d.lrcText || "";
        $("txtLyricsLrc").value = state.project.lrcText;
        updateLyricsSourceBadge("manual", d.count || 0);
        if (d.sectionsUpdated && d.project) {
          applyLoadedProject(d.project);
          showToast(`Letra sincronizada (${d.count} líneas, ${d.matchedAnchors || 0} anclas) y turnos 1v1 actualizados en FNF.`);
        } else {
          showToast(`Subtítulos exactos sincronizados (${d.count} líneas, ${d.matchedAnchors || 0} anclas de voz) y guardados en FNF.`);
        }
      } catch (err) {
        showToast(err.message, true);
      } finally {
        $("btnSaveLyrics").disabled = false;
        $("btnForceAlignLyrics").disabled = false;
      }
    };
    $("btnForceAlignLyrics").onclick = () => saveOrAlignLyrics(true);
    $("btnSaveLyrics").onclick = () => saveOrAlignLyrics(false);

    // Interactive Guide Modal
    const openGuide = () => $("guideModal").classList.remove("hidden");
    $("btnGuide").onclick = openGuide;
    $("btnEmptyGuide").onclick = openGuide;
    $("btnCloseGuide").onclick = () => $("guideModal").classList.add("hidden");
    $("guideModal").onclick = (e) => { if (e.target === $("guideModal")) $("guideModal").classList.add("hidden"); };

    // Mobile slide-out sidebar drawer
    const closeMobileDrawer = () => {
      if ($("appSidebar")) $("appSidebar").classList.remove("mobile-open");
      if ($("sidebarBackdrop")) $("sidebarBackdrop").classList.add("hidden");
    };
    const openMobileDrawer = () => {
      if ($("appSidebar")) $("appSidebar").classList.add("mobile-open");
      if ($("sidebarBackdrop")) $("sidebarBackdrop").classList.remove("hidden");
    };
    if ($("btnMobileDrawer")) $("btnMobileDrawer").onclick = openMobileDrawer;
    if ($("btnMobSongsTab")) $("btnMobSongsTab").onclick = openMobileDrawer;
    if ($("btnMobileAdd")) {
      $("btnMobileAdd").onclick = () => {
        openMobileDrawer();
        const sb = $("appSidebar");
        if (sb) sb.scrollTop = 0;
        const urlInp = $("inpUrlQuick");
        if (urlInp) setTimeout(() => urlInp.focus(), 220);
      };
    }
    if ($("btnCloseSidebar")) $("btnCloseSidebar").onclick = closeMobileDrawer;
    if ($("sidebarBackdrop")) $("sidebarBackdrop").onclick = closeMobileDrawer;
    document.querySelectorAll("#mobileBottomDock [data-mobview]").forEach((btn) => {
      btn.onclick = () => {
        closeMobileDrawer();
        setWorkspaceView(btn.dataset.mobview);
        window.scrollTo({ top: 0, behavior: "smooth" });
      };
    });
    if ($("btnMobSave")) {
      $("btnMobSave").onclick = () => {
        if ($("btnSaveMod") && !$("btnSaveMod").disabled) $("btnSaveMod").click();
      };
    }
    if ($("modSongList")) {
      $("modSongList").addEventListener("click", (e) => {
        if (window.innerWidth <= 920 && e.target.closest(".song-item") && !e.target.closest("button")) {
          closeMobileDrawer();
        }
      });
    }

    // Multi-Song Selective Export Checklist Renderer (Android & Psych Modals)
    const renderExportSongPicker = (kind, resetToAll = false) => {
      const isPsych = kind === "psych";
      const listEl = $(isPsych ? "psychSongList" : "androidSongList");
      const cntEl = $(isPsych ? "psychSelCount" : "androidSelCount");
      const dlBtn = $(isPsych ? "btnDownloadPsychAll" : "btnDownloadAndroidAll");
      const songs = state.modSongs || [];
      let selSet = isPsych ? state.psychSelectedIds : state.androidSelectedIds;

      if (resetToAll || !selSet) {
        selSet = new Set(songs.map((s) => s.id));
        if (isPsych) state.psychSelectedIds = selSet;
        else state.androidSelectedIds = selSet;
      } else {
        const valid = new Set(songs.map((s) => s.id));
        for (const id of Array.from(selSet)) {
          if (!valid.has(id)) selSet.delete(id);
        }
      }

      const syncSummary = () => {
        const n = selSet.size;
        if (cntEl) cntEl.textContent = String(n);
        if (dlBtn) {
          dlBtn.disabled = n === 0;
          if (isPsych) {
            dlBtn.textContent = n > 0
              ? `Descargar Pack Psych (${n} ${n === 1 ? "canción" : "canciones"} · .zip)`
              : "Selecciona al menos 1 canción";
          } else {
            const isLite = Boolean($("chkAndroidMobileLite") && $("chkAndroidMobileLite").checked);
            const tag = isLite ? " Ligero" : "";
            dlBtn.textContent = n > 0
              ? `Descargar Pack Android${tag} (${n} ${n === 1 ? "canción" : "canciones"} · .zip)`
              : "Selecciona al menos 1 canción";
          }
        }
      };

      if (listEl) {
        if (!songs.length) {
          listEl.innerHTML = `<div class="empty-hint">Aún no hay canciones en tu mod.</div>`;
        } else {
          listEl.innerHTML = "";
          for (const s of songs) {
            const checked = selSet.has(s.id);
            const row = document.createElement("label");
            row.className = "esp-item" + (checked ? " checked" : "");
            row.innerHTML = `
              <input type="checkbox" ${checked ? "checked" : ""} />
              <div class="esp-item-info">
                <span class="esp-item-title">${escapeHtml(s.title || s.id)}</span>
                <span class="esp-item-meta">${Math.round(s.bpm || 120)} BPM${s.hasVideo ? " · TV" : ""}</span>
              </div>
            `;
            const cb = row.querySelector("input");
            cb.onchange = () => {
              if (cb.checked) selSet.add(s.id);
              else selSet.delete(s.id);
              row.classList.toggle("checked", cb.checked);
              syncSummary();
            };
            listEl.appendChild(row);
          }
        }
      }
      syncSummary();
    };

    const pickExportSongs = (kind, mode) => {
      const songs = state.modSongs || [];
      let next = new Set();
      if (mode === "all") next = new Set(songs.map((s) => s.id));
      else if (mode === "cur" && state.project && state.project.id) next = new Set([state.project.id]);
      if (kind === "psych") state.psychSelectedIds = next;
      else state.androidSelectedIds = next;
      renderExportSongPicker(kind, false);
    };

    // Android ZIP Export Modal
    const openAndroidModal = () => {
      renderExportSongPicker("android", true);
      if ($("btnDownloadAndroidCur")) {
        $("btnDownloadAndroidCur").disabled = !state.project;
        $("btnDownloadAndroidCur").textContent = state.project
          ? `Solo "${(state.project.title || state.project.id).slice(0, 18)}" (apilable)`
          : "Solo canción actual";
      }
      if ($("androidExportModal")) $("androidExportModal").classList.remove("hidden");
    };

    if ($("btnAndroidPickAll")) $("btnAndroidPickAll").onclick = () => pickExportSongs("android", "all");
    if ($("btnAndroidPickCur")) $("btnAndroidPickCur").onclick = () => pickExportSongs("android", "cur");
    if ($("btnAndroidPickNone")) $("btnAndroidPickNone").onclick = () => pickExportSongs("android", "none");
    if ($("btnPsychPickAll")) $("btnPsychPickAll").onclick = () => pickExportSongs("psych", "all");
    if ($("btnPsychPickCur")) $("btnPsychPickCur").onclick = () => pickExportSongs("psych", "cur");
    if ($("btnPsychPickNone")) $("btnPsychPickNone").onclick = () => pickExportSongs("psych", "none");

    if ($("chkAndroidMobileLite")) {
      $("chkAndroidMobileLite").onchange = () => {
        const isLite = $("chkAndroidMobileLite").checked;
        if ($("chkAndroidIncludeVid")) {
          if (isLite) $("chkAndroidIncludeVid").checked = false;
          $("chkAndroidIncludeVid").disabled = isLite;
        }
        if ($("chkAndroidLiteVid")) {
          if (isLite) $("chkAndroidLiteVid").checked = false;
          $("chkAndroidLiteVid").disabled = isLite;
        }
        renderExportSongPicker("android", false);
      };
    }

    // Async 2-Step ZIP Export with Live Progress Bar + Instant Direct Save Button
    // Fixes BOTH Cloudflare/Colab proxy timeouts AND Android Chrome blocked blob a.click()!
    const runAsyncZipExport = async (kind, payload, ui) => {
      const box = $(ui.box);
      const stageEl = $(ui.stage);
      const pctEl = $(ui.pct);
      const barEl = $(ui.bar);
      const readyBox = $(ui.ready);
      const metaEl = $(ui.meta);
      const linkEl = $(ui.link);
      const btns = (ui.buttons || []).map((id) => $(id)).filter(Boolean);
      const prevDisabled = btns.map((b) => b.disabled);
      btns.forEach((b) => { b.disabled = true; });

      const setProg = (pct, msg, isErr = false) => {
        if (box) {
          box.classList.remove("hidden");
          box.classList.toggle("error", Boolean(isErr));
        }
        if (stageEl) stageEl.textContent = msg;
        if (pctEl) pctEl.textContent = isErr ? "Error" : `${Math.max(0, Math.min(100, Math.round(pct)))}%`;
        if (barEl) barEl.style.width = `${isErr ? 100 : Math.max(4, Math.min(100, Math.round(pct)))}%`;
      };

      if (readyBox) readyBox.classList.add("hidden");
      setProg(5, "Iniciando empaquetado en el servidor...");

      try {
        const startRes = await fetch("/api/export-zip/start", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ kind, ...payload }),
        });
        const startData = await safeReadJson(startRes);
        if (!startRes.ok || !startData.ok || !startData.jobId) {
          throw new Error((startData && startData.error) || `Error HTTP ${startRes.status}`);
        }
        const jid = startData.jobId;
        let finalJob = null;
        for (let i = 0; i < 360; i++) {
          await new Promise((r) => setTimeout(r, 450));
          const jr = await fetch(`/api/jobs/${encodeURIComponent(jid)}`, { cache: "no-store" });
          const jd = await safeReadJson(jr);
          if (!jr.ok || !jd.ok || !jd.job) {
            throw new Error((jd && jd.error) || "Se perdió el estado del empaquetado.");
          }
          const job = jd.job;
          setProg(job.percent || 10, job.stage || "Empaquetando archivos...");
          if (job.status === "done") {
            finalJob = job;
            break;
          }
          if (job.status === "error") {
            throw new Error(job.error || job.stage || "Error generando el archivo ZIP.");
          }
        }
        if (!finalJob || !finalJob.downloadUrl) {
          throw new Error("Tiempo de espera agotado al empaquetar el ZIP.");
        }

        const fname = finalJob.filename || (kind === "psych" ? "MiMusica-PsychEngine.zip" : "MiMusica-Android.zip");
        const mb = Number(finalJob.sizeMB || 0).toFixed(2);
        const sCnt = Number(finalJob.songs || 0);
        setProg(100, `¡Archivo ZIP listo para guardar! (${mb} MB)`);

        if (metaEl) {
          metaEl.textContent = `✅ ${fname} · ${mb} MB · ${sCnt} ${sCnt === 1 ? "canción" : "canciones"}`;
        }
        if (linkEl) {
          linkEl.href = finalJob.downloadUrl;
          linkEl.setAttribute("download", fname);
          linkEl.textContent = `⬇ Guardar archivo ZIP (${mb} MB)`;
        }
        const drvTip = $("androidDriveTip");
        if (drvTip && kind === "android") {
          if (finalJob.driveFile) {
            drvTip.textContent = `⚡ Descarga ultra rápida (2 s): También se guardó en tu Google Drive → ${finalJob.driveFile}. Si Chrome va lento, bájalo directo desde la app de Google Drive a velocidad máxima.`;
            drvTip.classList.remove("hidden");
          } else {
            drvTip.classList.add("hidden");
          }
        }
        if (readyBox) readyBox.classList.remove("hidden");

        // Trigger immediate native download (0 ms TTFB static file!) AND keep big tappable button visible for mobile Chrome!
        const a = document.createElement("a");
        a.href = finalJob.downloadUrl;
        a.download = fname;
        a.style.display = "none";
        document.body.appendChild(a);
        a.click();
        a.remove();
        showToast(`¡Pack listo! ${fname} (${mb} MB). Si no baja solo, toca el botón dentro de la ventana.`);
      } catch (err) {
        const msg = err && err.message ? err.message : String(err);
        setProg(0, `No se pudo generar el ZIP: ${msg}`, true);
        showToast(`Error al exportar ZIP: ${msg}`, true);
      } finally {
        btns.forEach((b, idx) => { b.disabled = prevDisabled[idx]; });
      }
    };

    const triggerAndroidDownload = (singleSong) => {
      const mobileLite = Boolean($("chkAndroidMobileLite") && $("chkAndroidMobileLite").checked);
      const incVid = !mobileLite && !($("chkAndroidIncludeVid") && !$("chkAndroidIncludeVid").checked);
      const liteVid = !mobileLite && !($("chkAndroidLiteVid") && !$("chkAndroidLiteVid").checked);
      const liteAudio = !($("chkAndroidLiteAudio") && !$("chkAndroidLiteAudio").checked);
      const fnfVer = ($("selAndroidFnfVer") && $("selAndroidFnfVer").value) || "0.8.0";
      const selectedList = !singleSong && state.androidSelectedIds ? Array.from(state.androidSelectedIds) : null;
      if (!singleSong && selectedList && selectedList.length === 0) {
        showToast("Marca al menos 1 canción en la lista antes de exportar.", true);
        return;
      }
      const payload = {
        include_videos: incVid,
        lite_video: liteVid,
        lite_audio: liteAudio,
        mobile_lite_mode: mobileLite,
        fnf_version: fnfVer,
        song_id: singleSong && state.project ? state.project.id : "",
        song_ids: !singleSong && selectedList ? selectedList : null,
      };
      runAsyncZipExport("android", payload, {
        box: "androidExportProg",
        stage: "androidExportStage",
        pct: "androidExportPct",
        bar: "androidExportBar",
        ready: "androidExportReady",
        meta: "androidExportMeta",
        link: "androidExportLink",
        buttons: ["btnDownloadAndroidAll", "btnDownloadAndroidCur"],
      });
    };
    if ($("btnAndroidModal")) $("btnAndroidModal").onclick = openAndroidModal;
    if ($("btnMobAndroid")) $("btnMobAndroid").onclick = openAndroidModal;
    if ($("btnCloseAndroidModal")) $("btnCloseAndroidModal").onclick = () => $("androidExportModal").classList.add("hidden");
    if ($("androidExportModal")) {
      $("androidExportModal").onclick = (e) => {
        if (e.target === $("androidExportModal")) $("androidExportModal").classList.add("hidden");
      };
    }
    if ($("btnDownloadAndroidAll")) $("btnDownloadAndroidAll").onclick = () => triggerAndroidDownload(false);
    if ($("btnDownloadAndroidCur")) $("btnDownloadAndroidCur").onclick = () => triggerAndroidDownload(true);

    // Dynamic plain-Spanish explanations for "División de voces" in both Studio & Import Modal
    const VOICE_MODE_HELP = {
      auto: "Auto: La IA detecta automáticamente si hay 1 cantante, colaboración o batalla de rap 1v1 y reparte los turnos de Rival y Boyfriend.",
      rap_battle: "Batalla Rap 1v1: Ideal para 'A vs B'. Identifica cada voz para que el Rival cante siempre con el personaje 1 y tú (Boyfriend) con el personaje 2 (sin mezclarse).",
      solo: "Solista: Para canciones de 1 solo cantante. Divide la canción en turnos clásicos de FNF (canta un verso el Rival y respondes tú con Boyfriend).",
      duet: "Dueto / Collab: Para canciones con 2 o más cantantes (feat.). Alterna voces según quién canta y agrega más coros donde ambos cantan a la vez.",
    };
    const bindVoiceHelp = (selId, helpId) => {
      const sel = $(selId);
      const help = $(helpId);
      if (!sel || !help) return;
      const sync = () => {
        help.textContent = VOICE_MODE_HELP[sel.value] || VOICE_MODE_HELP.auto;
      };
      sel.addEventListener("change", sync);
      sync();
    };
    bindVoiceHelp("selVoiceMode", "voiceModeHelp");
    bindVoiceHelp("modSelVoice", "modVoiceModeHelp");

    // Restore / Merge existing MiMusica.zip (prevents losing songs/playlists on new Colab sessions!)
    const triggerRestoreZip = () => {
      if ($("modZipInput")) {
        $("modZipInput").value = "";
        $("modZipInput").click();
      }
    };
    if ($("btnRestoreModZip")) $("btnRestoreModZip").onclick = triggerRestoreZip;
    if ($("btnModalRestoreZip")) $("btnModalRestoreZip").onclick = triggerRestoreZip;
    if ($("modZipInput")) {
      $("modZipInput").onchange = async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        const btn1 = $("btnRestoreModZip");
        const btn2 = $("btnModalRestoreZip");
        if (btn1) { btn1.disabled = true; btn1.textContent = "⏳ Restaurando canciones y playlists..."; }
        if (btn2) { btn2.disabled = true; btn2.textContent = "⏳ Restaurando canciones y playlists..."; }
        showToast(`Cargando ${f.name} (${(f.size / (1024 * 1024)).toFixed(1)} MB)...`);
        try {
          const res = await fetch("/api/import-mod-zip", {
            method: "POST",
            headers: { "X-Filename": encodeURIComponent(f.name) },
            body: f,
          });
          const d = await safeReadJson(res);
          if (!res.ok || !d.ok) throw new Error((d && d.error) || `Error HTTP ${res.status}`);
          const st = d.stats || {};
          await refreshStatus();
          if ($("androidExportModal")) $("androidExportModal").classList.add("hidden");
          const plMsg = st.playlistsRestored ? ` y ${st.playlistsRestored} playlist(s)` : "";
          showToast(`✅ ¡Recuperadas ${st.songsCount || 0} canciones${plMsg}! Ahora ya puedes sumar más y volver a exportar.`);
        } catch (err) {
          showToast(err.message || "No se pudo cargar el ZIP anterior", true);
        } finally {
          if (btn1) { btn1.disabled = false; btn1.textContent = "📥 Cargar MiMusica.zip anterior"; }
          if (btn2) { btn2.disabled = false; btn2.textContent = "📥 Cargar MiMusica.zip anterior (recuperar canciones y playlists)"; }
        }
      };
    }

    // Psych Engine ZIP Export Modal (0.6.3 / 0.7.3 / 1.0 PC & Android)
    const openPsychModal = () => {
      renderExportSongPicker("psych", true);
      const hasCur = Boolean(state.project && state.project.id);
      if ($("btnDownloadPsychCur")) {
        $("btnDownloadPsychCur").disabled = !hasCur;
        $("btnDownloadPsychCur").textContent = hasCur
          ? `Solo "${(state.project.title || state.project.id).slice(0, 22)}"`
          : "Solo canción actual";
      }
      if ($("psychExportModal")) $("psychExportModal").classList.remove("hidden");
    };
    const triggerPsychDownload = (singleSong) => {
      const selectedList = !singleSong && state.psychSelectedIds ? Array.from(state.psychSelectedIds) : null;
      if (!singleSong && selectedList && selectedList.length === 0) {
        showToast("Marca al menos 1 canción en la lista antes de exportar.", true);
        return;
      }
      const payload = {
        song_id: singleSong && state.project ? state.project.id : "",
        song_ids: !singleSong && selectedList ? selectedList : null,
      };
      runAsyncZipExport("psych", payload, {
        box: "psychExportProg",
        stage: "psychExportStage",
        pct: "psychExportPct",
        bar: "psychExportBar",
        ready: "psychExportReady",
        meta: "psychExportMeta",
        link: "psychExportLink",
        buttons: ["btnDownloadPsychAll", "btnDownloadPsychCur"],
      });
    };
    if ($("btnPsychModal")) $("btnPsychModal").onclick = openPsychModal;
    if ($("btnMobPsych")) $("btnMobPsych").onclick = openPsychModal;
    if ($("btnClosePsychModal")) $("btnClosePsychModal").onclick = () => $("psychExportModal").classList.add("hidden");
    if ($("psychExportModal")) {
      $("psychExportModal").onclick = (e) => {
        if (e.target === $("psychExportModal")) $("psychExportModal").classList.add("hidden");
      };
    }
    if ($("btnDownloadPsychAll")) $("btnDownloadPsychAll").onclick = () => triggerPsychDownload(false);
    if ($("btnDownloadPsychCur")) $("btnDownloadPsychCur").onclick = () => triggerPsychDownload(true);

    // Detect TikTok / Instagram in-app WebView where .zip downloads often fail silently
    if ($("inAppBrowserBanner") && /TikTok|musical_ly|BytedanceWebview|Instagram|FBAN|FBAV/i.test(navigator.userAgent || "")) {
      $("inAppBrowserBanner").classList.remove("hidden");
    }

    // AI Director controls & quick order chips
    $("rngDirDensity").oninput = (e) => {
      $("lblDirDensity").textContent = `${(parseFloat(e.target.value) || 1.0).toFixed(2)}x`;
    };
    $("btnResetDensity").onclick = () => {
      $("rngDirDensity").value = 1.0;
      $("lblDirDensity").textContent = "1.00x";
    };
    $("dirChips").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      const chip = btn.dataset.chip;
      const box = $("txtDirPrompt");
      if (chip === "clear_prompt") { box.value = ""; return; }
      const r = getActionTimeRange();
      const span = `${fmtShort(r.t0)} a ${fmtShort(r.t1)}`;
      let phrase = "";
      if (chip === "duet_here") phrase = `Dueto de ${span}`;
      else if (chip === "disco_here") phrase = `Drop disco sin notas de ${span}`;
      else if (chip === "boost_here") phrase = `Más difícil de ${span}`;
      if (phrase) {
        box.value = box.value.trim() ? `${box.value.trim()}, ${phrase}` : phrase;
        box.focus();
      }
    };
    $("btnApplyDirectives").onclick = () => {
      runRebuild(true, { applyDirectives: true });
    };

    // Live DFJK Recording & Real-Time Eraser controls
    $("btnLiveRec").onclick = () => toggleLiveRec();
    $("selRecTarget").onchange = (e) => { state.recTarget = e.target.value; };
    $("chkRecReplace").onchange = (e) => { state.recReplace = e.target.checked; };
    $("btnEraseAtPlayhead").onclick = () => eraseNotesAtPlayhead(95);

    // 8-Lane Editor Tool Palette & 1-Click Pattern Boosters
    $("noteToolGroup").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.noteTool = btn.dataset.ntool;
      document.querySelectorAll("#noteToolGroup button").forEach((b) => b.classList.toggle("active", b === btn));
    };
    $("btnActChords").onclick = () => applyQuickChartAction("chords");
    $("btnActDuet").onclick = () => applyQuickChartAction("duet");
    $("btnActCopySide").onclick = () => applyQuickChartAction("copySide");
    $("btnActStairs").onclick = () => applyQuickChartAction("stairs");
    $("btnActClearRange").onclick = () => applyQuickChartAction("clear");

    // Upload (Single & Multi-File Batch), Modder Mode, Dropzone & YouTube URL Quick Importer
    const dz = $("dropZone");
    dz.onclick = () => $("fileInput").click();
    $("btnEmptyUpload").onclick = () => $("fileInput").click();
    $("btnEmptyUrl").onclick = () => openUrlImportModal("");
    if ($("btnOpenModderMode")) $("btnOpenModderMode").onclick = () => openModderImportModal();
    $("btnUrlQuick").onclick = () => openUrlImportModal($("inpUrlQuick").value);
    $("inpUrlQuick").onkeydown = (e) => {
      if (e.key === "Enter") { e.preventDefault(); openUrlImportModal($("inpUrlQuick").value); }
    };
    $("btnProbeUrl").onclick = () => probeUrlInModal($("modInpUrl").value);
    $("modInpUrl").onkeydown = (e) => {
      if (e.key === "Enter") { e.preventDefault(); probeUrlInModal($("modInpUrl").value); }
    };
    $("fileInput").onchange = (e) => { if (e.target.files && e.target.files.length) uploadFiles(e.target.files); e.target.value = ""; };
    dz.ondragover = (e) => { e.preventDefault(); dz.classList.add("dragover"); };
    dz.ondragleave = () => dz.classList.remove("dragover");
    dz.ondrop = (e) => { e.preventDefault(); dz.classList.remove("dragover"); if (e.dataTransfer.files && e.dataTransfer.files.length) uploadFiles(e.dataTransfer.files); };

    // Import Modal 3-Mode Switcher & Modder 3-Stem Uploads
    if ($("modImportTabs")) {
      $("modImportTabs").onclick = (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        setImportModalMode(btn.dataset.impmode);
      };
    }
    if ($("modFileInput")) {
      $("modFileInput").onchange = (e) => {
        if (e.target.files && e.target.files.length) uploadFilesInsideModal(e.target.files);
        e.target.value = "";
      };
    }
    const slotMF = $("slotModFile");
    if (slotMF) {
      slotMF.ondragover = (e) => { e.preventDefault(); slotMF.classList.add("uploading"); };
      slotMF.ondragleave = () => slotMF.classList.remove("uploading");
      slotMF.ondrop = (e) => {
        e.preventDefault();
        slotMF.classList.remove("uploading");
        if (e.dataTransfer && e.dataTransfer.files && e.dataTransfer.files.length) {
          uploadFilesInsideModal(e.dataTransfer.files);
        }
      };
    }
    if ($("modStemInstInput")) $("modStemInstInput").onchange = (e) => { if (e.target.files && e.target.files[0]) uploadModderStem("inst", e.target.files[0]); e.target.value = ""; };
    if ($("modStemBfInput")) $("modStemBfInput").onchange = (e) => { if (e.target.files && e.target.files[0]) uploadModderStem("bf", e.target.files[0]); e.target.value = ""; };
    if ($("modStemOppInput")) $("modStemOppInput").onchange = (e) => { if (e.target.files && e.target.files[0]) uploadModderStem("opp", e.target.files[0]); e.target.value = ""; };

    // Visual Character Skin Previews + Gallery + Who Sings + Perf Presets
    if ($("selPlayerChar")) $("selPlayerChar").onchange = () => { syncStudioCharPreviews(); if ($("skinGalleryBox") && !$("skinGalleryBox").classList.contains("hidden")) renderSkinGallery(state.skinGalleryRole); };
    if ($("selOpponentChar")) $("selOpponentChar").onchange = () => {
      syncStudioCharPreviews();
      loadTvCalibForChar($("selOpponentChar").value || "dad");
      if ($("skinGalleryBox") && !$("skinGalleryBox").classList.contains("hidden")) renderSkinGallery(state.skinGalleryRole);
    };
    if ($("selGfChar")) $("selGfChar").onchange = () => { syncStudioCharPreviews(); if ($("skinGalleryBox") && !$("skinGalleryBox").classList.contains("hidden")) renderSkinGallery(state.skinGalleryRole); };
    if ($("modSelPlayerChar")) $("modSelPlayerChar").onchange = syncModalCharPreviews;
    if ($("modSelOpponentChar")) $("modSelOpponentChar").onchange = syncModalCharPreviews;
    if ($("modSelGfChar")) $("modSelGfChar").onchange = syncModalCharPreviews;

    if ($("btnToggleSkinGallery")) {
      $("btnToggleSkinGallery").onclick = () => {
        const box = $("skinGalleryBox");
        if (!box) return;
        const willOpen = box.classList.contains("hidden");
        box.classList.toggle("hidden", !willOpen);
        $("btnToggleSkinGallery").textContent = willOpen ? "✕ Ocultar catálogo" : "👁️ Catálogo";
        if (willOpen) renderSkinGallery(state.skinGalleryRole);
      };
    }
    bindCustomSpriteAndBfMixEvents();
    if ($("skinGalleryTabs")) {
      $("skinGalleryTabs").onclick = (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        renderSkinGallery(btn.dataset.sgrole);
      };
    }
    if ($("selBfVocalRatio")) {
      $("selBfVocalRatio").onchange = () => {
        if ($("selBfVocalRatio").value === "custom") {
          const curPct = $("rngBfVocalRatio") ? $("rngBfVocalRatio").value : "80";
          syncBfRatioUI(curPct, true);
        } else {
          syncBfRatioUI($("selBfVocalRatio").value, false);
        }
      };
    }
    if ($("rngBfVocalRatio")) {
      $("rngBfVocalRatio").oninput = (e) => {
        const parsed = parseInt(e.target.value, 10);
        const v = Number.isFinite(parsed) ? Math.max(0, Math.min(100, parsed)) : 80;
        if ($("lblBfRatioVal")) $("lblBfRatioVal").textContent = `${v}% BF / ${100 - v}% Rival`;
      };
    }
    if ($("perfPresetGroup")) {
      $("perfPresetGroup").onclick = (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        applyPerfPresetUI(btn.dataset.perf, true);
        showToast(
          btn.dataset.perf === "lite"
            ? "⚡ Modo Ligero activado (sin luces, confeti ni TV). Pulsa 'Guardar en FNF' para aplicar."
            : (btn.dataset.perf === "balanced" ? "⚖️ Modo Balanceado seleccionado." : "✨ Modo Completo activado (todos los efectos).")
        );
      };
    }
    if ($("modSelPerfMode")) {
      $("modSelPerfMode").onchange = () => {
        const m = $("modSelPerfMode").value;
        if (m === "lite") {
          if ($("modChkDisco")) $("modChkDisco").checked = false;
          if ($("modChkVideo")) $("modChkVideo").checked = false;
          if ($("modSelParticlesTheme")) $("modSelParticlesTheme").value = "off";
        } else if (m === "full") {
          if ($("modChkDisco")) $("modChkDisco").checked = true;
          if ($("modChkVideo")) $("modChkVideo").checked = true;
          if ($("modSelParticlesTheme") && $("modSelParticlesTheme").value === "off") $("modSelParticlesTheme").value = "auto";
        }
      };
    }

    // Live TV-Head Manual Calibrator & Interactive Director IA Chat
    if ($("rngTvOffX")) $("rngTvOffX").oninput = syncTvCalibLabels;
    if ($("rngTvOffY")) $("rngTvOffY").oninput = syncTvCalibLabels;
    if ($("rngTvScale")) $("rngTvScale").oninput = syncTvCalibLabels;
    if ($("btnResetTvCalib")) {
      $("btnResetTvCalib").onclick = () => {
        if ($("rngTvOffX")) $("rngTvOffX").value = 0;
        if ($("rngTvOffY")) $("rngTvOffY").value = 0;
        if ($("rngTvScale")) $("rngTvScale").value = 1.0;
        syncTvCalibLabels();
        showToast("📺 Calibración TV restaurada a Automático.");
      };
    }
    if ($("btnSendAiChat")) $("btnSendAiChat").onclick = () => sendAiChatMessage();
    if ($("inpAiChat")) {
      $("inpAiChat").onkeydown = (e) => {
        if (e.key === "Enter") { e.preventDefault(); sendAiChatMessage(); }
      };
    }
    if ($("btnAiDiagnose")) $("btnAiDiagnose").onclick = () => sendAiChatMessage("Diagnosticar esta canción");
    if ($("aiQuickChips")) {
      $("aiQuickChips").onclick = (e) => {
        const btn = e.target.closest("button");
        if (!btn || !btn.dataset.aichip) return;
        sendAiChatMessage(btn.dataset.aichip);
      };
    }
    const aiDrawer = document.querySelector(".ai-style-drawer");
    if (aiDrawer) {
      aiDrawer.addEventListener("toggle", () => {
        if (aiDrawer.open) {
          setTimeout(() => aiDrawer.scrollIntoView({ behavior: "smooth", block: "end" }), 30);
        }
      });
    }

    $("btnCancelImport").onclick = () => $("importModal").classList.add("hidden");
    $("btnConfirmImport").onclick = confirmImport;

    // Shortcuts modal
    $("btnShortcuts").onclick = () => $("shortcutsModal").classList.toggle("hidden");
    $("btnCloseShortcuts").onclick = () => $("shortcutsModal").classList.add("hidden");
    $("shortcutsModal").onclick = (e) => { if (e.target === $("shortcutsModal")) $("shortcutsModal").classList.add("hidden"); };
    $("importModal").onclick = (e) => { if (e.target === $("importModal")) $("importModal").classList.add("hidden"); };

    // 5-Difficulty Bar
    $("diffTabs").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      setDifficulty(btn.dataset.diff);
    };

    // Top Workspace Switcher (Estudio IA | Editor Pro | Playlists)
    if ($("workspaceNav")) {
      $("workspaceNav").onclick = (e) => {
        const btn = e.target.closest("button");
        if (!btn) return;
        setWorkspaceView(btn.dataset.view);
      };
    }

    // Lower Editor Tabs (Sections vs Dedicated Pro Chart Editor)
    $("editorTabGroup").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      if (btn.dataset.tab === "notes") {
        setWorkspaceView("chart");
        return;
      }
      state.activeTab = "sections";
      document.querySelectorAll("#editorTabGroup button").forEach((b) => b.classList.toggle("active", b.dataset.tab === "sections"));
      $("sectionsView").classList.remove("hidden");
      $("notesView").classList.add("hidden");
      $("sectionTools").classList.remove("hidden");
      $("noteTools").classList.add("hidden");
      $("sectionsLegend").classList.remove("hidden");
      $("noteEditingDiffTag").classList.add("hidden");
    };

    $("selNoteSnap").onchange = (e) => { state.noteSnap = parseInt(e.target.value, 10) || 0; };
    $("btnUndoNote").onclick = () => {
      if (!state.undoStack.length || !state.project) return;
      const last = state.undoStack.pop();
      const curSnap = JSON.stringify(state.project.chart.notes[last.diff] || []);
      state.redoStack.push({ diff: last.diff, snap: curSnap });
      state.project.chart.notes[last.diff] = JSON.parse(last.snap);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast("↶ Cambio deshecho.");
    };
    $("btnRedoNote").onclick = () => {
      if (!state.redoStack.length || !state.project) return;
      const nxt = state.redoStack.pop();
      const curSnap = JSON.stringify(state.project.chart.notes[nxt.diff] || []);
      state.undoStack.push({ diff: nxt.diff, snap: curSnap });
      state.project.chart.notes[nxt.diff] = JSON.parse(nxt.snap);
      markCustomDirty(true);
      updateDifficultyPills();
      showToast("↷ Cambio rehecho.");
    };
    $("btnSaveCustomNotes").onclick = () => {
      if (!state.project || !state.project.chart) return;
      runRebuild(false, { saveCustomNotesOnly: true, customNotes: state.project.chart.notes });
    };

    $("rngSyncOffset").oninput = (e) => {
      const v = parseInt(e.target.value, 10) || 0;
      $("lblSyncOffset").textContent = `${v >= 0 ? "+" : ""}${v} ms`;
    };
    $("btnResetOffset").onclick = () => {
      $("rngSyncOffset").value = 0;
      $("lblSyncOffset").textContent = "0 ms";
    };

    $("btnTapBpm").onclick = () => {
      const now = performance.now();
      if (state.tapTimes.length && now - state.tapTimes[state.tapTimes.length - 1] > 2000) state.tapTimes = [];
      state.tapTimes.push(now);
      if (state.tapTimes.length > 8) state.tapTimes.shift();
      if (state.tapTimes.length >= 3) {
        const diffs = [];
        for (let i = 1; i < state.tapTimes.length; i++) diffs.push(state.tapTimes[i] - state.tapTimes[i - 1]);
        const avg = diffs.reduce((a, b) => a + b, 0) / diffs.length;
        const bpm = Math.round((60000 / avg) * 2) / 2;
        if (bpm >= 50 && bpm <= 240) $("inpBpm").value = bpm;
      }
    };

    // Transport
    $("btnPlay").onclick = () => (state.isPlaying ? stopAudio() : startAudio());
    $("btnBack5").onclick = () => seekTo(getCurrentTime() - 5);
    $("btnFwd5").onclick = () => seekTo(getCurrentTime() + 5);
    $("btnPrevSec").onclick = () => {
      if (!state.project) return;
      const cur = getCurrentTime();
      const secs = state.project.sections;
      for (let i = secs.length - 1; i >= 0; i--) if (secs[i].t0 < cur - 0.5) { seekTo(secs[i].t0); return; }
      seekTo(0);
    };
    $("btnNextSec").onclick = () => {
      if (!state.project) return;
      const cur = getCurrentTime();
      const secs = state.project.sections;
      for (let i = 0; i < secs.length; i++) if (secs[i].t0 > cur + 0.15) { seekTo(secs[i].t0); return; }
    };

    $("mixGroup").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      setMixMode(btn.dataset.mix);
    };
    $("selHitsound").onchange = (e) => { state.hitsoundMode = e.target.value; };
    $("selRate").onchange = (e) => {
      const was = state.isPlaying;
      const t = getCurrentTime();
      state.playbackRate = parseFloat(e.target.value) || 1.0;
      if (was) startAudio(t);
    };
    $("zoomGroup").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn) return;
      state.zoom = parseInt(btn.dataset.zoom, 10) || 1;
      document.querySelectorAll("#zoomGroup button").forEach((b) => b.classList.toggle("active", b === btn));
    };

    $("inspTypeBtns").onclick = (e) => {
      const btn = e.target.closest("button");
      if (!btn || !state.project) return;
      const sec = state.project.sections[state.selectedSecIdx];
      if (!sec) return;
      sec.type = btn.dataset.type;
      if (["duet", "disco", "strobe", "melody"].includes(sec.type)) sec.intensity = 3;
      if (sec.type === "silence") sec.intensity = 0;
      updateSectionInspector();
    };
    $("inspIntensity").onchange = (e) => {
      const sec = state.project && state.project.sections[state.selectedSecIdx];
      if (sec) sec.intensity = parseInt(e.target.value, 10);
    };
    $("btnSplitAtCursor").onclick = splitSectionAtCursor;
    $("btnMergeNext").onclick = mergeWithNext;
    $("btnCutIntroHere").onclick = () => {
      if (!state.project || !state.project.editableStems) { showToast("Solo disponible en canciones con stems en caché.", true); return; }
      const absStart = Math.round(((state.project.trimStart || 0) + getCurrentTime()) * 100) / 100;
      $("inpTrimStart").value = absStart;
      showToast(`Recorte inicio fijado en ${absStart}s. Pulsa '💾 Guardar en FNF'.`);
    };

    $("btnUpgradeAI").onclick = runReanalyzeAI;
    $("btnQuickPreview").onclick = () => runRebuild(true);
    $("btnSaveMod").onclick = () => runRebuild(false);

    // Keyboard shortcuts + Live DFJK Tap-to-Chart Recording!
    window.addEventListener("keydown", (e) => {
      if (["INPUT", "TEXTAREA", "SELECT"].includes(document.activeElement && document.activeElement.tagName)) return;
      if (e.key === "?" || (e.shiftKey && e.key === "/")) {
        e.preventDefault();
        $("shortcutsModal").classList.toggle("hidden");
        return;
      }
      if (e.key === "Escape") {
        $("shortcutsModal").classList.add("hidden");
        $("importModal").classList.add("hidden");
        if (state.liveRec) toggleLiveRec(false);
        return;
      }
      if (!state.project) return;

      // Priority 1: Live DFJK / Arrow Recording Keys
      if (state.liveRec && !e.ctrlKey && !e.metaKey && !e.altKey && handleLiveRecKeyDown(e)) return;

      // Priority 2: Dedicated Pro Vertical Chart Editor shortcuts
      if (state.workspaceView === "chart" && window.ChartEditorPro && window.ChartEditorPro.handleKeyDown) {
        if (window.ChartEditorPro.handleKeyDown(e)) return;
      }

      if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "s") {
        e.preventDefault();
        if (state.customDirty) $("btnSaveCustomNotes").click();
        else if (!$("btnSaveMod").disabled) $("btnSaveMod").click();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "z") {
        e.preventDefault();
        $("btnUndoNote").click();
      } else if ((e.ctrlKey || e.metaKey) && e.key.toLowerCase() === "y") {
        e.preventDefault();
        $("btnRedoNote").click();
      } else if (e.code === "Space") {
        e.preventDefault();
        state.isPlaying ? stopAudio() : startAudio();
      } else if (e.key.toLowerCase() === "r" && !e.ctrlKey && !e.metaKey) {
        e.preventDefault();
        toggleLiveRec();
      } else if (e.key === "Backspace" || e.key === "Delete") {
        e.preventDefault();
        eraseNotesAtPlayhead(95);
      } else if (["1", "2", "3", "4", "5"].includes(e.key) && !e.ctrlKey && !e.altKey) {
        e.preventDefault();
        setDifficulty(ALL_DIFFS[parseInt(e.key, 10) - 1]);
      } else if (e.key.toLowerCase() === "m") {
        e.preventDefault();
        const order = ["full", "vocals", "inst"];
        setMixMode(order[(order.indexOf(state.mixMode) + 1) % order.length]);
      } else if (e.key.toLowerCase() === "s" && state.activeTab === "sections") {
        e.preventDefault();
        splitSectionAtCursor();
      } else if (e.code === "ArrowLeft") {
        e.preventDefault();
        seekTo(getCurrentTime() - (e.shiftKey ? 10 : 2));
      } else if (e.code === "ArrowRight") {
        e.preventDefault();
        seekTo(getCurrentTime() + (e.shiftKey ? 10 : 2));
      }
    });

    window.addEventListener("keyup", (e) => {
      if (state.liveRec) handleLiveRecKeyUp(e);
    });

    setupScrubberEvents();
    setupTimelineEvents();
    setupNoteGridEvents();
  }

  function setMixMode(mode) {
    state.mixMode = mode;
    document.querySelectorAll("#mixGroup button").forEach((b) => b.classList.toggle("active", b.dataset.mix === mode));
    document.querySelectorAll("#ceMixGroup button").forEach((b) => b.classList.toggle("active", b.dataset.mix === mode));
    applyMixGains();
  }

  function performUndo() {
    if (!state.undoStack.length || !state.project) return false;
    const last = state.undoStack.pop();
    const curSnap = JSON.stringify(state.project.chart.notes[last.diff] || []);
    state.redoStack.push({ diff: last.diff, snap: curSnap });
    state.project.chart.notes[last.diff] = JSON.parse(last.snap);
    markCustomDirty(true);
    updateDifficultyPills();
    showToast("↶ Cambio deshecho.");
    return true;
  }

  function performRedo() {
    if (!state.redoStack.length || !state.project) return false;
    const nxt = state.redoStack.pop();
    const curSnap = JSON.stringify(state.project.chart.notes[nxt.diff] || []);
    state.undoStack.push({ diff: nxt.diff, snap: curSnap });
    state.project.chart.notes[nxt.diff] = JSON.parse(nxt.snap);
    markCustomDirty(true);
    updateDifficultyPills();
    showToast("↷ Cambio rehecho.");
    return true;
  }

  function saveCustomNotesNow() {
    if (!state.project || !state.project.chart) return;
    runRebuild(false, { saveCustomNotesOnly: true, customNotes: state.project.chart.notes });
  }

  // =========================================================================
  // v10.5: BOYFRIEND MIX CHROMATIC VOICE & CUSTOM SPRITE CREATOR
  // =========================================================================
  const VOICE_MIX_HELP = {
    original: "Mantiene las voces originales de la canción tal cual (recomendado).",
    bf_full: "BETA Experimental: quita la voz original y Boyfriend canta toda la melodía sobre el instrumental puro.",
    duet_bf: "BETA Experimental: el Rival conserva la voz original y tú contestas con la voz de Boyfriend.",
    fnf_classic: "BETA Experimental: el Rival canta con su SoundFont/UTAU (Dad, Pico, Tankman, Mom...) y tú con Boyfriend.",
  };

  const VOICE_MIX_TAGS = {
    original: "Original",
    bf_full: "BETA · BF Mix",
    duet_bf: "BETA · Duelo",
    fnf_classic: "BETA · Mix FNF",
  };

  function populateChromaticSelects() {
    const list = state.chromatics || [];
    const bfSel = $("selBfChromatic");
    const rvSel = $("selRivalChromatic");
    if (bfSel) {
      const prev = bfSel.value;
      bfSel.innerHTML = "";
      const bfItems = list.filter((c) => c.role === "bf" || c.role === "any" || !c.builtin);
      for (const c of (bfItems.length ? bfItems : [{ id: "rvc_bf_kits", name: "🔥 Boyfriend IA RVC v2 (Kits.AI)", builtin: true }])) {
        const o = document.createElement("option");
        o.value = c.id;
        o.textContent = c.builtin ? c.name : `★ ${c.name}${c.kind === "rvc" ? "" : ` (${c.notes || 0} zonas)`}`;
        bfSel.appendChild(o);
      }
      if (prev && Array.from(bfSel.options).some((o) => o.value === prev)) bfSel.value = prev;
    }
    if (rvSel) {
      const prev = rvSel.value;
      rvSel.innerHTML = "";
      const rvItems = list.filter((c) => c.role === "rival" || c.role === "any" || !c.builtin);
      for (const c of (rvItems.length ? rvItems : [{ id: "auto_rival", name: "Auto según Skin del Rival (Recomendado)", builtin: true }])) {
        const o = document.createElement("option");
        o.value = c.id;
        o.textContent = c.builtin ? c.name : `★ ${c.name}${c.kind === "rvc" ? "" : ` (${c.notes || 0} zonas)`}`;
        rvSel.appendChild(o);
      }
      if (prev && Array.from(rvSel.options).some((o) => o.value === prev)) rvSel.value = prev;
    }
  }

  function refreshRvcPitchVisibility() {
    const mode = $("selVoiceMixMode") ? $("selVoiceMixMode").value : "original";
    const bfVal = $("selBfChromatic") ? $("selBfChromatic").value : "";
    const rvVal = $("selRivalChromatic") ? $("selRivalChromatic").value : "";
    const isRvc = (v) => v && (v.startsWith("rvc_") || v.startsWith("rvccustom-"));
    const showPitch = mode !== "original" && (isRvc(bfVal) || (mode === "fnf_classic" && isRvc(rvVal)));
    if ($("rvcPitchWrap")) $("rvcPitchWrap").classList.toggle("hidden", !showPitch);
  }

  function syncVoiceMixUI(mode, bfChromId, rivalChromId, rvcPitch) {
    const clean = (mode && mode in VOICE_MIX_HELP) ? mode : "original";
    if ($("selVoiceMixMode")) $("selVoiceMixMode").value = clean;
    if ($("lblVoiceMixTag")) $("lblVoiceMixTag").textContent = VOICE_MIX_TAGS[clean] || "Original";
    if ($("voiceMixHelp")) $("voiceMixHelp").textContent = VOICE_MIX_HELP[clean] || "";
    if ($("bfMixChromWrap")) $("bfMixChromWrap").classList.toggle("hidden", clean === "original");
    if ($("rivalChromCol")) $("rivalChromCol").classList.toggle("hidden", clean !== "fnf_classic");
    populateChromaticSelects();
    const normBf = (bfChromId === "auto_bf" || !bfChromId) ? "rvc_bf_kits" : (bfChromId === "sf2_bf_nyx_vowels" ? "sf2_bf_pro" : bfChromId);
    const normRv = (rivalChromId === "auto_dad" || !rivalChromId) ? "auto_rival" : rivalChromId;
    if (normBf && $("selBfChromatic") && Array.from($("selBfChromatic").options).some((o) => o.value === normBf)) {
      $("selBfChromatic").value = normBf;
    }
    if (normRv && $("selRivalChromatic") && Array.from($("selRivalChromatic").options).some((o) => o.value === normRv)) {
      $("selRivalChromatic").value = normRv;
    }
    if (rvcPitch !== undefined && $("selRvcPitch")) {
      const pv = String(rvcPitch === null ? "auto" : rvcPitch);
      if (Array.from($("selRvcPitch").options).some((o) => o.value === pv)) $("selRvcPitch").value = pv;
    }
    refreshRvcPitchVisibility();
  }

  function readFileAsBase64(file) {
    return new Promise((resolve, reject) => {
      const fr = new FileReader();
      fr.onload = () => resolve(String(fr.result || ""));
      fr.onerror = () => reject(new Error("No se pudo leer el archivo."));
      fr.readAsDataURL(file);
    });
  }

  function syncCustomSpriteModalUI() {
    const role = state.csRole || "player";
    const mode = state.csMode || "template";
    document.querySelectorAll("#csRoleGroup button").forEach((b) => b.classList.toggle("active", b.dataset.csrole === role));
    document.querySelectorAll("#csModeGroup button").forEach((b) => b.classList.toggle("active", b.dataset.csmode === mode));

    const lnk = $("lnkDownloadSpriteTpl");
    if (lnk) {
      lnk.href = `/api/custom-sprites/template?role=${encodeURIComponent(role)}`;
      lnk.textContent = role === "player"
        ? "⬇ Plantilla Boyfriend PNG"
        : (role === "opponent" ? "⬇ Plantilla Rival PNG" : "⬇ Plantilla Bocina (GF) PNG");
    }
    if ($("csTemplateBar")) $("csTemplateBar").classList.toggle("hidden", mode === "psych_port");
    if ($("csPsychJsonSlot")) $("csPsychJsonSlot").classList.toggle("hidden", mode !== "psych_port");
    if ($("csXmlSlot")) $("csXmlSlot").classList.toggle("hidden", mode !== "sparrow" && mode !== "psych_port");
    if ($("csIconSlot")) $("csIconSlot").classList.toggle("hidden", role === "girlfriend");

    if ($("csMainImgTitle") && $("csMainImgSub")) {
      if (mode === "template") {
        $("csMainImgTitle").textContent = "Subir Plantilla PNG rellena";
        $("csMainImgSub").textContent = role === "girlfriend"
          ? "4 cuadros (Baile Izq, Baile Der, Cheer, Asustada) · Fondo transparente"
          : "5 cuadros (Idle, ←, ↓, ↑, →) · Fondo transparente recomendado";
      } else if (mode === "single") {
        $("csMainImgTitle").textContent = "Subir 1 imagen PNG de tu personaje";
        $("csMainImgSub").textContent = "El Studio genera automáticamente las animaciones de baile y flechas";
      } else if (mode === "psych_port") {
        $("csMainImgTitle").textContent = "Subir Spritesheet del personaje Psych (.png)";
        $("csMainImgSub").textContent = "La imagen PNG de images/characters/ de tu mod de Psych Engine";
      } else {
        $("csMainImgTitle").textContent = "Subir hoja Sparrow (.png)";
        $("csMainImgSub").textContent = "Spritesheet exportado de Adobe Animate, Psych Engine o GameBanana";
      }
    }
    if ($("btnCreateCustomSprite")) {
      $("btnCreateCustomSprite").textContent = mode === "psych_port"
        ? "🔄 Convertir Psych → FNF Mobile y Aplicar"
        : "✨ Crear Skin y Aplicar";
    }
  }

  function openCustomSpriteModal(defaultRole = "player") {
    state.csRole = ["player", "opponent", "girlfriend"].includes(defaultRole) ? defaultRole : "player";
    state.csMode = "template";
    state.csImgB64 = null;
    state.csXmlB64 = null;
    state.csIconB64 = null;
    state.csPsychJsonB64 = null;
    if ($("csMainImgInput")) $("csMainImgInput").value = "";
    if ($("csXmlInput")) $("csXmlInput").value = "";
    if ($("csIconInput")) $("csIconInput").value = "";
    if ($("csPsychJsonInput")) $("csPsychJsonInput").value = "";
    if ($("csPsychJsonSub")) $("csPsychJsonSub").textContent = "Sube el archivo characters/tu_personaje.json de Psych Engine (convierte animaciones, offsets, escala y colores)";
    if ($("csInpName")) $("csInpName").value = "";
    if ($("csRngScale")) $("csRngScale").value = "1.00";
    if ($("csLblScale")) $("csLblScale").textContent = "1.00x";
    if ($("csChkPixel")) $("csChkPixel").checked = false;
    if ($("csChkFlipX")) $("csChkFlipX").checked = (state.csRole === "player");
    if ($("csLiveThumb")) { $("csLiveThumb").src = ""; $("csLiveThumb").classList.add("hidden"); }
    if ($("csLiveEmpty")) $("csLiveEmpty").classList.remove("hidden");
    if ($("csXmlSub")) $("csXmlSub").textContent = "Obligatorio en Modo Sparrow (Adobe Animate / GameBanana)";
    if ($("csIconSub")) $("csIconSub").textContent = "Si lo dejas vacío, se crea automático recortando la cara";
    syncCustomSpriteModalUI();
    renderCustomSkinsList();
    if ($("customSpriteModal")) $("customSpriteModal").classList.remove("hidden");
  }

  function renderCustomSkinsList() {
    const wrap = $("csSavedList");
    const cnt = $("csSavedCount");
    const items = state.customCharacters || [];
    if (cnt) cnt.textContent = String(items.length);
    if (!wrap) return;
    if (!items.length) {
      wrap.innerHTML = `<div class="empty-hint" style="grid-column:1/-1; padding:10px;">Aún no creas sprites personalizados. ¡Descarga una plantilla o sube un PNG arriba!</div>`;
      return;
    }
    const roleNames = { player: "Jugador (BF)", opponent: "Rival", girlfriend: "Bocina (GF)" };
    wrap.innerHTML = "";
    for (const ch of items) {
      const card = document.createElement("div");
      card.className = "cs-saved-card";
      card.innerHTML = `
        <img src="/api/characters/${encodeURIComponent(ch.id)}/preview?v=${state.charPreviewVer}" alt="${escapeHtml(ch.name)}" />
        <div class="cs-saved-meta">
          <strong>${escapeHtml(ch.name)}</strong>
          <span>${escapeHtml(roleNames[ch.role] || ch.role)} · ${ch.scale || 1}x</span>
        </div>
        <div class="cs-saved-acts">
          <button type="button" class="btn-mini cs-use-btn" title="Seleccionar en la canción actual">Usar</button>
          <a class="btn-mini" href="/api/custom-sprites/download-mobile-zip?id=${encodeURIComponent(ch.id)}" download title="Descargar este personaje como ZIP listo para FNF Mobile (Android)">⬇ Mobile</a>
          <button type="button" class="btn-mini btn-danger cs-del-btn" title="Eliminar skin">✕</button>
        </div>
      `;
      card.querySelector(".cs-use-btn").onclick = () => {
        const selId = ch.role === "player" ? "selPlayerChar" : (ch.role === "girlfriend" ? "selGfChar" : "selOpponentChar");
        const modSelId = ch.role === "player" ? "modSelPlayerChar" : (ch.role === "girlfriend" ? "modSelGfChar" : "modSelOpponentChar");
        if ($(selId)) $(selId).value = ch.id;
        if ($(modSelId)) $(modSelId).value = ch.id;
        syncStudioCharPreviews();
        syncModalCharPreviews();
        if (ch.role === "opponent") loadTvCalibForChar(ch.id);
        if ($("customSpriteModal")) $("customSpriteModal").classList.add("hidden");
        showToast(`Skin "${ch.name}" seleccionada. Pulsa "Guardar en FNF" para aplicarla a tu canción.`);
      };
      card.querySelector(".cs-del-btn").onclick = async () => {
        if (!confirm(`¿Eliminar tu skin personalizada "${ch.name}"?`)) return;
        try {
          const res = await fetch("/api/custom-sprites/delete", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ id: ch.id }),
          });
          const d = await safeReadJson(res);
          if (!d.ok) throw new Error(d.error || "Error eliminando skin");
          state.charPreviewVer = Date.now();
          state.characters = d.characters || state.characters;
          state.customCharacters = d.customCharacters || [];
          populateCharSelect($("selPlayerChar"), state.characters.players, "bf");
          populateCharSelect($("modSelPlayerChar"), state.characters.players, "bf");
          populateCharSelect($("selOpponentChar"), state.characters.opponents, "dad");
          populateCharSelect($("modSelOpponentChar"), state.characters.opponents, "dad");
          populateCharSelect($("selGfChar"), state.characters.girlfriends, "gf");
          populateCharSelect($("modSelGfChar"), state.characters.girlfriends, "gf");
          syncStudioCharPreviews();
          syncModalCharPreviews();
          renderCustomSkinsList();
          showToast(`Skin "${ch.name}" eliminada.`);
        } catch (err) {
          showToast(err.message || "Error eliminando skin", true);
        }
      };
      wrap.appendChild(card);
    }
  }

  function bindCustomSpriteAndBfMixEvents() {
    if ($("selVoiceMixMode")) {
      $("selVoiceMixMode").onchange = () => {
        syncVoiceMixUI($("selVoiceMixMode").value);
        if ($("selVoiceMixMode").value !== "original") {
          showToast("Modo BF Mix (BETA experimental) elegido. Pulsa '🎤 Aplicar BF Mix (BETA)' para probarlo.");
        }
      };
    }
    if ($("selBfChromatic")) $("selBfChromatic").onchange = refreshRvcPitchVisibility;
    if ($("selRivalChromatic")) $("selRivalChromatic").onchange = refreshRvcPitchVisibility;
    if ($("btnApplyBfMix")) {
      $("btnApplyBfMix").onclick = () => runRebuild(false);
    }
    if ($("btnUploadChromatic") && $("chromUploadInput")) {
      $("btnUploadChromatic").onclick = () => $("chromUploadInput").click();
      $("chromUploadInput").onchange = async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        const baseName = f.name.replace(/\.[^.]+$/, "").slice(0, 28);
        const isRvc = /\.(zip|pth)$/i.test(f.name);
        const isSf2 = /\.sf2$/i.test(f.name);
        $("btnUploadChromatic").disabled = true;
        $("btnUploadChromatic").textContent = isRvc ? "Validando RVC v2..." : (isSf2 ? "Calibrando .SF2..." : "Procesando .WAV...");
        try {
          const res = await fetch("/api/bf-mix/upload-chromatic", {
            method: "POST",
            headers: {
              "X-Filename": encodeURIComponent(f.name),
              "X-Chromatic-Name": encodeURIComponent(baseName),
              "X-Chromatic-Role": "any",
            },
            body: f,
          });
          const d = await safeReadJson(res);
          if (!d.ok) throw new Error(d.error || "Error subiendo modelo RVC / SoundFont / Chromatic");
          state.chromatics = d.chromatics || state.chromatics;
          populateChromaticSelects();
          if (d.chromatic && d.chromatic.id && $("selBfChromatic")) {
            $("selBfChromatic").value = d.chromatic.id;
          }
          refreshRvcPitchVisibility();
          showToast(`¡Voz "${d.chromatic.name}" instalada! Pulsa 🎤 Aplicar BF Mix (BETA).`);
        } catch (err) {
          showToast(err.message || "Error procesando archivo RVC / .SF2 / .WAV", true);
        } finally {
          $("btnUploadChromatic").disabled = false;
          $("btnUploadChromatic").textContent = "+ Subir RVC / .SF2 / .WAV";
          e.target.value = "";
        }
      };
    }

    if ($("btnOpenCustomSprite")) {
      $("btnOpenCustomSprite").onclick = () => openCustomSpriteModal("player");
    }
    if ($("btnOpenCustomSpriteFromImport")) {
      $("btnOpenCustomSpriteFromImport").onclick = () => openCustomSpriteModal("opponent");
    }
    if ($("btnCloseCustomSprite")) {
      $("btnCloseCustomSprite").onclick = () => $("customSpriteModal").classList.add("hidden");
    }
    if ($("csRoleGroup")) {
      $("csRoleGroup").onclick = (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        state.csRole = b.dataset.csrole;
        if ($("csChkFlipX")) $("csChkFlipX").checked = (state.csRole === "player");
        syncCustomSpriteModalUI();
      };
    }
    if ($("csModeGroup")) {
      $("csModeGroup").onclick = (e) => {
        const b = e.target.closest("button");
        if (!b) return;
        state.csMode = b.dataset.csmode;
        syncCustomSpriteModalUI();
      };
    }
    if ($("csRngScale")) {
      $("csRngScale").oninput = (e) => {
        if ($("csLblScale")) $("csLblScale").textContent = `${parseFloat(e.target.value || "1").toFixed(2)}x`;
      };
    }
    if ($("csMainImgInput")) {
      $("csMainImgInput").onchange = async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        try {
          state.csImgB64 = await readFileAsBase64(f);
          if ($("csMainImgTitle")) $("csMainImgTitle").textContent = `✅ ${f.name}`;
          if ($("csLiveThumb")) {
            $("csLiveThumb").src = state.csImgB64;
            $("csLiveThumb").classList.remove("hidden");
          }
          if ($("csLiveEmpty")) $("csLiveEmpty").classList.add("hidden");
          if ($("csInpName") && !$("csInpName").value.trim()) {
            $("csInpName").value = f.name.replace(/\.[^.]+$/, "").replace(/^Plantilla_/i, "").slice(0, 28);
          }
        } catch (err) {
          showToast(err.message || "Error leyendo imagen", true);
        }
      };
    }
    if ($("csXmlInput")) {
      $("csXmlInput").onchange = async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        try {
          state.csXmlB64 = await readFileAsBase64(f);
          if ($("csXmlSub")) $("csXmlSub").textContent = `✅ ${f.name}`;
        } catch (err) {
          showToast(err.message || "Error leyendo XML", true);
        }
      };
    }
    if ($("csIconInput")) {
      $("csIconInput").onchange = async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        try {
          state.csIconB64 = await readFileAsBase64(f);
          if ($("csIconSub")) $("csIconSub").textContent = `✅ ${f.name}`;
        } catch (err) {
          showToast(err.message || "Error leyendo icono", true);
        }
      };
    }
    if ($("csPsychJsonInput")) {
      $("csPsychJsonInput").onchange = async (e) => {
        const f = e.target.files && e.target.files[0];
        if (!f) return;
        try {
          state.csPsychJsonB64 = await readFileAsBase64(f);
          const txt = await f.text();
          const pj = JSON.parse(txt);
          const nAnims = Array.isArray(pj.animations) ? pj.animations.length : 0;
          if ($("csPsychJsonSub")) $("csPsychJsonSub").textContent = `✅ ${f.name} (${nAnims} animaciones detectadas)`;
          if ($("csInpName") && !$("csInpName").value.trim()) {
            $("csInpName").value = (pj.healthicon || f.name.replace(/\.json$/i, "")).slice(0, 28);
          }
          if (typeof pj.scale === "number" && $("csRngScale")) {
            const sc = Math.max(0.5, Math.min(2.0, pj.scale));
            $("csRngScale").value = sc.toFixed(2);
            if ($("csLblScale")) $("csLblScale").textContent = `${sc.toFixed(2)}x`;
          }
          if (typeof pj.no_antialiasing === "boolean" && $("csChkPixel")) $("csChkPixel").checked = pj.no_antialiasing;
          if (typeof pj.flip_x === "boolean" && $("csChkFlipX")) $("csChkFlipX").checked = pj.flip_x;
          if (Array.isArray(pj.healthbar_colors) && pj.healthbar_colors.length >= 3 && $("csInpColor")) {
            const toHex = (n) => Math.max(0, Math.min(255, Math.round(Number(n) || 0))).toString(16).padStart(2, "0");
            $("csInpColor").value = `#${toHex(pj.healthbar_colors[0])}${toHex(pj.healthbar_colors[1])}${toHex(pj.healthbar_colors[2])}`;
          }
        } catch (err) {
          showToast("El archivo .json no parece un JSON válido de Psych Engine.", true);
        }
      };
    }
    if ($("btnCreateCustomSprite")) {
      $("btnCreateCustomSprite").onclick = async () => {
        if (state.csMode === "psych_port" && !state.csPsychJsonB64) {
          showToast("Sube primero el archivo .json del personaje de Psych Engine.", true);
          return;
        }
        if (!state.csImgB64) {
          showToast("Sube primero la imagen PNG (tu plantilla rellena, PNG o Sparrow).", true);
          return;
        }
        if ((state.csMode === "sparrow" || state.csMode === "psych_port") && !state.csXmlB64) {
          showToast("Debes subir también el archivo .xml de animaciones Sparrow.", true);
          return;
        }
        const btn = $("btnCreateCustomSprite");
        btn.disabled = true;
        btn.textContent = state.csMode === "psych_port" ? "Convirtiendo Psych → FNF Mobile..." : "Empaquetando Sparrow + Icono...";
        try {
          const endpoint = state.csMode === "psych_port" ? "/api/custom-sprites/convert-psych" : "/api/custom-sprites/create";
          const payload = state.csMode === "psych_port"
            ? {
                name: ($("csInpName") ? $("csInpName").value.trim() : "") || "",
                role: state.csRole,
                psychJsonBase64: state.csPsychJsonB64,
                imageBase64: state.csImgB64,
                xmlBase64: state.csXmlB64,
                iconBase64: state.csIconB64,
                scale: parseFloat($("csRngScale") ? $("csRngScale").value : "1") || 1.0,
                isPixel: Boolean($("csChkPixel") && $("csChkPixel").checked),
                flipX: Boolean($("csChkFlipX") && $("csChkFlipX").checked),
              }
            : {
                name: ($("csInpName") ? $("csInpName").value.trim() : "") || "",
                role: state.csRole,
                mode: state.csMode,
                imageBase64: state.csImgB64,
                xmlBase64: state.csMode === "sparrow" ? state.csXmlB64 : null,
                iconBase64: state.csIconB64,
                scale: parseFloat($("csRngScale") ? $("csRngScale").value : "1") || 1.0,
                isPixel: Boolean($("csChkPixel") && $("csChkPixel").checked),
                flipX: Boolean($("csChkFlipX") && $("csChkFlipX").checked),
                iconColor: ($("csInpColor") ? $("csInpColor").value : "#38bdf8"),
              };
          const res = await fetch(endpoint, {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify(payload),
          });
          const d = await safeReadJson(res);
          if (!d.ok) throw new Error(d.error || "Error creando skin personalizada");
          state.charPreviewVer = Date.now();
          state.characters = d.characters || state.characters;
          state.customCharacters = d.customCharacters || [];

          populateCharSelect($("selPlayerChar"), state.characters.players, "bf");
          populateCharSelect($("modSelPlayerChar"), state.characters.players, "bf");
          populateCharSelect($("selOpponentChar"), state.characters.opponents, "dad");
          populateCharSelect($("modSelOpponentChar"), state.characters.opponents, "dad");
          populateCharSelect($("selGfChar"), state.characters.girlfriends, "gf");
          populateCharSelect($("modSelGfChar"), state.characters.girlfriends, "gf");

          const ch = d.character;
          if (ch && ch.id) {
            const selId = ch.role === "player" ? "selPlayerChar" : (ch.role === "girlfriend" ? "selGfChar" : "selOpponentChar");
            const modSelId = ch.role === "player" ? "modSelPlayerChar" : (ch.role === "girlfriend" ? "modSelGfChar" : "modSelOpponentChar");
            if ($(selId)) $(selId).value = ch.id;
            if ($(modSelId)) $(modSelId).value = ch.id;
            if (ch.role === "opponent") loadTvCalibForChar(ch.id);
          }
          syncStudioCharPreviews();
          syncModalCharPreviews();
          renderCustomSkinsList();
          if ($("skinGalleryBox") && !$("skinGalleryBox").classList.contains("hidden")) {
            renderSkinGallery(state.skinGalleryRole);
          }
          showToast(`✨ ¡Skin "${ch.name}" creada y seleccionada! Pulsa "Guardar en FNF" para aplicarla.`);
          if ($("customSpriteModal")) $("customSpriteModal").classList.add("hidden");
        } catch (err) {
          showToast(err.message || "Error creando skin personalizada", true);
        } finally {
          btn.disabled = false;
          btn.textContent = "✨ Crear Skin y Aplicar";
        }
      };
    }
  }

  // Expose clean shared API for chart_editor_pro.js & playlists_ui.js
  window.StudioBridge = {
    state,
    ALL_DIFFS,
    DIFF_LABELS,
    DEFAULT_SPEEDS,
    SEC_META,
    LANE_COLORS,
    LANE_ANGLES,
    showToast,
    fmtTime,
    fmtShort,
    escapeHtml,
    drawArrow,
    getCurrentTime,
    startAudio,
    stopAudio,
    seekTo,
    setMixMode,
    setDifficulty,
    setWorkspaceView,
    toggleLiveRec,
    pushUndo,
    undo: performUndo,
    redo: performRedo,
    markCustomDirty,
    dedupeSortNotes,
    updateDifficultyPills,
    saveCustomNotes: saveCustomNotesNow,
    playHitsound,
    ensureAudioCtx,
    refreshStatus,
    openProject,
    findSectionAt,
  };

  bindEvents();
  refreshStatus().then(() => {
    if (state.modSongs.length > 0) openProject(state.modSongs[0].id);
  });
  requestAnimationFrame(animLoop);
})();
