(() => {
  const $ = (id) => document.getElementById(id);
  const B = window.StudioBridge;
  if (!B) return;

  // Visual column order (left -> right):
  //   0..3 = Rival (d = 4, 5, 6, 7) -> ← ↓ ↑ →
  //   4..7 = Boyfriend (d = 0, 1, 2, 3) -> ← ↓ ↑ →
  const COL_TO_D = [4, 5, 6, 7, 0, 1, 2, 3];
  const D_TO_COL = [4, 5, 6, 7, 0, 1, 2, 3];
  const LANE_NAMES = [
    "BF ←", "BF ↓", "BF ↑", "BF →",
    "Rival ←", "Rival ↓", "Rival ↑", "Rival →",
  ];
  const ZOOM_LEVELS = [0.75, 1, 1.5, 2, 3];
  const SNAP_STEPS = [4, 8, 12, 16, 24, 32, 0];
  const BASE_PX_PER_BEAT = 104;
  const GRID_TOP_PAD = 36;
  const DEFAULT_PAT_HINT = "Pasa el cursor sobre un botón para ver qué hace. Si el compás está vacío, crea flechas nuevas.";

  const ce = {
    tool: "brush",          // brush | select | erase
    snap: 16,               // 4, 8, 12, 16, 24, 32, 0 (free)
    zoom: 1.5,              // 0.75 .. 3
    waveMode: "side",       // side | vocals | inst | both | off
    metronome: false,
    autoFollow: true,
    stepEntry: false,
    gridPhaseSec: 0,        // Beat-phase alignment offset computed from song beats

    // Loop measure state
    loopActive: false,
    loopBars: 1,            // 1 or 2 measures
    loopStartSec: 0,
    loopEndSec: 0,

    // Pattern panel state
    patScope: "measure",    // measure | selection | section
    patSide: "bf",          // bf | opp | both
    hoverPattern: null,     // pattern key being hovered for live ghost preview

    // Video preview state
    hasVideo: false,
    videoMode: "overlay",   // overlay | only | off
    lastVideoSyncAt: 0,

    // Selection & clipboard
    selectedKeys: new Set(),
    clipboard: [],
    hover: null,            // { col, d, sec, snappedSec, note, part, inRuler }
    drag: null,             // active drag gesture
    scrubDragging: false,
    lastMetronomeBeat: -1,
    lastScheduledGridMs: -1,
    lastHeaderSig: "",
    lastCurSec: 0,
    laneFlash: [0, 0, 0, 0, 0, 0, 0, 0],
    userScrollPauseUntil: 0,
  };

  function noteKey(n) {
    return `${Math.round(n.t * 100)}_${n.d}`;
  }

  function getProject() { return B.state.project; }

  function getNotes() {
    const p = getProject();
    if (!p || !p.chart || !p.chart.notes) return [];
    const d = B.state.diff;
    if (!p.chart.notes[d]) p.chart.notes[d] = [];
    return p.chart.notes[d];
  }

  function setNotes(arr) {
    const p = getProject();
    if (!p || !p.chart) return;
    p.chart.notes[B.state.diff] = B.dedupeSortNotes(arr);
  }

  function getBpm() {
    const p = getProject();
    return Math.max(40, Math.min(320, Number((p && p.bpm) || 120)));
  }

  function secPerBeat() { return 60.0 / getBpm(); }
  function secPerMeasure() { return secPerBeat() * 4.0; }
  function pxPerBeat() { return BASE_PX_PER_BEAT * ce.zoom; }
  function pxPerSec() { return pxPerBeat() / secPerBeat(); }
  // Standard FNF 1/16 square height (16 squares per measure, 4 squares per beat — Psych/V-Slice standard)
  function baseStepPx() { return pxPerBeat() / 4.0; }
  function noteCenterY(sec) { return timeToY(sec) + baseStepPx() * 0.5; }

  // Standard FNF Conductor alignment: Measure #1 ALWAYS starts at 0:00.000
  // so Playhead 0:00, Measure #1, and every square cell stay 100% locked together.
  function computeGridPhase() {
    return 0;
  }

  function timeToY(sec) { return GRID_TOP_PAD + sec * pxPerSec(); }
  function yToTime(y) {
    const p = getProject();
    const dur = (p && p.duration) || 1;
    return Math.max(0, Math.min(dur, (y - GRID_TOP_PAD) / pxPerSec()));
  }

  function stepDurationSec() {
    if (ce.snap <= 0) return secPerBeat() / 4.0;
    return secPerMeasure() / ce.snap;
  }

  // Nearest-step snap (for live recording, quantize, keyboard nudging)
  function snapSec(sec) {
    const p = getProject();
    const dur = (p && p.duration) || 1;
    const clamped = Math.max(0, Math.min(dur, sec));
    if (ce.snap <= 0) return Math.round(clamped * 1000) / 1000;
    const step = secPerMeasure() / ce.snap;
    const k = Math.max(0, Math.round((clamped - ce.gridPhaseSec) / step));
    const snapped = ce.gridPhaseSec + k * step;
    return Math.max(0, Math.min(dur, Math.round(snapped * 10000) / 10000));
  }

  // Exact square-cell snap for mouse hover & click-to-place:
  // clicking anywhere INSIDE square k ALWAYS places the note INSIDE square k!
  function snapCellSec(sec) {
    const p = getProject();
    const dur = (p && p.duration) || 1;
    const clamped = Math.max(0, Math.min(dur, sec));
    if (ce.snap <= 0) return Math.round(clamped * 1000) / 1000;
    const step = secPerMeasure() / ce.snap;
    const k = Math.max(0, Math.floor((clamped - ce.gridPhaseSec + 1e-6) / step));
    const snapped = ce.gridPhaseSec + k * step;
    return Math.max(0, Math.min(dur, Math.round(snapped * 10000) / 10000));
  }

  function measureIndexAt(sec) {
    const m = Math.floor((sec - ce.gridPhaseSec + 0.0005) / secPerMeasure()) + 1;
    return Math.max(1, m);
  }

  function measureBounds(mIdx) {
    const p = getProject();
    const dur = (p && p.duration) || 1;
    const spm = secPerMeasure();
    const t0 = Math.max(0, ce.gridPhaseSec + (Math.max(1, mIdx) - 1) * spm);
    const t1 = Math.min(dur, t0 + spm);
    return { t0, t1, idx: Math.max(1, mIdx) };
  }

  function hasSyncedLyrics() {
    const p = getProject();
    return Boolean(p && Array.isArray(p.syncedLyrics) && p.syncedLyrics.length > 0);
  }

  // Responsive, pixel-synced column metrics (0px clipping on desktop AND 390px mobile!)
  function getGridMetrics(vw) {
    const isMobile = vw < 430;
    const isCompact = vw < 560;
    const rulerW = isMobile ? 36 : (isCompact ? 48 : 58);
    const showSideWave = ce.waveMode === "side";
    const waveW = showSideWave ? (isMobile ? 20 : (isCompact ? 34 : 44)) : 0;
    const sepW = isMobile ? 6 : 8;
    const showLyric = !isCompact && hasSyncedLyrics() && vw >= 620;
    const lyricW = showLyric ? Math.min(148, Math.max(106, Math.floor(vw * 0.21))) : 0;
    const usable = Math.max(180, vw - rulerW - waveW - sepW - lyricW);
    const cw = Math.max(24, Math.min(72, Math.floor(usable / 8)));
    const gx0 = rulerW + waveW;
    const sepX = gx0 + 4 * cw;
    const gxEnd = gx0 + 8 * cw + sepW;
    return { rulerW, waveW, showSideWave, sepW, cw, gx0, sepX, gxEnd, showLyric, lyricW };
  }

  function syncHeaderGeometry(m, scrollbarW = 0) {
    const sig = `${m.rulerW}_${m.waveW}_${m.cw}_${m.sepW}_${m.showSideWave ? 1 : 0}_${m.showLyric ? 1 : 0}_${scrollbarW}`;
    if (sig === ce.lastHeaderSig) return;
    ce.lastHeaderSig = sig;
    const center = document.querySelector(".ce-center");
    if (center) {
      center.style.setProperty("--ce-ruler-w", `${m.rulerW}px`);
      center.style.setProperty("--ce-wave-w", `${m.waveW}px`);
      center.style.setProperty("--ce-lane-w", `${m.cw}px`);
      center.style.setProperty("--ce-sep-w", `${m.sepW}px`);
    }
    const hdr = $("ceGridHeader");
    if (hdr) hdr.style.paddingRight = `${scrollbarW}px`;
    const hw = $("ceHdrWave");
    if (hw) hw.classList.toggle("collapsed", !m.showSideWave);
    const hl = $("ceHdrLyric");
    if (hl) hl.classList.toggle("collapsed", !m.showLyric);
  }

  function colToX(col, m) {
    return col < 4 ? (m.gx0 + col * m.cw) : (m.gx0 + col * m.cw + m.sepW);
  }

  function xToCol(x, m) {
    if (x < m.gx0 || x > m.gxEnd) return -1;
    if (x < m.sepX) return Math.floor((x - m.gx0) / m.cw);
    if (x < m.sepX + m.sepW) return -1;
    const c = 4 + Math.floor((x - (m.sepX + m.sepW)) / m.cw);
    return (c >= 4 && c <= 7) ? c : -1;
  }

  function syncSpacerHeight() {
    const p = getProject();
    const sp = $("ceGridSpacer");
    if (!p || !sp) return;
    const totalH = Math.ceil(GRID_TOP_PAD + (p.duration || 10) * pxPerSec() + 340);
    sp.style.height = `${totalH}px`;
  }

  function scrollToTime(sec, center = true) {
    const sc = $("ceGridScroll");
    if (!sc) return;
    const targetY = timeToY(sec);
    const offset = center ? Math.max(70, sc.clientHeight * 0.28) : 90;
    sc.scrollTop = Math.max(0, targetY - offset);
  }

  function findNoteAt(x, y, m) {
    const notes = getNotes();
    const cellH = baseStepPx();
    const hitX = Math.max(13, m.cw * 0.46);
    const hitY = Math.max(10, Math.min(22, cellH * 0.46));
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i];
      const col = D_TO_COL[n.d];
      if (col === undefined) continue;
      const cx = colToX(col, m) + m.cw / 2;
      const cy = noteCenterY(n.t / 1000.0);
      if (n.l && n.l > 20) {
        const yEnd = noteCenterY((n.t + n.l) / 1000.0);
        if (Math.abs(x - cx) <= Math.max(14, m.cw * 0.30) && Math.abs(y - yEnd) <= 10) {
          return { note: n, idx: i, part: "hold" };
        }
      }
      if (Math.abs(x - cx) <= hitX && Math.abs(y - cy) <= hitY) {
        return { note: n, idx: i, part: "head" };
      }
    }
    return null;
  }

  function getSelectedNotes() {
    const notes = getNotes();
    if (!ce.selectedKeys.size) return [];
    return notes.filter((n) => ce.selectedKeys.has(noteKey(n)));
  }

  function selectNotes(list, additive = false) {
    if (!additive) ce.selectedKeys.clear();
    for (const n of list) ce.selectedKeys.add(noteKey(n));
    if (ce.selectedKeys.size >= 2) {
      setPatScope("selection", false);
    } else if (ce.selectedKeys.size === 0 && ce.patScope === "selection") {
      setPatScope("measure", false);
    }
    updateInspector();
  }

  function clearSelection() {
    ce.selectedKeys.clear();
    if (ce.patScope === "selection") setPatScope("measure", false);
    updateInspector();
  }

  function setPatScope(scope, userInitiated = true) {
    ce.patScope = scope;
    document.querySelectorAll("#ceScopeGroup button").forEach((b) => {
      b.classList.toggle("active", b.dataset.cescope === scope);
    });
    if (userInitiated && scope === "selection" && ce.selectedKeys.size === 0) {
      B.showToast("Arrastra con Shift+Clic (o modo Seleccionar) para elegir notas primero.");
    }
    updateScopeBadge();
  }

  function setPatSide(side) {
    ce.patSide = side;
    document.querySelectorAll("#ceSideGroup button").forEach((b) => {
      b.classList.toggle("active", b.dataset.ceside === side);
    });
    updateScopeBadge();
  }

  function sideMatchesNote(n, side) {
    if (side === "bf") return n.d < 4;
    if (side === "opp") return n.d >= 4;
    return true;
  }

  function getTargetRange(curSec) {
    const p = getProject();
    if (!p) return { t0: 0, t1: 0, label: "Compás #1", mode: "measure", mIdx: 1 };
    const mIdx = measureIndexAt(curSec);
    if (ce.patScope === "selection" && ce.selectedKeys.size > 0) {
      const sel = getSelectedNotes();
      if (sel.length > 0) {
        const ts = sel.map((n) => n.t / 1000.0);
        return {
          t0: Math.min(...ts),
          t1: Math.max(...ts) + 0.01,
          label: `${sel.length} sel.`,
          mode: "selection",
          mIdx,
          notes: sel.filter((n) => sideMatchesNote(n, ce.patSide)),
        };
      }
    }
    if (ce.patScope === "section") {
      const found = B.findSectionAt(curSec);
      const secObj = found ? found.sec : null;
      if (secObj) {
        const notes = getNotes().filter((n) => {
          const ts = n.t / 1000.0;
          return ts >= secObj.t0 - 0.005 && ts < secObj.t1 - 0.002 && sideMatchesNote(n, ce.patSide);
        });
        return { t0: secObj.t0, t1: secObj.t1, label: "Sección", mode: "section", mIdx, notes };
      }
    }
    const mb = measureBounds(mIdx);
    const notes = getNotes().filter((n) => {
      const ts = n.t / 1000.0;
      return ts >= mb.t0 - 0.005 && ts < mb.t1 - 0.002 && sideMatchesNote(n, ce.patSide);
    });
    return { t0: mb.t0, t1: mb.t1, label: `Compás #${mIdx}`, mode: "measure", mIdx, notes };
  }

  function updateScopeBadge(curSec = B.getCurrentTime()) {
    const mIdx = measureIndexAt(curSec);
    const mbBtn = $("ceScopeMeasureBtn");
    if (mbBtn) mbBtn.textContent = `Compás #${mIdx}`;
    const sbBtn = $("ceScopeSelBtn");
    if (sbBtn) sbBtn.textContent = ce.selectedKeys.size > 0 ? `Sel. (${ce.selectedKeys.size})` : "Selección";

    const badge = $("cePatScope");
    if (!badge) return;
    const tgt = getTargetRange(curSec);
    const cnt = (tgt.notes || []).length;
    if (cnt > 0) {
      badge.textContent = `${tgt.label} · ${cnt} notas`;
      badge.classList.remove("empty-stamp");
    } else {
      badge.textContent = `${tgt.label} · Vacío (crea)`;
      badge.classList.add("empty-stamp");
    }
  }

  // =========================================================================
  // LOOP MEASURE CONTROLS
  // =========================================================================
  function updateLoopButtons() {
    const label = !ce.loopActive
      ? "⟲ Bucle"
      : (ce.loopBars === 2 ? "⟲ 2 compases" : "⟲ 1 compás");
    const prevLabel = !ce.loopActive
      ? "⟲ Repetir compás"
      : (ce.loopBars === 2 ? "⟲ Bucle: 2 comp." : "⟲ Bucle: 1 comp.");
    const b1 = $("ceBtnLoop");
    if (b1) {
      b1.classList.toggle("active", ce.loopActive);
      b1.textContent = label;
    }
    const b2 = $("ceBtnPrevLoop");
    if (b2) {
      b2.classList.toggle("active", ce.loopActive);
      b2.textContent = prevLabel;
    }
  }

  function setLoopAtTime(sec, bars) {
    const p = getProject();
    if (!p) return;
    const mIdx = measureIndexAt(sec);
    const mb = measureBounds(mIdx);
    const dur = p.duration || 1;
    ce.loopActive = true;
    ce.loopBars = bars;
    ce.loopStartSec = mb.t0;
    ce.loopEndSec = Math.min(dur, mb.t0 + secPerMeasure() * bars);
    updateLoopButtons();
  }

  function toggleLoop(forceBars = null) {
    const cur = B.getCurrentTime();
    if (forceBars !== null) {
      if (ce.loopActive && ce.loopBars === forceBars) {
        ce.loopActive = false;
        updateLoopButtons();
        B.showToast("Bucle desactivado.");
      } else {
        setLoopAtTime(cur, forceBars);
        B.showToast(`⟲ Bucle activo: ${forceBars} compás${forceBars > 1 ? "es" : ""} desde Compás #${measureIndexAt(ce.loopStartSec)}.`);
      }
      return;
    }
    if (!ce.loopActive) {
      setLoopAtTime(cur, 1);
      B.showToast(`⟲ Bucle de 1 compás activo (Compás #${measureIndexAt(ce.loopStartSec)}). Pulsa L otra vez para 2 compases.`);
    } else if (ce.loopBars === 1) {
      setLoopAtTime(ce.loopStartSec + 0.01, 2);
      B.showToast(`⟲ Bucle ampliado a 2 compases (Compás #${measureIndexAt(ce.loopStartSec)}–#${measureIndexAt(ce.loopStartSec) + 1}).`);
    } else {
      ce.loopActive = false;
      updateLoopButtons();
      B.showToast("Bucle desactivado.");
    }
  }

  // =========================================================================
  // METRONOME & HITSOUNDS
  // =========================================================================
  function playMetronomeClick(atCtxTime, isDownbeat) {
    if (!B.state.audioCtx) return;
    const ctx = B.state.audioCtx;
    const osc = ctx.createOscillator();
    const g = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(isDownbeat ? 1320 : 880, atCtxTime);
    g.gain.setValueAtTime(0.001, atCtxTime);
    g.gain.linearRampToValueAtTime(isDownbeat ? 0.16 : 0.09, atCtxTime + 0.002);
    g.gain.exponentialRampToValueAtTime(0.0008, atCtxTime + 0.032);
    osc.connect(g);
    g.connect(ctx.destination);
    osc.start(atCtxTime);
    osc.stop(atCtxTime + 0.036);
  }

  function previewClickSound(d) {
    if (B.state.hitsound === "off") return;
    try {
      B.ensureAudioCtx();
      if (B.state.audioCtx) {
        B.playHitsound(B.state.audioCtx.currentTime, d < 4, false);
      }
    } catch (_) {}
  }

  function scheduleGridAudio(curSec) {
    if (!B.state.isPlaying || !B.state.audioCtx) {
      ce.lastMetronomeBeat = -1;
      ce.lastScheduledGridMs = -1;
      return;
    }
    const spb = secPerBeat();
    const curBeat = Math.floor((curSec - ce.gridPhaseSec) / spb);
    if (ce.metronome && curBeat !== ce.lastMetronomeBeat && curBeat >= 0) {
      ce.lastMetronomeBeat = curBeat;
      playMetronomeClick(B.state.audioCtx.currentTime, curBeat % 4 === 0);
    }

    const mode = B.state.hitsound;
    const curMs = curSec * 1000.0;
    const notes = getNotes();
    if (ce.lastScheduledGridMs < 0 || ce.lastScheduledGridMs > curMs + 100) {
      ce.lastScheduledGridMs = curMs - 25;
    }
    const winStart = ce.lastScheduledGridMs;
    const winEnd = curMs + 18;
    const firedAt = new Set();
    for (const n of notes) {
      if (n.t > winStart && n.t <= winEnd) {
        ce.laneFlash[n.d] = 1.0;
        if (mode !== "off") {
          const isBf = n.d < 4;
          if (mode === "bf" && !isBf) continue;
          if (mode === "opp" && isBf) continue;
          const bucket = Math.round(n.t / 15) * 15;
          if (!firedAt.has(`${bucket}_${isBf ? 1 : 0}`)) {
            firedAt.add(`${bucket}_${isBf ? 1 : 0}`);
            B.playHitsound(B.state.audioCtx.currentTime + 0.005, isBf, false);
          }
        }
      }
    }
    ce.lastScheduledGridMs = winEnd;
  }

  // =========================================================================
  // SYNCED TV-HEAD VIDEO PREVIEW
  // =========================================================================
  function loadPreviewVideo(p) {
    const vid = $("cePreviewVideo");
    const btn = $("ceBtnVideoMode");
    const scrim = $("ceVideoScrim");
    if (!vid || !btn) return;
    ce.hasVideo = Boolean(p && p.hasVideo);
    if (!ce.hasVideo) {
      try { vid.pause(); } catch (_) {}
      vid.removeAttribute("src");
      vid.load();
      vid.classList.add("hidden");
      if (scrim) scrim.classList.add("hidden");
      btn.classList.add("hidden");
      return;
    }
    btn.classList.remove("hidden");
    const url = `/api/projects/${encodeURIComponent(p.id)}/video?v=${Date.now()}`;
    if (vid.dataset.sid !== p.id) {
      vid.dataset.sid = p.id;
      vid.src = url;
      vid.muted = true;
      vid.playsInline = true;
      vid.load();
    }
    applyVideoModeUI();
  }

  function applyVideoModeUI() {
    const vid = $("cePreviewVideo");
    const scrim = $("ceVideoScrim");
    const cv = $("cePreviewCanvas");
    const btn = $("ceBtnVideoMode");
    if (!vid || !btn) return;
    if (!ce.hasVideo) {
      vid.classList.add("hidden");
      if (scrim) scrim.classList.add("hidden");
      if (cv) cv.style.opacity = "1";
      return;
    }
    const showVid = ce.videoMode !== "off";
    vid.classList.toggle("hidden", !showVid);
    if (scrim) scrim.classList.toggle("hidden", ce.videoMode !== "overlay");
    if (cv) cv.style.opacity = ce.videoMode === "only" ? "0" : "1";
    btn.classList.toggle("active", showVid);
    if (ce.videoMode === "overlay") btn.textContent = "🎬 Video + Flechas";
    else if (ce.videoMode === "only") btn.textContent = "🎬 Solo Video";
    else btn.textContent = "🎬 Sin Video";
  }

  function syncPreviewVideo(curSec) {
    if (!ce.hasVideo || ce.videoMode === "off") return;
    const vid = $("cePreviewVideo");
    if (!vid || vid.readyState < 1) return;
    const rate = B.state.playbackRate || 1.0;
    const targetT = Math.max(0, Math.min(vid.duration || curSec, curSec));
    if (B.state.isPlaying) {
      if (Math.abs(vid.playbackRate - rate) > 0.02) vid.playbackRate = rate;
      if (Math.abs(vid.currentTime - targetT) > 0.22) {
        try { vid.currentTime = targetT; } catch (_) {}
      }
      if (vid.paused) {
        vid.play().catch(() => {});
      }
    } else {
      if (!vid.paused) {
        try { vid.pause(); } catch (_) {}
      }
      const now = performance.now();
      if (Math.abs(vid.currentTime - targetT) > 0.05 && now - ce.lastVideoSyncAt > 75) {
        ce.lastVideoSyncAt = now;
        try { vid.currentTime = targetT; } catch (_) {}
      }
    }
  }

  // =========================================================================
  // TOP FULL-SONG TIMELINE SCRUBBER RENDERER
  // =========================================================================
  function renderScrubber(curSec) {
    const wrap = $("ceScrubWrap");
    const cv = $("ceScrubCanvas");
    const p = getProject();
    if (!wrap || !cv || !p) return;
    const w = Math.max(120, wrap.clientWidth);
    const h = Math.max(24, wrap.clientHeight);
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.floor(w * dpr) || cv.height !== Math.floor(h * dpr)) {
      cv.width = Math.floor(w * dpr);
      cv.height = Math.floor(h * dpr);
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const dur = Math.max(0.5, p.duration || 1);

    // 1. Section color bands (note: sections use t0 / t1 in app.js!)
    for (const s of (p.sections || [])) {
      const s0 = s.t0 ?? s.start ?? 0;
      const s1 = s.t1 ?? s.end ?? s0;
      const x0 = (s0 / dur) * w;
      const x1 = (s1 / dur) * w;
      const meta = B.SEC_META[s.type] || B.SEC_META.bf;
      ctx.fillStyle = meta.color;
      ctx.globalAlpha = 0.24;
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), h);
      ctx.globalAlpha = 0.90;
      ctx.fillRect(x0, 0, Math.max(1, x1 - x0), 3.5);
    }
    ctx.globalAlpha = 1.0;

    // 2. Crisp compact audio peaks
    const peaks = (p.instPeaks && p.instPeaks.length) ? p.instPeaks : (p.vocPeaks || []);
    if (peaks.length) {
      ctx.fillStyle = "rgba(148, 163, 184, 0.36)";
      const bars = Math.min(w, 260);
      const step = w / bars;
      for (let i = 0; i < bars; i++) {
        const idx = Math.floor((i / bars) * peaks.length);
        const amp = Math.min(1, peaks[idx] || 0);
        const bh = Math.max(1, amp * (h - 9));
        ctx.fillRect(i * step, h - 2 - bh, Math.max(1, step - 0.5), bh);
      }
    }

    // 3. Subtle note-density micro-ticks along top
    const notes = getNotes();
    ctx.fillStyle = "rgba(255, 255, 255, 0.45)";
    for (let i = 0; i < notes.length; i += Math.max(1, Math.floor(notes.length / 420))) {
      const nx = ((notes[i].t / 1000.0) / dur) * w;
      ctx.fillRect(nx, 4, 1.2, 4);
    }

    // 4. Active loop highlight window
    if (ce.loopActive) {
      const lx0 = (ce.loopStartSec / dur) * w;
      const lx1 = (ce.loopEndSec / dur) * w;
      ctx.fillStyle = "rgba(16, 185, 129, 0.32)";
      ctx.fillRect(lx0, 0, Math.max(3, lx1 - lx0), h);
      ctx.strokeStyle = "#34d399";
      ctx.lineWidth = 1.5;
      ctx.strokeRect(lx0 + 0.5, 0.5, Math.max(2, lx1 - lx0 - 1), h - 1);
    }

    // 5. Playhead needle
    const px = Math.max(1, Math.min(w - 1, (curSec / dur) * w));
    ctx.fillStyle = B.state.liveRec ? "#ef4444" : (B.state.isPlaying ? "#34d399" : "#38bdf8");
    ctx.fillRect(px - 1, 0, 2.5, h);
    ctx.beginPath();
    ctx.moveTo(px - 4.5, 0);
    ctx.lineTo(px + 4.5, 0);
    ctx.lineTo(px, 6);
    ctx.closePath();
    ctx.fill();
  }

  // =========================================================================
  // CRYSTAL-CLEAR 8-COLUMN VERTICAL GRID RENDERER
  // =========================================================================
  function renderVerticalGrid(curSec) {
    const p = getProject();
    const sc = $("ceGridScroll");
    const cv = $("ceGridCanvas");
    if (!p || !sc || !cv) return;

    const vw = Math.max(240, sc.clientWidth);
    const vh = Math.max(260, sc.clientHeight);
    const sbW = Math.max(0, sc.offsetWidth - sc.clientWidth);
    const m = getGridMetrics(vw);
    syncHeaderGeometry(m, sbW);

    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.floor(vw * dpr);
    const targetH = Math.floor(vh * dpr);
    if (cv.width !== targetW || cv.height !== targetH || cv.style.width !== `${vw}px`) {
      cv.width = targetW;
      cv.height = targetH;
      cv.style.width = `${vw}px`;
      cv.style.height = `${vh}px`;
    }

    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, vw, vh);

    const scrollTop = sc.scrollTop;
    const dur = p.duration || 1;
    const spb = secPerBeat();
    const spm = secPerMeasure();
    const tMin = Math.max(0, yToTime(scrollTop - 80));
    const tMax = Math.min(dur, yToTime(scrollTop + vh + 80));
    const pps = pxPerSec();
    const pxBeat = pxPerBeat();

    // Base dark canvas
    ctx.fillStyle = "#090c16";
    ctx.fillRect(0, 0, vw, vh);

    // 1. Left Ruler background + section accent stripe
    ctx.fillStyle = "#0e1222";
    ctx.fillRect(0, 0, m.rulerW, vh);
    for (const s of (p.sections || [])) {
      const s0 = s.t0 ?? s.start ?? 0;
      const s1 = s.t1 ?? s.end ?? s0;
      if (s1 < tMin || s0 > tMax) continue;
      const y0 = Math.max(0, timeToY(s0) - scrollTop);
      const y1 = Math.min(vh, timeToY(s1) - scrollTop);
      const meta = B.SEC_META[s.type] || B.SEC_META.bf;
      ctx.fillStyle = meta.color;
      ctx.fillRect(0, y0, 4, Math.max(2, y1 - y0));
    }

    // 2. Dedicated Clean Side Waveform Strip (when waveMode === "side")
    if (m.showSideWave) {
      ctx.fillStyle = "#0b101d";
      ctx.fillRect(m.rulerW, 0, m.waveW, vh);
      drawSideWaveform(ctx, p, m.rulerW, m.waveW, scrollTop, vh, dur);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(m.rulerW + m.waveW - 0.5, 0);
      ctx.lineTo(m.rulerW + m.waveW - 0.5, vh);
      ctx.stroke();
    }

    // 3. Crisp True FNF Square Checkerboard (exact 1/16 step cells, or 1/12 triplet cells!)
    const subDiv = ce.snap > 0 ? ce.snap : 16;
    const isTriplet = (subDiv === 12 || subDiv === 24);
    const checkerDiv = isTriplet ? 12 : 16;
    const checkerStepSec = spm / checkerDiv;
    const firstChk = Math.max(0, Math.floor((tMin - ce.gridPhaseSec) / checkerStepSec));
    const lastChk = Math.ceil((tMax - ce.gridPhaseSec) / checkerStepSec);
    const cellH = baseStepPx();

    for (let c = 0; c < 8; c++) {
      const cx = colToX(c, m);
      const isOpp = c < 4;
      // Base column tone
      ctx.fillStyle = isOpp ? "#101220" : "#0d1524";
      ctx.fillRect(cx, 0, m.cw, vh);

      // True alternating square cells: every step square is visibly distinct!
      for (let r = firstChk; r <= lastChk; r++) {
        const rt0 = ce.gridPhaseSec + r * checkerStepSec;
        if (rt0 > dur + 0.005) break;
        const y0 = timeToY(rt0) - scrollTop;
        const y1 = timeToY(rt0 + checkerStepSec) - scrollTop;
        if (y1 < 0 || y0 > vh) continue;
        if ((r + c) % 2 === 0) {
          ctx.fillStyle = isOpp ? "rgba(244, 63, 94, 0.068)" : "rgba(56, 189, 248, 0.078)";
          ctx.fillRect(cx, y0, m.cw, Math.max(1, y1 - y0));
        }
      }
    }

    // Optional behind-grid translucent waveform (only if user picks vocals/inst/both)
    if (ce.waveMode !== "side" && ce.waveMode !== "off") {
      drawBehindWaveform(ctx, p, m, scrollTop, vh, dur);
    }

    // 4. Crisp vertical lane dividers + Golden Center Separator
    ctx.strokeStyle = "rgba(255, 255, 255, 0.11)";
    ctx.lineWidth = 1;
    for (let c = 0; c <= 4; c++) {
      const lx = m.gx0 + c * m.cw + 0.5;
      ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, vh); ctx.stroke();
    }
    for (let c = 0; c <= 4; c++) {
      const lx = m.sepX + m.sepW + c * m.cw + 0.5;
      ctx.beginPath(); ctx.moveTo(lx, 0); ctx.lineTo(lx, vh); ctx.stroke();
    }
    // Center Rival | BF golden bar
    ctx.fillStyle = "rgba(250, 204, 21, 0.14)";
    ctx.fillRect(m.sepX, 0, m.sepW, vh);
    ctx.strokeStyle = "rgba(250, 204, 21, 0.55)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(m.sepX + 0.5, 0); ctx.lineTo(m.sepX + 0.5, vh);
    ctx.moveTo(m.sepX + m.sepW - 0.5, 0); ctx.lineTo(m.sepX + m.sepW - 0.5, vh);
    ctx.stroke();

    // 5. Crisp Horizontal Square Borders, Beats & Measure Lines (ALWAYS aligned to cells!)
    const lineDiv = isTriplet ? subDiv : Math.max(16, subDiv);
    const linePerBeat = lineDiv / 4;
    const lineStepSec = spm / lineDiv;
    const firstStep = Math.max(0, Math.floor((tMin - ce.gridPhaseSec) / lineStepSec));
    const lastStep = Math.ceil((tMax - ce.gridPhaseSec) / lineStepSec) + 1;

    for (let k = firstStep; k <= lastStep; k++) {
      const ts = ce.gridPhaseSec + k * lineStepSec;
      if (ts < -0.001 || ts > dur + 0.005) continue;
      const y = Math.round(timeToY(ts) - scrollTop) + 0.5;
      if (y < -4 || y > vh + 4) continue;

      const stepInMeasure = ((k % lineDiv) + lineDiv) % lineDiv;
      const isMeasure = stepInMeasure === 0;
      const isBeat = !isMeasure && (linePerBeat >= 1) && (stepInMeasure % Math.round(linePerBeat) === 0);
      const isHalfBeat = !isMeasure && !isBeat && (lineDiv % 8 === 0) && (stepInMeasure % (lineDiv / 8) === 0);
      const isBaseSquare = !isMeasure && !isBeat && !isHalfBeat && (lineDiv % 16 === 0) && (stepInMeasure % (lineDiv / 16) === 0);
      const isSnapLine = ce.snap > 0 && ((k * ce.snap) % lineDiv === 0);

      if (isMeasure) {
        ctx.strokeStyle = "rgba(250, 204, 21, 0.80)";
        ctx.lineWidth = 2;
      } else if (isBeat) {
        ctx.strokeStyle = "rgba(226, 232, 240, 0.42)";
        ctx.lineWidth = 1.25;
      } else if (isHalfBeat) {
        ctx.strokeStyle = isSnapLine ? "rgba(56, 189, 248, 0.28)" : "rgba(148, 163, 184, 0.16)";
        ctx.lineWidth = 1;
      } else if (isBaseSquare || isTriplet) {
        ctx.strokeStyle = isTriplet ? "rgba(192, 132, 252, 0.22)" : "rgba(148, 163, 184, 0.16)";
        ctx.lineWidth = 1;
      } else if (pxBeat / linePerBeat >= 10) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.13)";
        ctx.lineWidth = 1;
      } else {
        continue;
      }
      ctx.beginPath();
      ctx.moveTo(m.gx0, y);
      ctx.lineTo(m.gxEnd, y);
      ctx.stroke();

      // Crisp Ruler Labels (tucked cleanly inside the top of each measure/beat!)
      if (isMeasure) {
        const mNum = Math.floor(k / lineDiv) + 1;
        if (mNum >= 1) {
          ctx.fillStyle = "rgba(250, 204, 21, 0.18)";
          ctx.fillRect(4, y + 1, m.rulerW - 7, 16);
          ctx.fillStyle = "#fde047";
          ctx.font = "bold 10px ui-monospace, Consolas, monospace";
          ctx.textAlign = "right";
          ctx.textBaseline = "middle";
          ctx.fillText(`#${mNum}`, m.rulerW - 6, y + 9);
          if (m.rulerW >= 46) {
            ctx.fillStyle = "#94a3b8";
            ctx.font = "8.5px ui-monospace, Consolas, monospace";
            ctx.fillText(B.fmtShort(ts), m.rulerW - 6, y + 23);
          }
        }
      } else if (isBeat && pxBeat >= 44) {
        const bNum = Math.floor(stepInMeasure / linePerBeat) + 1;
        ctx.fillStyle = "rgba(148, 163, 184, 0.72)";
        ctx.font = "9.5px ui-monospace, Consolas, monospace";
        ctx.textAlign = "right";
        ctx.textBaseline = "middle";
        ctx.fillText(`·${bNum}`, m.rulerW - 8, y + Math.min(12, cellH * 0.45));
      }
    }

    // 6. Active Loop Region Highlight
    if (ce.loopActive) {
      const ly0 = timeToY(ce.loopStartSec) - scrollTop;
      const ly1 = timeToY(ce.loopEndSec) - scrollTop;
      if (ly1 >= 0 && ly0 <= vh) {
        ctx.fillStyle = "rgba(16, 185, 129, 0.09)";
        ctx.fillRect(m.gx0, Math.max(0, ly0), m.gxEnd - m.gx0, Math.min(vh, ly1) - Math.max(0, ly0));
        // Left glowing bracket
        ctx.fillStyle = "#34d399";
        ctx.fillRect(m.rulerW - 4, Math.max(0, ly0), 4, Math.max(2, Math.min(vh, ly1) - Math.max(0, ly0)));
        // Boundary lines
        ctx.strokeStyle = "#34d399";
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        if (ly0 >= -2 && ly0 <= vh + 2) {
          ctx.beginPath(); ctx.moveTo(m.gx0, ly0); ctx.lineTo(m.gxEnd, ly0); ctx.stroke();
        }
        if (ly1 >= -2 && ly1 <= vh + 2) {
          ctx.beginPath(); ctx.moveTo(m.gx0, ly1); ctx.lineTo(m.gxEnd, ly1); ctx.stroke();
        }
        ctx.setLineDash([]);
        if (ly0 >= 6 && ly0 <= vh - 16) {
          ctx.fillStyle = "rgba(16, 185, 129, 0.92)";
          ctx.fillRect(m.gx0 + 6, ly0 + 4, 62, 16);
          ctx.fillStyle = "#042f2e";
          ctx.font = "bold 9.5px ui-monospace, Consolas, monospace";
          ctx.textAlign = "left";
          ctx.textBaseline = "middle";
          ctx.fillText("⟲ BUCLE", m.gx0 + 11, ly0 + 12);
        }
      }
    }

    // 7. Right Synced Lyrics Column (only shown when song actually has lyrics!)
    if (m.showLyric && vw > m.gxEnd + 24) {
      ctx.fillStyle = "#0c101d";
      ctx.fillRect(m.gxEnd, 0, vw - m.gxEnd, vh);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.18)";
      ctx.lineWidth = 1;
      ctx.beginPath(); ctx.moveTo(m.gxEnd + 0.5, 0); ctx.lineTo(m.gxEnd + 0.5, vh); ctx.stroke();
      ctx.font = "11px Inter, system-ui, sans-serif";
      ctx.textAlign = "left";
      ctx.textBaseline = "middle";
      const maxChars = Math.max(10, Math.floor((vw - m.gxEnd - 16) / 6.4));
      for (const l of (p.syncedLyrics || [])) {
        if (l.time < tMin - 0.5 || l.time > tMax + 0.5) continue;
        const y = timeToY(l.time) - scrollTop;
        if (y < -12 || y > vh + 12) continue;
        const isNow = Math.abs(l.time - curSec) < 1.2;
        ctx.fillStyle = isNow ? "#38bdf8" : "rgba(203, 213, 225, 0.72)";
        const txt = (l.text || "").length > maxChars ? `${l.text.slice(0, maxChars - 1)}…` : (l.text || "");
        ctx.fillText(txt, m.gxEnd + 10, y);
      }
    }

    // 8. Exact Square-Cell Hover Highlight (100% locked inside the grid square!)
    const arrowSize = Math.max(16, Math.min(34, m.cw * 0.66, cellH * 0.82));
    if (ce.hover && ce.hover.col >= 0 && !ce.drag) {
      const hCol = ce.hover.col;
      const hx = colToX(hCol, m);
      const cellTop = timeToY(ce.hover.snappedSec) - scrollTop;
      const snapSpanH = ce.snap > 0 ? (stepDurationSec() * pps) : cellH;

      // Subtle vertical column spotlight & exact row spotlight
      ctx.fillStyle = "rgba(255, 255, 255, 0.032)";
      ctx.fillRect(hx, 0, m.cw, vh);
      if (snapSpanH > cellH + 1) {
        // Subtle hint of full 1/8 or 1/4 snap span, with crisp target square at its top
        ctx.fillStyle = "rgba(255, 255, 255, 0.024)";
        ctx.fillRect(m.gx0, cellTop, m.gxEnd - m.gx0, snapSpanH);
      }
      ctx.fillStyle = "rgba(255, 255, 255, 0.055)";
      ctx.fillRect(m.gx0, cellTop, m.gxEnd - m.gx0, cellH);

      if (ce.tool === "brush" && !ce.hover.note) {
        const colColor = B.LANE_COLORS[ce.hover.d % 4];
        // Glowing target frame hugging the EXACT 4 borders of the square!
        ctx.save();
        ctx.fillStyle = `${colColor}26`;
        ctx.fillRect(hx + 1, cellTop + 1, m.cw - 2, cellH - 2);
        ctx.strokeStyle = colColor;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(hx + 1.5, cellTop + 1.5, m.cw - 3, cellH - 3);
        B.drawArrow(ctx, hx + m.cw / 2, cellTop + cellH * 0.5, arrowSize * 0.94, ce.hover.d % 4, colColor, "#ffffff", 0.68);
        ctx.restore();
      }
    }

    // 9. Pattern Hover Ghost Preview (shows beginners EXACTLY which squares get arrows!)
    if (ce.hoverPattern && !ce.drag) {
      const preview = computePatternPreview(ce.hoverPattern, curSec);
      if (preview && preview.length) {
        ctx.save();
        for (const gn of preview) {
          const col = D_TO_COL[gn.d];
          if (col === undefined) continue;
          const gTop = timeToY(gn.t / 1000.0) - scrollTop;
          const gy = gTop + cellH * 0.5;
          if (gy < -30 || gy > vh + 30) continue;
          const gx0 = colToX(col, m);
          const gx = gx0 + m.cw / 2;
          const colColor = B.LANE_COLORS[gn.d % 4];
          ctx.fillStyle = "rgba(56, 189, 248, 0.22)";
          ctx.fillRect(gx0 + 1.5, gTop + 1.5, m.cw - 3, cellH - 3);
          ctx.strokeStyle = "#38bdf8";
          ctx.lineWidth = 1.5;
          ctx.strokeRect(gx0 + 1.5, gTop + 1.5, m.cw - 3, cellH - 3);
          B.drawArrow(ctx, gx, gy, arrowSize * 0.92, gn.d % 4, colColor, "#ffffff", 0.88);
        }
        ctx.restore();
      }
    }

    // 10. Existing Notes & Hold Tails (dead-center inside their exact FNF squares!)
    const notes = getNotes();
    const tailW = Math.max(8, Math.min(13, m.cw * 0.21));

    // Pass A: Hold tails behind heads
    for (const n of notes) {
      if (!n.l || n.l <= 20) continue;
      const ts = n.t / 1000.0;
      const te = (n.t + n.l) / 1000.0;
      if (te < tMin - 0.2 || ts > tMax + 0.2) continue;
      const col = D_TO_COL[n.d];
      if (col === undefined) continue;
      const cx = colToX(col, m) + m.cw / 2;
      const y0 = noteCenterY(ts) - scrollTop;
      const y1 = noteCenterY(te) - scrollTop;
      const color = B.LANE_COLORS[n.d % 4];
      const isSel = ce.selectedKeys.has(noteKey(n));

      ctx.save();
      ctx.globalAlpha = isSel ? 0.92 : 0.64;
      ctx.fillStyle = color;
      ctx.fillRect(cx - tailW / 2, y0, tailW, Math.max(4, y1 - y0));
      // Golden draggable bottom cap
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = isSel ? "#ffffff" : "#facc15";
      ctx.beginPath();
      ctx.roundRect(cx - tailW * 0.9, y1 - 4, tailW * 1.8, 8, 4);
      ctx.fill();
      ctx.restore();
    }

    // Pass B: Arrow heads locked cleanly inside their grid squares
    for (const n of notes) {
      const ts = n.t / 1000.0;
      if (ts < tMin - 0.1 || ts > tMax + 0.1) continue;
      const col = D_TO_COL[n.d];
      if (col === undefined) continue;
      const x0 = colToX(col, m);
      const cx = x0 + m.cw / 2;
      const yTop = timeToY(ts) - scrollTop;
      const cy = yTop + cellH * 0.5;
      const isSel = ce.selectedKeys.has(noteKey(n));
      const isHovered = ce.hover && ce.hover.note === n;

      if (isSel) {
        ctx.fillStyle = "rgba(56, 189, 248, 0.28)";
        ctx.strokeStyle = "#38bdf8";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(x0 + 1.5, yTop + 1.5, m.cw - 3, cellH - 3, 5);
        ctx.fill();
        ctx.stroke();
      } else if (isHovered) {
        const eraseLook = ce.tool === "erase";
        ctx.strokeStyle = eraseLook ? "#f87171" : "rgba(255, 255, 255, 0.65)";
        ctx.fillStyle = eraseLook ? "rgba(239, 68, 68, 0.22)" : "rgba(255, 255, 255, 0.08)";
        ctx.lineWidth = 1.8;
        ctx.beginPath();
        ctx.roundRect(x0 + 1.5, yTop + 1.5, m.cw - 3, cellH - 3, 5);
        ctx.fill();
        ctx.stroke();
      }
      const noteColor = B.LANE_COLORS[n.d % 4];
      B.drawArrow(ctx, cx, cy, arrowSize, n.d % 4, noteColor, isSel ? "#ffffff" : "#0b0e18", 1.0);
    }

    // 11. Marquee Selection Box
    if (ce.drag && ce.drag.kind === "marquee") {
      const x0 = Math.min(ce.drag.x0, ce.drag.x1);
      const y0 = Math.min(ce.drag.y0, ce.drag.y1) - scrollTop;
      const rw = Math.abs(ce.drag.x1 - ce.drag.x0);
      const rh = Math.abs(ce.drag.y1 - ce.drag.y0);
      ctx.fillStyle = "rgba(56, 189, 248, 0.16)";
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 1.5;
      ctx.fillRect(x0, y0, rw, rh);
      ctx.strokeRect(x0, y0, rw, rh);
    }

    // 12. Bold Active Playhead Bar + Floating Timestamp Tag
    const py = timeToY(curSec) - scrollTop;
    if (py >= -6 && py <= vh + 6) {
      const phColor = B.state.liveRec ? "#ef4444" : (B.state.isPlaying ? "#34d399" : "#38bdf8");
      ctx.strokeStyle = phColor;
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(m.rulerW, py);
      ctx.lineTo(m.gxEnd, py);
      ctx.stroke();

      // Playhead pill on left ruler
      ctx.fillStyle = phColor;
      ctx.beginPath();
      ctx.roundRect(3, py - 9, m.rulerW - 6, 18, 4);
      ctx.fill();
      ctx.fillStyle = "#04111d";
      ctx.font = "bold 9.5px ui-monospace, Consolas, monospace";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(B.fmtShort(curSec), m.rulerW / 2, py);
    }

    // 13. Floating Hover Coordinate Pill (tucked cleanly ABOVE the hovered square!)
    if (ce.hover && ce.hover.col >= 0 && !ce.drag && ce.tool === "brush") {
      const cellTop = timeToY(ce.hover.snappedSec) - scrollTop;
      const hx = colToX(ce.hover.col, m);
      const tip = ce.hover.note
        ? (ce.hover.part === "hold" ? "↕ Arrastra cola Hold" : `${LANE_NAMES[ce.hover.note.d]} · Arrastra o Clic der. borrar`)
        : `${LANE_NAMES[ce.hover.d]} · ${B.fmtTime(ce.hover.snappedSec)}`;
      ctx.font = "600 10px ui-monospace, Consolas, monospace";
      const tw = ctx.measureText(tip).width + 14;
      const tx = Math.max(m.gx0 + 4, Math.min(m.gxEnd - tw - 4, hx + m.cw / 2 - tw / 2));
      const ty = cellTop > 24 ? cellTop - 22 : cellTop + cellH + 4;
      ctx.fillStyle = "rgba(8, 12, 24, 0.92)";
      ctx.strokeStyle = ce.hover.note ? "rgba(255,255,255,0.4)" : B.LANE_COLORS[ce.hover.d % 4];
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.roundRect(tx, ty, tw, 18, 4);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = "#f8fafc";
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      ctx.fillText(tip, tx + tw / 2, ty + 9);
    }
  }

  function drawSideWaveform(ctx, p, x0, w, scrollTop, vh, dur) {
    const midX = x0 + w / 2;
    const maxHalf = (w / 2) - 4;
    const voc = p.vocPeaks || [];
    const inst = p.instPeaks || [];

    const drawStrip = (peaks, color) => {
      if (!peaks.length) return;
      ctx.fillStyle = color;
      for (let py = 0; py < vh; py += 2) {
        const ts = yToTime(scrollTop + py);
        if (ts < 0 || ts > dur) continue;
        const idx = Math.min(peaks.length - 1, Math.floor((ts / dur) * peaks.length));
        const amp = Math.min(1, peaks[idx] || 0);
        const hw = amp * maxHalf;
        if (hw > 0.6) {
          ctx.fillRect(midX - hw, py, hw * 2, 1.8);
        }
      }
    };
    drawStrip(inst, "rgba(56, 189, 248, 0.48)");
    drawStrip(voc, "rgba(244, 114, 182, 0.68)");
    // Center axis hairline
    ctx.strokeStyle = "rgba(148, 163, 184, 0.22)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(midX + 0.5, 0);
    ctx.lineTo(midX + 0.5, vh);
    ctx.stroke();
  }

  function drawBehindWaveform(ctx, p, m, scrollTop, vh, dur) {
    const midX = m.sepX + m.sepW / 2;
    const maxHalfW = 3.6 * m.cw;
    const drawPeaks = (peaks, fillCol, strokeCol) => {
      if (!peaks || !peaks.length) return;
      ctx.beginPath();
      let started = false;
      const ptsR = [];
      const ptsL = [];
      for (let py = 0; py <= vh; py += 4) {
        const ts = yToTime(scrollTop + py);
        if (ts < 0 || ts > dur) continue;
        const idx = Math.min(peaks.length - 1, Math.floor((ts / dur) * peaks.length));
        const amp = Math.min(1, peaks[idx] || 0);
        const hw = amp * maxHalfW;
        ptsR.push([midX + hw, py]);
        ptsL.push([midX - hw, py]);
      }
      if (ptsR.length < 2) return;
      ctx.moveTo(ptsR[0][0], ptsR[0][1]);
      for (let i = 1; i < ptsR.length; i++) ctx.lineTo(ptsR[i][0], ptsR[i][1]);
      for (let i = ptsL.length - 1; i >= 0; i--) ctx.lineTo(ptsL[i][0], ptsL[i][1]);
      ctx.closePath();
      ctx.fillStyle = fillCol;
      ctx.fill();
      ctx.strokeStyle = strokeCol;
      ctx.lineWidth = 1;
      ctx.stroke();
    };
    if (ce.waveMode === "inst" || ce.waveMode === "both") {
      drawPeaks(p.instPeaks, "rgba(56, 189, 248, 0.08)", "rgba(56, 189, 248, 0.28)");
    }
    if (ce.waveMode === "vocals" || ce.waveMode === "both") {
      drawPeaks(p.vocPeaks, "rgba(244, 114, 182, 0.09)", "rgba(244, 114, 182, 0.32)");
    }
  }

  // =========================================================================
  // RIGHT PANEL LIVE MINI-HIGHWAY RENDERER
  // =========================================================================
  function renderLivePreview(curSec) {
    const cv = $("cePreviewCanvas");
    const p = getProject();
    if (!cv || !p) return;
    const rect = cv.parentElement.getBoundingClientRect();
    const w = Math.max(220, Math.floor(rect.width));
    const h = Math.max(160, Math.floor(rect.height));
    const dpr = window.devicePixelRatio || 1;
    if (cv.width !== Math.floor(w * dpr) || cv.height !== Math.floor(h * dpr)) {
      cv.width = Math.floor(w * dpr);
      cv.height = Math.floor(h * dpr);
    }
    const ctx = cv.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    // Transparent when video overlay is visible, dark gradient otherwise
    if (!ce.hasVideo || ce.videoMode === "off") {
      const grad = ctx.createLinearGradient(0, 0, 0, h);
      grad.addColorStop(0, "#0b1022");
      grad.addColorStop(1, "#060812");
      ctx.fillStyle = grad;
      ctx.fillRect(0, 0, w, h);
    }

    const receptorY = 44;
    const laneSize = Math.min(26, (w - 26) / 9.2);
    const gap = Math.max(2, laneSize * 0.14);
    const blockW = 4 * laneSize + 3 * gap;
    const oppX0 = w * 0.25 - blockW / 2;
    const bfX0 = w * 0.75 - blockW / 2;

    ctx.font = "bold 9px Inter, system-ui, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = "#fb7185";
    ctx.fillText("RIVAL", oppX0 + blockW / 2, 16);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("BOYFRIEND", bfX0 + blockW / 2, 16);

    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.lineWidth = 1;
    ctx.beginPath(); ctx.moveTo(w / 2, 10); ctx.lineTo(w / 2, h - 10); ctx.stroke();

    const laneX = (d) => {
      const idx = d % 4;
      const base = d >= 4 ? oppX0 : bfX0;
      return base + idx * (laneSize + gap) + laneSize / 2;
    };

    for (let d = 0; d < 8; d++) {
      const fl = ce.laneFlash[d] || 0;
      const active = fl > 0.15;
      const recFill = active ? B.LANE_COLORS[d % 4] : "rgba(148, 163, 184, 0.14)";
      const recStroke = active ? "#ffffff" : "rgba(186, 204, 232, 0.55)";
      B.drawArrow(ctx, laneX(d), receptorY, laneSize * (1 + fl * 0.14), d % 4, recFill, recStroke, 1.0);
      if (fl > 0) ce.laneFlash[d] = Math.max(0, fl - 0.08);
    }

    const notes = getNotes();
    const speed = Number((p.chart && p.chart.scrollSpeed && p.chart.scrollSpeed[B.state.diff]) || B.DEFAULT_SPEEDS[B.state.diff] || 2.5);
    const pxPerSecPrev = 155 * (speed / 2.2);
    const curMs = curSec * 1000.0;
    const lookAheadMs = ((h - receptorY + 40) / pxPerSecPrev) * 1000.0;

    for (const n of notes) {
      const dtMs = n.t - curMs;
      const endDtMs = (n.t + (n.l || 0)) - curMs;
      if (endDtMs < -90 || dtMs > lookAheadMs) continue;
      const x = laneX(n.d);
      const yHead = receptorY + (dtMs / 1000.0) * pxPerSecPrev;
      const col = B.LANE_COLORS[n.d % 4];
      if (n.l && n.l > 20) {
        const yEnd = receptorY + (endDtMs / 1000.0) * pxPerSecPrev;
        const yStart = Math.max(receptorY, yHead);
        if (yEnd > yStart) {
          ctx.save();
          ctx.globalAlpha = 0.65;
          ctx.fillStyle = col;
          ctx.fillRect(x - 4, yStart, 8, yEnd - yStart);
          ctx.restore();
        }
      }
      if (dtMs >= -50) {
        B.drawArrow(ctx, x, yHead, laneSize * 0.94, n.d % 4, col, "#0b0e18", 1.0);
      }
    }

    // Update lyrics overlay pill
    const lb = $("ceLyricBar");
    if (lb) {
      let curTxt = "";
      const lyr = p.syncedLyrics || [];
      for (let i = lyr.length - 1; i >= 0; i--) {
        if (curSec >= lyr[i].time - 0.12) {
          if (curSec - lyr[i].time < 6.0) curTxt = lyr[i].text;
          break;
        }
      }
      if (curTxt) {
        lb.textContent = curTxt;
        lb.classList.remove("hidden");
      } else {
        lb.classList.add("hidden");
      }
    }

    // Flash top lane headers live
    document.querySelectorAll(".ce-lh[data-lane]").forEach((el) => {
      const d = parseInt(el.dataset.lane, 10);
      el.classList.toggle("flash", (ce.laneFlash[d] || 0) > 0.25);
    });
  }

  // =========================================================================
  // SECTIONS SIDEBAR (click = jump, ▶ button = jump & play!)
  // =========================================================================
  function renderSectionsList(curSec) {
    const p = getProject();
    const list = $("ceSectionList");
    const cnt = $("ceSecCount");
    if (!list) return;
    if (!p || !p.sections) {
      list.innerHTML = "";
      if (cnt) cnt.textContent = "0";
      return;
    }
    if (cnt) cnt.textContent = String(p.sections.length);
    const activeFound = B.findSectionAt(curSec);
    const activeIdx = activeFound ? activeFound.idx : -1;
    if (list.dataset.renderedFor !== `${p.id}_${p.sections.length}`) {
      list.dataset.renderedFor = `${p.id}_${p.sections.length}`;
      list.innerHTML = p.sections.map((s, idx) => {
        const meta = B.SEC_META[s.type] || B.SEC_META.bf;
        const s0 = s.t0 ?? s.start ?? 0;
        return `
          <div class="ce-sec-item" data-secidx="${idx}" data-start="${s0}">
            <div class="ce-sec-left">
              <span class="ce-sec-dot" style="background:${meta.color}"></span>
              <span>#${idx + 1} ${meta.label}</span>
            </div>
            <div class="ce-sec-right">
              <span class="ce-sec-time">${B.fmtShort(s0)}</span>
              <button class="ce-sec-play" data-playsec="${s0}" title="Saltar y reproducir desde aquí">▶</button>
            </div>
          </div>`;
      }).join("");
      list.querySelectorAll(".ce-sec-item").forEach((el) => {
        el.onclick = (ev) => {
          const playBtn = ev.target.closest(".ce-sec-play");
          const t0 = parseFloat(el.dataset.start) || 0;
          B.seekTo(t0);
          scrollToTime(t0, true);
          if (playBtn) {
            if (!B.state.isPlaying) B.startAudio(t0);
          }
          if (ce.loopActive) setLoopAtTime(t0, ce.loopBars);
          updateScopeBadge(t0);
        };
      });
    }
    list.querySelectorAll(".ce-sec-item").forEach((el) => {
      const idx = parseInt(el.dataset.secidx, 10);
      el.classList.toggle("active", idx === activeIdx);
    });
  }

  // =========================================================================
  // PRECISION INSPECTOR (VISUAL SIDE + 4-ARROW PICKER + HOLD PRESETS)
  // =========================================================================
  function updateInspector() {
    const sel = getSelectedNotes();
    const emptyEl = $("ceInspEmpty");
    const singleEl = $("ceInspSingle");
    const multiEl = $("ceInspMulti");
    const cntEl = $("ceInspCount");
    const stSel = $("ceStatusSelection");

    if (cntEl) cntEl.textContent = `${sel.length} sel.`;
    updateScopeBadge();

    if (sel.length === 0) {
      if (emptyEl) emptyEl.classList.remove("hidden");
      if (singleEl) singleEl.classList.add("hidden");
      if (multiEl) multiEl.classList.add("hidden");
      if (stSel) stSel.textContent = ce.stepEntry
        ? "⌨️ Modo Paso DFJK: pulsa D F J K (BF) o 1–4 (Rival) en pausa para colocar y avanzar"
        : "Clic izq. = Poner · Arrastra ↓ = Hold · Clic der. = Borrar · L = Bucle";
      return;
    }

    if (emptyEl) emptyEl.classList.add("hidden");
    if (sel.length === 1) {
      const n = sel[0];
      if (singleEl) singleEl.classList.remove("hidden");
      if (multiEl) multiEl.classList.add("hidden");
      if ($("ceInspTime")) $("ceInspTime").value = Math.round(n.t);
      if ($("ceInspLen")) $("ceInspLen").value = Math.round(n.l || 0);
      if ($("ceInspLane")) $("ceInspLane").value = String(n.d);
      const isOpp = n.d >= 4;
      const dir = n.d % 4;
      document.querySelectorAll("#ceInspSideGroup button").forEach((b) => {
        b.classList.toggle("active", (b.dataset.inspside === "opp") === isOpp);
      });
      document.querySelectorAll("#ceInspArrowGroup button").forEach((b) => {
        b.classList.toggle("active", parseInt(b.dataset.inspdir, 10) === dir);
      });
      if (stSel) {
        stSel.textContent = `Seleccionada: ${LANE_NAMES[n.d]} · ${Math.round(n.t)} ms${n.l ? ` · Hold ${Math.round(n.l)} ms` : ""}`;
      }
      return;
    }

    if (singleEl) singleEl.classList.add("hidden");
    if (multiEl) multiEl.classList.remove("hidden");
    const bfCnt = sel.filter((n) => n.d < 4).length;
    const oppCnt = sel.length - bfCnt;
    if ($("ceInspMultiDesc")) {
      $("ceInspMultiDesc").textContent = `${sel.length} flechas seleccionadas (${bfCnt} Boyfriend · ${oppCnt} Rival). Muévelas con Alt+↑/↓ o aplica un patrón 4K.`;
    }
    if (stSel) {
      stSel.textContent = `${sel.length} notas seleccionadas · Ctrl+C/V · Ctrl+D Duplicar · Alt+↑/↓ Mover · Q/E Hold`;
    }
  }

  // =========================================================================
  // MUTATION HELPERS
  // =========================================================================
  function commitMutation(newArr, newSelNotes = null, silent = false) {
    setNotes(newArr);
    B.markCustomDirty(true);
    B.updateDifficultyPills();
    if (newSelNotes !== null) selectNotes(newSelNotes, false);
    else updateInspector();
    if (!silent) updateScopeBadge();
  }

  function nudgeSelectedTime(deltaSteps) {
    const sel = getSelectedNotes();
    if (!sel.length) return;
    const p = getProject();
    const durMs = ((p && p.duration) || 1) * 1000.0;
    const stepMs = stepDurationSec() * 1000.0;
    const deltaMs = deltaSteps * stepMs;
    B.pushUndo();
    const selSet = new Set(sel);
    const notes = getNotes();
    const moved = [];
    for (const n of notes) {
      if (selSet.has(n)) {
        n.t = Math.max(0, Math.min(durMs - 10, Math.round((n.t + deltaMs) * 100) / 100));
        moved.push(n);
      }
    }
    commitMutation(notes, moved);
  }

  function shiftSelectedLane(delta) {
    const sel = getSelectedNotes();
    if (!sel.length) return;
    B.pushUndo();
    const selSet = new Set(sel);
    const notes = getNotes();
    const moved = [];
    for (const n of notes) {
      if (selSet.has(n)) {
        const col = D_TO_COL[n.d];
        const nextCol = Math.max(0, Math.min(7, col + delta));
        n.d = COL_TO_D[nextCol];
        moved.push(n);
      }
    }
    commitMutation(notes, moved);
  }

  function adjustSelectedHold(deltaSteps) {
    const sel = getSelectedNotes();
    if (!sel.length) return;
    const stepMs = Math.round(stepDurationSec() * 1000);
    B.pushUndo();
    const selSet = new Set(sel);
    const notes = getNotes();
    for (const n of notes) {
      if (!selSet.has(n)) continue;
      const next = Math.max(0, Math.min(6000, Math.round((n.l || 0) + deltaSteps * stepMs)));
      if (next < 45) delete n.l;
      else n.l = next;
    }
    commitMutation(notes, sel);
  }

  function setSelectedHoldBeats(beats) {
    const sel = getSelectedNotes();
    if (!sel.length) return;
    const ms = Math.round(beats * secPerBeat() * 1000);
    B.pushUndo();
    const selSet = new Set(sel);
    const notes = getNotes();
    for (const n of notes) {
      if (!selSet.has(n)) continue;
      if (ms < 45) delete n.l;
      else n.l = Math.min(6000, ms);
    }
    commitMutation(notes, sel);
  }

  function deleteSelectedNotes() {
    const sel = getSelectedNotes();
    if (!sel.length) return;
    B.pushUndo();
    const selSet = new Set(sel);
    const remaining = getNotes().filter((n) => !selSet.has(n));
    commitMutation(remaining, []);
    B.showToast(`🗑 ${sel.length} flecha(s) borrada(s).`);
  }

  function copySelectedNotes() {
    const sel = getSelectedNotes();
    if (!sel.length) {
      B.showToast("Selecciona una o más notas primero para copiar.", true);
      return;
    }
    const minT = Math.min(...sel.map((n) => n.t));
    ce.clipboard = sel.map((n) => ({ dt: n.t - minT, d: n.d, l: n.l || 0 }));
    B.showToast(`📋 Copiadas ${sel.length} flecha(s). Mueve el cursor y pulsa Ctrl+V para pegar.`);
  }

  function pasteClipboardAt(targetSec) {
    if (!ce.clipboard.length) {
      B.showToast("No hay notas copiadas todavía (usa Ctrl+C).", true);
      return;
    }
    const p = getProject();
    const durMs = ((p && p.duration) || 1) * 1000.0;
    const baseMs = Math.round(snapSec(targetSec) * 100000) / 100;
    B.pushUndo();
    const notes = getNotes().slice();
    const added = [];
    for (const item of ce.clipboard) {
      const nt = Math.max(0, Math.min(durMs - 20, Math.round((baseMs + item.dt) * 100) / 100));
      const nn = { t: nt, d: item.d };
      if (item.l > 20) nn.l = item.l;
      notes.push(nn);
      added.push(nn);
    }
    commitMutation(notes, added);
    B.showToast(`📋 Pegadas ${added.length} flecha(s) en ${B.fmtTime(baseMs / 1000.0)}.`);
  }

  function duplicateTargetForward() {
    const cur = B.getCurrentTime();
    const p = getProject();
    if (!p) return;
    const durMs = (p.duration || 1) * 1000.0;
    const sel = getSelectedNotes();
    if (sel.length === 1) {
      const n = sel[0];
      const stepMs = stepDurationSec() * 1000.0;
      const nt = Math.min(durMs - 20, Math.round((n.t + stepMs) * 100) / 100);
      const nn = { t: nt, d: n.d };
      if (n.l > 20) nn.l = n.l;
      B.pushUndo();
      const notes = getNotes().slice();
      notes.push(nn);
      commitMutation(notes, [nn]);
      B.showToast("➕ Nota duplicada 1 paso abajo.");
      return;
    }
    const src = sel.length > 1 ? sel : (getTargetRange(cur).notes || []);
    if (!src.length) {
      B.showToast("No hay flechas para duplicar en este compás.", true);
      return;
    }
    const shiftMs = secPerMeasure() * 1000.0;
    B.pushUndo();
    const notes = getNotes().slice();
    const added = [];
    for (const n of src) {
      const nt = Math.round((n.t + shiftMs) * 100) / 100;
      if (nt >= durMs - 20) continue;
      const nn = { t: nt, d: n.d };
      if (n.l > 20) nn.l = n.l;
      notes.push(nn);
      added.push(nn);
    }
    commitMutation(notes, added);
    B.showToast(`➕ Duplicadas ${added.length} flecha(s) al siguiente compás.`);
  }

  // =========================================================================
  // 4K PATTERNS ENGINE (TRANSFORMS EXISTING NOTES OR STAMPS EMPTY MEASURES!)
  // =========================================================================
  const PATTERN_SEQS = {
    stair_up:   [0, 1, 2, 3],
    stair_down: [3, 2, 1, 0],
    wave:       [0, 1, 2, 3, 2, 1],
    crossover:  [0, 2, 1, 3],
    trill:      [0, 2],
  };

  function generateStampNotes(kind, t0, t1, side) {
    const spb = secPerBeat();
    // Pick comfortable density: 1/8 (8 notes per bar) unless user explicitly chose 1/4
    const step = ce.snap === 4 ? spb : (spb / 2.0);
    const seq = PATTERN_SEQS[kind] || [0, 1, 2, 3];
    const sides = side === "both" ? [0, 4] : (side === "opp" ? [4] : [0]);
    const out = [];
    let idx = 0;
    for (let ts = t0; ts < t1 - 0.015; ts += step) {
      const tMs = Math.round(ts * 100000) / 100;
      for (const offset of sides) {
        if (kind === "chords") {
          const isStrong = idx % 2 === 0;
          const d1 = idx % 4;
          out.push({ t: tMs, d: offset + d1 });
          if (isStrong) out.push({ t: tMs, d: offset + (3 - d1) });
        } else {
          out.push({ t: tMs, d: offset + seq[idx % seq.length] });
        }
      }
      idx++;
    }
    return out;
  }

  function computePatternPreview(kind, curSec) {
    if (!PATTERN_SEQS[kind] && kind !== "chords") return null;
    const tgt = getTargetRange(curSec);
    const existing = tgt.notes || [];
    if (!existing.length) {
      return generateStampNotes(kind, tgt.t0, tgt.t1, ce.patSide);
    }
    const seq = PATTERN_SEQS[kind];
    const bySide = { 0: [], 4: [] };
    for (const n of existing) bySide[n.d < 4 ? 0 : 4].push(n);
    const preview = [];
    for (const offset of [0, 4]) {
      const grp = bySide[offset].slice().sort((a, b) => a.t - b.t);
      if (!grp.length) continue;
      if (kind === "chords") {
        let lastC = -999;
        for (let i = 0; i < grp.length; i++) {
          const n = grp[i];
          preview.push({ t: n.t, d: n.d });
          if (i % 3 === 0 && n.t - lastC >= 320) {
            const partner = (n.d % 4) < 2 ? 3 : 0;
            preview.push({ t: n.t, d: offset + partner });
            lastC = n.t;
          }
        }
      } else {
        grp.forEach((n, idx) => {
          preview.push({ t: n.t, d: offset + seq[idx % seq.length] });
        });
      }
    }
    return preview;
  }

  function applyPattern(kind) {
    const p = getProject();
    if (!p) return;
    const cur = B.getCurrentTime();

    if (kind === "duplicate_next") {
      duplicateTargetForward();
      return;
    }

    if (kind === "copy_prev_measure") {
      const mIdx = measureIndexAt(cur);
      if (mIdx <= 1) {
        B.showToast("Estás en el Compás #1; avanza al Compás #2 o posterior para copiar el anterior.", true);
        return;
      }
      const prev = measureBounds(mIdx - 1);
      const curr = measureBounds(mIdx);
      const src = getNotes().filter((n) => {
        const ts = n.t / 1000.0;
        return ts >= prev.t0 - 0.005 && ts < prev.t1 - 0.002 && sideMatchesNote(n, ce.patSide);
      });
      if (!src.length) {
        B.showToast(`El Compás #${mIdx - 1} no tiene flechas en ese lado para copiar.`, true);
        return;
      }
      B.pushUndo();
      const spmMs = secPerMeasure() * 1000.0;
      const keep = getNotes().filter((n) => {
        const ts = n.t / 1000.0;
        if (!(ts >= curr.t0 - 0.005 && ts < curr.t1 - 0.002)) return true;
        return !sideMatchesNote(n, ce.patSide);
      });
      const added = src.map((n) => {
        const nn = { t: Math.round((n.t + spmMs) * 100) / 100, d: n.d };
        if (n.l > 20) nn.l = n.l;
        return nn;
      });
      commitMutation(keep.concat(added), added);
      B.showToast(`📋 Copiadas ${added.length} flechas del Compás #${mIdx - 1} al #${mIdx}.`);
      return;
    }

    const tgt = getTargetRange(cur);
    const targetNotes = tgt.notes || [];

    // Dual smart behavior: if pattern card clicked on EMPTY measure/section, STAMP fresh notes!
    if ((PATTERN_SEQS[kind] || kind === "chords") && targetNotes.length === 0) {
      const stamped = generateStampNotes(kind, tgt.t0, tgt.t1, ce.patSide);
      if (!stamped.length) {
        B.showToast("Rango demasiado corto para crear flechas.", true);
        return;
      }
      B.pushUndo();
      const notes = getNotes().slice().concat(stamped);
      commitMutation(notes, stamped);
      B.showToast(`✨ Creadas ${stamped.length} flechas nuevas en ${tgt.label}.`);
      return;
    }

    if (!targetNotes.length) {
      B.showToast(`No hay flechas en ${tgt.label} para ese lado.`, true);
      return;
    }

    B.pushUndo();
    const notes = getNotes().slice();
    const targetSet = new Set(targetNotes);

    if (kind === "clear") {
      const remaining = notes.filter((n) => !targetSet.has(n));
      commitMutation(remaining, []);
      B.showToast(`🗑 Borradas ${targetNotes.length} flecha(s) en ${tgt.label}.`);
      return;
    }

    if (kind === "mirror") {
      for (const n of notes) {
        if (!targetSet.has(n)) continue;
        const off = n.d < 4 ? 0 : 4;
        n.d = off + (3 - (n.d % 4));
      }
      commitMutation(notes, targetNotes);
      B.showToast(`⇆ Espejo aplicado a ${targetNotes.length} flechas.`);
      return;
    }

    if (kind === "swap") {
      for (const n of notes) {
        if (!targetSet.has(n)) continue;
        n.d = n.d < 4 ? (4 + n.d) : (n.d - 4);
      }
      commitMutation(notes, targetNotes);
      B.showToast(`⇄ Intercambiadas ${targetNotes.length} flechas entre Rival y Boyfriend.`);
      return;
    }

    if (kind === "duet") {
      const added = [];
      for (const n of targetNotes) {
        const otherD = n.d < 4 ? (4 + (3 - n.d)) : (3 - (n.d - 4));
        const nn = { t: n.t, d: otherD };
        if (n.l > 20) nn.l = n.l;
        notes.push(nn);
        added.push(nn);
      }
      commitMutation(notes, targetNotes.concat(added));
      B.showToast(`👥 Dueto creado (+${added.length} flechas en el otro lado).`);
      return;
    }

    if (kind === "quantize") {
      for (const n of notes) {
        if (!targetSet.has(n)) continue;
        n.t = Math.round(snapSec(n.t / 1000.0) * 100000) / 100;
      }
      commitMutation(notes, targetNotes);
      B.showToast(`🧲 ${targetNotes.length} flechas alineadas exactamente al ritmo (1/${ce.snap || 16}).`);
      return;
    }

    // Lane-pattern transforms (stair_up, stair_down, wave, crossover, trill, chords)
    const bySide = { 0: [], 4: [] };
    for (const n of targetNotes) bySide[n.d < 4 ? 0 : 4].push(n);

    if (kind === "chords") {
      const added = [];
      for (const off of [0, 4]) {
        const grp = bySide[off].slice().sort((a, b) => a.t - b.t);
        let lastChordT = -999;
        for (let i = 0; i < grp.length; i++) {
          const n = grp[i];
          if (i % 3 === 0 && n.t - lastChordT >= 320) {
            const d4 = n.d % 4;
            const partner = d4 < 2 ? 3 : 0;
            const nn = { t: n.t, d: off + partner };
            notes.push(nn);
            added.push(nn);
            lastChordT = n.t;
          }
        }
      }
      commitMutation(notes, targetNotes.concat(added));
      B.showToast(`✨ Añadidas ${added.length} flechas dobles (acordes) en ${tgt.label}.`);
      return;
    }

    const seq = PATTERN_SEQS[kind];
    if (seq) {
      for (const off of [0, 4]) {
        const grp = bySide[off].slice().sort((a, b) => a.t - b.t);
        grp.forEach((n, idx) => {
          n.d = off + seq[idx % seq.length];
        });
      }
      commitMutation(notes, targetNotes);
      B.showToast(`✨ Patrón aplicado a ${targetNotes.length} flechas en ${tgt.label}.`);
    }
  }

  // =========================================================================
  // POINTER INTERACTION ON GRID CANVAS
  // =========================================================================
  function getCanvasPos(e) {
    const cv = $("ceGridCanvas");
    const sc = $("ceGridScroll");
    const rect = cv.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const yView = e.clientY - rect.top;
    const yDoc = yView + sc.scrollTop;
    return { x, yView, yDoc, vw: sc.clientWidth };
  }

  function updateCursorStatus(hoverObj) {
    const el = $("ceStatusCursor");
    if (!el || !hoverObj) return;
    const spm = secPerMeasure();
    const mNum = measureIndexAt(hoverObj.snappedSec);
    const stepDiv = ce.snap > 0 ? ce.snap : 16;
    const localSec = Math.max(0, hoverObj.snappedSec - (ce.gridPhaseSec + (mNum - 1) * spm));
    const stepNum = Math.min(stepDiv, Math.max(1, Math.floor((localSec + 1e-5) / (spm / stepDiv)) + 1));
    const laneTxt = hoverObj.d >= 0 ? ` · ${LANE_NAMES[hoverObj.d]}` : "";
    el.textContent = `Compás #${mNum} · Paso ${stepNum}/${stepDiv} · ${B.fmtTime(hoverObj.snappedSec)}${laneTxt}`;
  }

  function setZoom(nextZoom, anchorClientY = null) {
    const sc = $("ceGridScroll");
    const p = getProject();
    let anchorSec = B.getCurrentTime();
    let relY = sc ? sc.clientHeight * 0.3 : 120;
    if (sc && anchorClientY !== null) {
      const rect = sc.getBoundingClientRect();
      relY = Math.max(0, Math.min(sc.clientHeight, anchorClientY - rect.top));
      anchorSec = yToTime(sc.scrollTop + relY);
    }
    ce.zoom = nextZoom;
    if ($("ceZoom")) $("ceZoom").value = String(nextZoom);
    syncSpacerHeight();
    if (sc && p) {
      sc.scrollTop = Math.max(0, timeToY(anchorSec) - relY);
    }
  }

  function bindGridPointerEvents() {
    const cv = $("ceGridCanvas");
    const sc = $("ceGridScroll");
    if (!cv || !sc) return;

    cv.addEventListener("contextmenu", (e) => e.preventDefault());

    // Pause auto-follow briefly if user scrolls manually while playing
    sc.addEventListener("wheel", (e) => {
      if (e.ctrlKey || e.metaKey) {
        e.preventDefault();
        const curIdx = ZOOM_LEVELS.indexOf(ce.zoom);
        const dir = e.deltaY < 0 ? 1 : -1;
        const nextIdx = Math.max(0, Math.min(ZOOM_LEVELS.length - 1, (curIdx < 0 ? 2 : curIdx) + dir));
        if (ZOOM_LEVELS[nextIdx] !== ce.zoom) {
          setZoom(ZOOM_LEVELS[nextIdx], e.clientY);
        }
        return;
      }
      if (B.state.isPlaying) {
        ce.userScrollPauseUntil = performance.now() + 2600;
      }
    }, { passive: false });

    // Double-click on left ruler = seek AND play immediately!
    cv.addEventListener("dblclick", (e) => {
      if (!getProject()) return;
      const pos = getCanvasPos(e);
      const m = getGridMetrics(pos.vw);
      if (pos.x < m.gx0) {
        const ts = snapSec(yToTime(pos.yDoc));
        B.seekTo(ts);
        if (ce.loopActive) setLoopAtTime(ts, ce.loopBars);
        if (!B.state.isPlaying) B.startAudio(ts);
      }
    });

    cv.addEventListener("pointerdown", (e) => {
      const p = getProject();
      if (!p) return;
      const pos = getCanvasPos(e);
      const m = getGridMetrics(pos.vw);

      // Click in left ruler or side waveform strip = seek playhead immediately!
      if (pos.x < m.gx0) {
        const ts = snapCellSec(yToTime(pos.yDoc));
        B.seekTo(ts);
        if (ce.loopActive) setLoopAtTime(ts, ce.loopBars);
        updateScopeBadge(ts);
        ce.drag = { kind: "seek_ruler" };
        cv.setPointerCapture(e.pointerId);
        return;
      }

      const hit = findNoteAt(pos.x, pos.yDoc, m);

      // Right-click = instant erase
      if (e.button === 2) {
        if (hit) {
          B.pushUndo();
          const notes = getNotes().slice();
          notes.splice(hit.idx, 1);
          ce.selectedKeys.delete(noteKey(hit.note));
          commitMutation(notes, null);
        }
        ce.drag = { kind: "erase_sweep" };
        cv.setPointerCapture(e.pointerId);
        return;
      }
      if (e.button !== 0) return;

      // Eraser tool
      if (ce.tool === "erase") {
        if (hit) {
          B.pushUndo();
          const notes = getNotes().slice();
          notes.splice(hit.idx, 1);
          ce.selectedKeys.delete(noteKey(hit.note));
          commitMutation(notes, null);
        }
        ce.drag = { kind: "erase_sweep" };
        cv.setPointerCapture(e.pointerId);
        return;
      }

      // Clicking existing note head or Hold tail
      if (hit) {
        if (hit.part === "hold") {
          B.pushUndo();
          selectNotes([hit.note], false);
          ce.drag = { kind: "resize_hold", note: hit.note };
          cv.setPointerCapture(e.pointerId);
          return;
        }
        const alreadySel = ce.selectedKeys.has(noteKey(hit.note));
        if (e.shiftKey || e.ctrlKey) {
          if (alreadySel) ce.selectedKeys.delete(noteKey(hit.note));
          else ce.selectedKeys.add(noteKey(hit.note));
          updateInspector();
          return;
        }
        if (!alreadySel) selectNotes([hit.note], false);
        const sel = getSelectedNotes();
        B.pushUndo();
        ce.drag = {
          kind: "move_notes",
          startCellSec: snapCellSec(yToTime(pos.yDoc)),
          startSec: yToTime(pos.yDoc),
          startCol: D_TO_COL[hit.note.d],
          items: sel.map((n) => ({ note: n, origT: n.t, origCol: D_TO_COL[n.d] })),
          moved: false,
        };
        cv.setPointerCapture(e.pointerId);
        return;
      }

      // Shift+Drag in Brush mode OR normal drag in Select mode = Box Selection!
      if (ce.tool === "select" || e.shiftKey) {
        if (!e.shiftKey) clearSelection();
        ce.drag = { kind: "marquee", x0: pos.x, y0: pos.yDoc, x1: pos.x, y1: pos.yDoc };
        cv.setPointerCapture(e.pointerId);
        return;
      }

      // Brush mode on empty cell: place note EXACTLY in the clicked square + drag down for Hold!
      const col = xToCol(pos.x, m);
      if (col < 0) return;
      const d = COL_TO_D[col];
      const pointerSec = ce.snap > 0 ? yToTime(pos.yDoc) : yToTime(pos.yDoc - baseStepPx() * 0.5);
      const tSec = snapCellSec(pointerSec);
      const tMs = Math.round(tSec * 100000) / 100;
      B.pushUndo();
      const notes = getNotes().slice();
      const newNote = { t: tMs, d };
      notes.push(newNote);
      setNotes(notes);
      const inserted = getNotes().find((n) => Math.abs(n.t - tMs) < 1 && n.d === d) || newNote;
      selectNotes([inserted], false);
      B.markCustomDirty(true);
      B.updateDifficultyPills();
      previewClickSound(d);
      ce.laneFlash[d] = 0.9;
      ce.drag = { kind: "draw_hold", note: inserted };
      cv.setPointerCapture(e.pointerId);
    });

    cv.addEventListener("pointermove", (e) => {
      const p = getProject();
      if (!p) return;
      const pos = getCanvasPos(e);
      const m = getGridMetrics(pos.vw);
      const rawSec = ce.snap > 0 ? yToTime(pos.yDoc) : yToTime(pos.yDoc - baseStepPx() * 0.5);
      const snapped = snapCellSec(rawSec);
      const col = xToCol(pos.x, m);
      const d = col >= 0 ? COL_TO_D[col] : -1;
      const hit = findNoteAt(pos.x, pos.yDoc, m);

      ce.hover = { col, d, sec: rawSec, snappedSec: snapped, note: hit ? hit.note : null, part: hit ? hit.part : null, inRuler: pos.x < m.gx0 };
      updateCursorStatus(ce.hover);

      // Smart cursor cue
      if (pos.x < m.gx0) cv.style.cursor = "pointer";
      else if (hit && hit.part === "hold") cv.style.cursor = "ns-resize";
      else if (hit && ce.tool === "erase") cv.style.cursor = "not-allowed";
      else if (hit) cv.style.cursor = "grab";
      else cv.style.cursor = ce.tool === "select" ? "default" : "crosshair";

      if (!ce.drag) return;

      if (ce.drag.kind === "seek_ruler") {
        B.seekTo(snapped);
        if (ce.loopActive) setLoopAtTime(snapped, ce.loopBars);
        return;
      }

      if (ce.drag.kind === "erase_sweep") {
        if (hit) {
          const notes = getNotes().slice();
          notes.splice(hit.idx, 1);
          ce.selectedKeys.delete(noteKey(hit.note));
          commitMutation(notes, null, true);
        }
        return;
      }

      if (ce.drag.kind === "draw_hold" || ce.drag.kind === "resize_hold") {
        const n = ce.drag.note;
        const endSec = snapCellSec(rawSec);
        const holdMs = Math.max(0, Math.min(6000, Math.round((endSec * 1000.0) - n.t)));
        if (holdMs >= 65) n.l = holdMs;
        else delete n.l;
        B.markCustomDirty(true);
        updateInspector();
        return;
      }

      if (ce.drag.kind === "move_notes") {
        const curCellSec = snapCellSec(rawSec);
        const snappedDtMs = ce.snap > 0
          ? (curCellSec - ce.drag.startCellSec) * 1000.0
          : (rawSec - ce.drag.startSec) * 1000.0;
        const curCol = col >= 0 ? col : ce.drag.startCol;
        const dCol = curCol - ce.drag.startCol;
        const durMs = (p.duration || 1) * 1000.0;
        const movedRefs = [];
        for (const it of ce.drag.items) {
          const nt = Math.max(0, Math.min(durMs - 15, Math.round((it.origT + snappedDtMs) * 100) / 100));
          const nc = Math.max(0, Math.min(7, it.origCol + dCol));
          it.note.t = nt;
          it.note.d = COL_TO_D[nc];
          movedRefs.push(it.note);
        }
        ce.drag.moved = true;
        ce.selectedKeys.clear();
        for (const r of movedRefs) ce.selectedKeys.add(noteKey(r));
        B.markCustomDirty(true);
        updateInspector();
        return;
      }

      if (ce.drag.kind === "marquee") {
        ce.drag.x1 = pos.x;
        ce.drag.y1 = pos.yDoc;
      }
    });

    cv.addEventListener("pointerup", (e) => {
      if (!ce.drag) return;
      const d = ce.drag;
      ce.drag = null;
      try { cv.releasePointerCapture(e.pointerId); } catch (_) {}

      if (d.kind === "move_notes" && d.moved) {
        const refs = d.items.map((it) => it.note);
        commitMutation(getNotes().slice(), refs);
      } else if (d.kind === "draw_hold" || d.kind === "resize_hold") {
        B.updateDifficultyPills();
        updateInspector();
      } else if (d.kind === "marquee") {
        const m = getGridMetrics(sc.clientWidth);
        const xMin = Math.min(d.x0, d.x1);
        const xMax = Math.max(d.x0, d.x1);
        const yMin = Math.min(d.y0, d.y1);
        const yMax = Math.max(d.y0, d.y1);
        const picked = getNotes().filter((n) => {
          const cy = noteCenterY(n.t / 1000.0);
          if (cy < yMin || cy > yMax) return false;
          const c = D_TO_COL[n.d];
          const cx = colToX(c, m) + m.cw / 2;
          return cx >= xMin && cx <= xMax;
        });
        selectNotes(picked, e.shiftKey);
      }
    });

    cv.addEventListener("pointerleave", () => { ce.hover = null; });
  }

  // =========================================================================
  // TOP SCRUBBER POINTER EVENTS
  // =========================================================================
  function bindScrubberEvents() {
    const wrap = $("ceScrubWrap");
    if (!wrap) return;
    const seekFromEvent = (e) => {
      const p = getProject();
      if (!p) return;
      const rect = wrap.getBoundingClientRect();
      const frac = Math.max(0, Math.min(1, (e.clientX - rect.left) / Math.max(1, rect.width)));
      const t = frac * (p.duration || 1);
      B.seekTo(t);
      scrollToTime(t, true);
      if (ce.loopActive) setLoopAtTime(t, ce.loopBars);
      updateScopeBadge(t);
    };
    wrap.addEventListener("pointerdown", (e) => {
      ce.scrubDragging = true;
      wrap.setPointerCapture(e.pointerId);
      seekFromEvent(e);
    });
    wrap.addEventListener("pointermove", (e) => {
      if (ce.scrubDragging) seekFromEvent(e);
    });
    wrap.addEventListener("pointerup", (e) => {
      ce.scrubDragging = false;
      try { wrap.releasePointerCapture(e.pointerId); } catch (_) {}
    });
  }

  // =========================================================================
  // UI BINDINGS
  // =========================================================================
  function setTool(tool) {
    ce.tool = tool;
    document.querySelectorAll("#ceToolGroup button").forEach((b) => {
      b.classList.toggle("active", b.dataset.cetool === tool);
    });
  }

  function setPlaybackRate(rate) {
    B.state.playbackRate = rate;
    document.querySelectorAll("#ceRateGroup button").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.rate) - rate) < 0.01);
    });
    if ($("selRate")) $("selRate").value = String(rate);
    if (B.state.isPlaying) B.startAudio(B.getCurrentTime());
  }

  function jumpMeasures(delta) {
    const cur = B.getCurrentTime();
    const targetM = Math.max(1, measureIndexAt(cur) + delta);
    const t = measureBounds(targetM).t0;
    B.seekTo(t);
    scrollToTime(t, true);
    if (ce.loopActive) setLoopAtTime(t, ce.loopBars);
    updateScopeBadge(t);
  }

  function bindUI() {
    bindGridPointerEvents();
    bindScrubberEvents();

    // Quick-Guide visibility persisted cleanly
    const guideEl = $("ceQuickGuide");
    const guideBtn = $("ceBtnGuide");
    const setGuideOpen = (open) => {
      if (guideEl) guideEl.classList.toggle("hidden", !open);
      if (guideBtn) guideBtn.classList.toggle("active", open);
      try { localStorage.setItem("fnf_ce_guide_open", open ? "1" : "0"); } catch (_) {}
    };
    let initOpen = true;
    try {
      const saved = localStorage.getItem("fnf_ce_guide_open");
      if (saved === "0") initOpen = false;
    } catch (_) {}
    setGuideOpen(initOpen);
    if (guideBtn) guideBtn.onclick = () => setGuideOpen(guideEl.classList.contains("hidden"));
    if ($("ceBtnCloseGuide")) $("ceBtnCloseGuide").onclick = () => setGuideOpen(false);

    // Top Transport controls
    if ($("ceBtnPlay")) $("ceBtnPlay").onclick = () => (B.state.isPlaying ? B.stopAudio() : B.startAudio());
    if ($("ceBtnPrevPlay")) $("ceBtnPrevPlay").onclick = () => (B.state.isPlaying ? B.stopAudio() : B.startAudio());
    if ($("ceBtnPrevMeasure")) $("ceBtnPrevMeasure").onclick = () => jumpMeasures(-1);
    if ($("ceBtnNextMeasure")) $("ceBtnNextMeasure").onclick = () => jumpMeasures(1);
    if ($("ceBtnLoop")) $("ceBtnLoop").onclick = (e) => toggleLoop(e.shiftKey ? 2 : null);
    if ($("ceBtnPrevLoop")) $("ceBtnPrevLoop").onclick = (e) => toggleLoop(e.shiftKey ? 2 : null);

    // Speed Pills (0.5x | 0.75x | 1.0x)
    document.querySelectorAll("#ceRateGroup button").forEach((btn) => {
      btn.onclick = () => setPlaybackRate(parseFloat(btn.dataset.rate) || 1.0);
    });

    // Audio Mix Pills
    document.querySelectorAll("#ceMixGroup button").forEach((btn) => {
      btn.onclick = () => B.setMixMode(btn.dataset.mix);
    });

    // Metronome & Hitsound & Live Recording
    if ($("ceBtnMetronome")) {
      $("ceBtnMetronome").onclick = () => {
        ce.metronome = !ce.metronome;
        $("ceBtnMetronome").classList.toggle("active", ce.metronome);
      };
    }
    if ($("ceSelHitsound")) {
      $("ceSelHitsound").onchange = (e) => {
        B.state.hitsound = e.target.value;
        if ($("selHitsound")) $("selHitsound").value = e.target.value;
      };
    }
    if ($("ceBtnRec")) $("ceBtnRec").onclick = () => B.toggleLiveRec();
    if ($("ceBtnRecStop")) $("ceBtnRecStop").onclick = () => B.toggleLiveRec(false);
    document.querySelectorAll("#ceRecTargetGroup button").forEach((btn) => {
      btn.onclick = () => {
        B.state.recTarget = btn.dataset.rectarget;
        document.querySelectorAll("#ceRecTargetGroup button").forEach((b) => {
          b.classList.toggle("active", b === btn);
        });
      };
    });
    if ($("ceChkRecReplace")) {
      $("ceChkRecReplace").onchange = (e) => {
        B.state.recReplace = Boolean(e.target.checked);
      };
    }

    // Editing Toolbar
    document.querySelectorAll("#ceToolGroup button").forEach((btn) => {
      btn.onclick = () => setTool(btn.dataset.cetool);
    });
    if ($("ceSnap")) {
      $("ceSnap").onchange = (e) => { ce.snap = parseInt(e.target.value, 10) || 0; };
    }
    if ($("ceZoom")) {
      $("ceZoom").onchange = (e) => setZoom(parseFloat(e.target.value) || 1.5);
    }
    if ($("ceZoomOut")) {
      $("ceZoomOut").onclick = () => {
        const idx = Math.max(0, ZOOM_LEVELS.indexOf(ce.zoom) - 1);
        setZoom(ZOOM_LEVELS[idx]);
      };
    }
    if ($("ceZoomIn")) {
      $("ceZoomIn").onclick = () => {
        const idx = Math.min(ZOOM_LEVELS.length - 1, Math.max(0, ZOOM_LEVELS.indexOf(ce.zoom)) + 1);
        setZoom(ZOOM_LEVELS[idx]);
      };
    }
    if ($("ceWaveMode")) {
      $("ceWaveMode").onchange = (e) => {
        ce.waveMode = e.target.value;
        ce.lastHeaderSig = "";
      };
    }
    if ($("ceBtnFollow")) {
      $("ceBtnFollow").onclick = () => {
        ce.autoFollow = !ce.autoFollow;
        $("ceBtnFollow").classList.toggle("active", ce.autoFollow);
      };
    }
    if ($("ceBtnStepEntry")) {
      $("ceBtnStepEntry").onclick = () => {
        ce.stepEntry = !ce.stepEntry;
        $("ceBtnStepEntry").classList.toggle("active", ce.stepEntry);
        updateInspector();
        if (ce.stepEntry) {
          B.showToast("⌨️ Modo Paso DFJK activo: en pausa, pulsa D F J K (BF) o 1–4 (Rival) para poner flecha y avanzar automáticamente.");
        }
      };
    }
    if ($("ceBtnUndo")) $("ceBtnUndo").onclick = () => { B.undo(); updateInspector(); };
    if ($("ceBtnRedo")) $("ceBtnRedo").onclick = () => { B.redo(); updateInspector(); };
    if ($("ceBtnSave")) $("ceBtnSave").onclick = () => B.saveCustomNotes();

    if ($("ceSelCopyDiff")) {
      $("ceSelCopyDiff").onchange = (e) => {
        const srcDiff = e.target.value;
        e.target.value = "";
        if (!srcDiff || srcDiff === B.state.diff) return;
        const p = getProject();
        if (!p || !p.chart || !p.chart.notes || !p.chart.notes[srcDiff]) return;
        const src = p.chart.notes[srcDiff];
        if (!confirm(`¿Reemplazar las notas de ${B.DIFF_LABELS[B.state.diff]} con una copia de ${B.DIFF_LABELS[srcDiff]} (${src.length} notas)?`)) return;
        B.pushUndo();
        const cloned = src.map((n) => (n.l ? { t: n.t, d: n.d, l: n.l } : { t: n.t, d: n.d }));
        commitMutation(cloned, []);
        B.showToast(`📋 Copiadas ${cloned.length} flechas desde ${B.DIFF_LABELS[srcDiff]}.`);
      };
    }

    // Left Panel: Scope & Side Selectors + Visual 4K Pattern Cards + Hover Hint
    document.querySelectorAll("#ceScopeGroup button").forEach((btn) => {
      btn.onclick = () => setPatScope(btn.dataset.cescope, true);
    });
    document.querySelectorAll("#ceSideGroup button").forEach((btn) => {
      btn.onclick = () => setPatSide(btn.dataset.ceside);
    });
    const hintBox = $("cePatHint");
    document.querySelectorAll("[data-cepat]").forEach((btn) => {
      const kind = btn.dataset.cepat;
      btn.onclick = () => applyPattern(kind);
      btn.addEventListener("mouseenter", () => {
        if (hintBox && btn.dataset.hint) hintBox.textContent = btn.dataset.hint;
        if (PATTERN_SEQS[kind] || kind === "chords") ce.hoverPattern = kind;
      });
      btn.addEventListener("mouseleave", () => {
        if (hintBox) hintBox.textContent = DEFAULT_PAT_HINT;
        ce.hoverPattern = null;
      });
    });

    // Right Panel: Video Mode toggle
    if ($("ceBtnVideoMode")) {
      $("ceBtnVideoMode").onclick = () => {
        const order = ["overlay", "only", "off"];
        ce.videoMode = order[(order.indexOf(ce.videoMode) + 1) % order.length];
        applyVideoModeUI();
      };
    }

    // Inspector: Single note visual lane picker & numeric controls
    const setSingleLane = (newD) => {
      const sel = getSelectedNotes();
      if (sel.length !== 1) return;
      B.pushUndo();
      sel[0].d = newD;
      previewClickSound(newD);
      commitMutation(getNotes().slice(), [sel[0]]);
    };
    document.querySelectorAll("#ceInspSideGroup button").forEach((btn) => {
      btn.onclick = () => {
        const sel = getSelectedNotes();
        if (sel.length !== 1) return;
        const dir = sel[0].d % 4;
        setSingleLane((btn.dataset.inspside === "opp" ? 4 : 0) + dir);
      };
    });
    document.querySelectorAll("#ceInspArrowGroup button").forEach((btn) => {
      btn.onclick = () => {
        const sel = getSelectedNotes();
        if (sel.length !== 1) return;
        const base = sel[0].d >= 4 ? 4 : 0;
        setSingleLane(base + parseInt(btn.dataset.inspdir, 10));
      };
    });
    if ($("ceInspTime")) {
      $("ceInspTime").onchange = (e) => {
        const sel = getSelectedNotes();
        if (sel.length !== 1) return;
        const v = Math.max(0, parseFloat(e.target.value) || 0);
        B.pushUndo();
        sel[0].t = Math.round(v * 100) / 100;
        commitMutation(getNotes().slice(), [sel[0]]);
      };
    }
    if ($("ceBtnTimeMinus")) $("ceBtnTimeMinus").onclick = () => nudgeSelectedTime(-1);
    if ($("ceBtnTimePlus")) $("ceBtnTimePlus").onclick = () => nudgeSelectedTime(1);
    if ($("ceInspLen")) {
      $("ceInspLen").onchange = (e) => {
        const sel = getSelectedNotes();
        if (sel.length !== 1) return;
        const v = Math.max(0, Math.min(6000, parseInt(e.target.value, 10) || 0));
        B.pushUndo();
        if (v < 45) delete sel[0].l;
        else sel[0].l = v;
        commitMutation(getNotes().slice(), [sel[0]]);
      };
    }
    document.querySelectorAll("[data-cehold]").forEach((btn) => {
      btn.onclick = () => setSelectedHoldBeats(parseFloat(btn.dataset.cehold) || 0);
    });
    if ($("ceBtnHoldMinus")) $("ceBtnHoldMinus").onclick = () => adjustSelectedHold(-1);
    if ($("ceBtnHoldPlus")) $("ceBtnHoldPlus").onclick = () => adjustSelectedHold(1);
    if ($("ceBtnDupSel")) $("ceBtnDupSel").onclick = () => duplicateTargetForward();
    if ($("ceBtnDeleteSel")) $("ceBtnDeleteSel").onclick = () => deleteSelectedNotes();

    // Inspector: Multi-note actions
    if ($("ceBtnMultiNudgeUp")) $("ceBtnMultiNudgeUp").onclick = () => nudgeSelectedTime(-1);
    if ($("ceBtnMultiNudgeDown")) $("ceBtnMultiNudgeDown").onclick = () => nudgeSelectedTime(1);
    if ($("ceBtnMultiDup")) $("ceBtnMultiDup").onclick = () => duplicateTargetForward();
    if ($("ceBtnMultiHoldMinus")) $("ceBtnMultiHoldMinus").onclick = () => adjustSelectedHold(-1);
    if ($("ceBtnMultiHoldPlus")) $("ceBtnMultiHoldPlus").onclick = () => adjustSelectedHold(1);
    if ($("ceBtnMultiCopy")) $("ceBtnMultiCopy").onclick = () => copySelectedNotes();
    if ($("ceBtnMultiQuant")) $("ceBtnMultiQuant").onclick = () => applyPattern("quantize");
    if ($("ceBtnMultiMirror")) $("ceBtnMultiMirror").onclick = () => applyPattern("mirror");
    if ($("ceBtnMultiDel")) $("ceBtnMultiDel").onclick = () => deleteSelectedNotes();
  }

  // =========================================================================
  // KEYBOARD SHORTCUTS (BEGINNER + PRO ERGONOMICS)
  // =========================================================================
  function handleKeyDown(e) {
    const k = e.key.toLowerCase();
    const ctrl = e.ctrlKey || e.metaKey;

    if (ctrl && k === "c") { e.preventDefault(); copySelectedNotes(); return true; }
    if (ctrl && k === "x") { e.preventDefault(); copySelectedNotes(); deleteSelectedNotes(); return true; }
    if (ctrl && k === "v") { e.preventDefault(); pasteClipboardAt(B.getCurrentTime()); return true; }
    if (ctrl && k === "d") { e.preventDefault(); duplicateTargetForward(); return true; }
    if (ctrl && k === "a") { e.preventDefault(); selectNotes(getNotes(), false); return true; }

    // Loop toggle: L = cycle 1-bar / 2-bar / off; Shift+L = toggle 2-bar
    if (!ctrl && !e.altKey && k === "l") {
      e.preventDefault();
      toggleLoop(e.shiftKey ? 2 : null);
      return true;
    }

    // Alt + Arrows: nudge selected notes precisely in time or lane!
    if (e.altKey && !ctrl && ce.selectedKeys.size > 0) {
      if (e.code === "ArrowUp") { e.preventDefault(); nudgeSelectedTime(-1); return true; }
      if (e.code === "ArrowDown") { e.preventDefault(); nudgeSelectedTime(1); return true; }
      if (e.code === "ArrowLeft") { e.preventDefault(); shiftSelectedLane(-1); return true; }
      if (e.code === "ArrowRight") { e.preventDefault(); shiftSelectedLane(1); return true; }
    }

    if (ctrl || e.altKey) return false;

    if (k === "v") { e.preventDefault(); setTool("brush"); return true; }
    if (k === "b") { e.preventDefault(); setTool("select"); return true; }
    if (k === "x") { e.preventDefault(); setTool("erase"); return true; }
    if (k === "q") { e.preventDefault(); adjustSelectedHold(-1); return true; }
    if (k === "e") { e.preventDefault(); adjustSelectedHold(1); return true; }
    if (k === "m") { e.preventDefault(); applyPattern("mirror"); return true; }
    if (k === "escape") { clearSelection(); return true; }

    if (k === "delete" || k === "backspace") {
      if (ce.selectedKeys.size > 0) {
        e.preventDefault();
        deleteSelectedNotes();
        return true;
      }
    }

    // Snap subdivision cycling: [ and ]
    if (k === "[" || k === "]") {
      e.preventDefault();
      const idx = SNAP_STEPS.indexOf(ce.snap);
      const next = Math.max(0, Math.min(SNAP_STEPS.length - 1, (idx < 0 ? 3 : idx) + (k === "]" ? 1 : -1)));
      ce.snap = SNAP_STEPS[next];
      if ($("ceSnap")) $("ceSnap").value = String(ce.snap);
      B.showToast(`Cuadrícula: ${ce.snap > 0 ? `1/${ce.snap}` : "Libre"}`);
      return true;
    }

    // Measure navigation: W / S / PageUp / PageDown
    if (k === "w" || e.code === "PageUp") { e.preventDefault(); jumpMeasures(-1); return true; }
    if (k === "s" || e.code === "PageDown") { e.preventDefault(); jumpMeasures(1); return true; }

    // Smooth step navigation with ↑ / ↓ (Shift = 1 full beat!)
    if (e.code === "ArrowUp" || e.code === "ArrowDown") {
      e.preventDefault();
      const step = e.shiftKey ? secPerBeat() : stepDurationSec();
      const dir = e.code === "ArrowDown" ? 1 : -1;
      const t = snapSec(B.getCurrentTime() + dir * step);
      B.seekTo(t);
      scrollToTime(t, true);
      return true;
    }

    // Keyboard note placement at playhead while paused:
    //   1 2 3 4 = Rival (← ↓ ↑ →)
    //   5 6 7 8 or D F J K = Boyfriend (← ↓ ↑ →)
    if (!B.state.isPlaying && !B.state.liveRec) {
      const keyLaneMap = {
        "1": 4, "2": 5, "3": 6, "4": 7,
        "5": 0, "6": 1, "7": 2, "8": 3,
        d: 0, f: 1, j: 2, k: 3,
      };
      if (k in keyLaneMap) {
        e.preventDefault();
        const d = keyLaneMap[k];
        const tSec = snapSec(B.getCurrentTime());
        const tMs = Math.round(tSec * 100000) / 100;
        B.pushUndo();
        const notes = getNotes().slice();
        const existingIdx = notes.findIndex((n) => Math.abs(n.t - tMs) < 12 && n.d === d);
        if (existingIdx >= 0) {
          notes.splice(existingIdx, 1);
          commitMutation(notes, []);
        } else {
          const nn = { t: tMs, d };
          notes.push(nn);
          commitMutation(notes, [nn]);
          previewClickSound(d);
          ce.laneFlash[d] = 1.0;
        }
        // Step-entry auto-advance!
        if (ce.stepEntry) {
          const nextT = snapSec(tSec + stepDurationSec());
          B.seekTo(nextT);
          scrollToTime(nextT, true);
        }
        return true;
      }
    }
    return false;
  }

  // =========================================================================
  // LIFECYCLE & FRAME TICK
  // =========================================================================
  function onProjectLoaded(p) {
    ce.selectedKeys.clear();
    ce.hoverPattern = null;
    ce.loopActive = false;
    ce.gridPhaseSec = computeGridPhase(p);
    ce.lastHeaderSig = "";
    updateLoopButtons();
    syncSpacerHeight();
    loadPreviewVideo(p);
    if ($("ceSectionList")) $("ceSectionList").dataset.renderedFor = "";
    renderSectionsList(0);
    onDifficultyChange(B.state.diff);
    updateInspector();
    scrollToTime(0, false);
  }

  function onDifficultyChange(diff) {
    ce.selectedKeys.clear();
    const badge = $("ceDiffBadge");
    if (badge) {
      badge.textContent = (B.DIFF_LABELS[diff] || diff).toUpperCase();
      badge.className = `live-diff-pill diff-${diff}`;
    }
    updateInspector();
  }

  function onOpen() {
    ce.lastHeaderSig = "";
    syncSpacerHeight();
    const cur = B.getCurrentTime();
    scrollToTime(cur, true);
    renderSectionsList(cur);
    updateInspector();
    if ($("ceSelHitsound")) $("ceSelHitsound").value = B.state.hitsound || "all";
    document.querySelectorAll("#ceRateGroup button").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.rate) - (B.state.playbackRate || 1)) < 0.01);
    });
    const p = getProject();
    if (p) loadPreviewVideo(p);
  }

  function tick(curSec) {
    if (B.state.workspaceView !== "chart") return;
    const p = getProject();
    if (!p) return;

    // Seamless measure loop playback!
    if (B.state.isPlaying && ce.loopActive && curSec >= ce.loopEndSec - 0.018) {
      ce.lastMetronomeBeat = -1;
      ce.lastScheduledGridMs = -1;
      B.seekTo(ce.loopStartSec);
      curSec = ce.loopStartSec;
    }

    scheduleGridAudio(curSec);
    syncPreviewVideo(curSec);

    // Smooth Auto-Follow during playback (respects brief manual scroll pause)
    const sc = $("ceGridScroll");
    if (B.state.isPlaying && ce.autoFollow && sc && !ce.drag && performance.now() > ce.userScrollPauseUntil) {
      const targetTop = Math.max(0, timeToY(curSec) - sc.clientHeight * 0.28);
      sc.scrollTop = targetTop;
    }

    // Update top clock & beat indicator
    const dur = p.duration || 0;
    if ($("ceTimeReadout")) {
      $("ceTimeReadout").textContent = `${B.fmtTime(curSec)} / ${B.fmtShort(dur)}`;
    }
    const spb = secPerBeat();
    const totalBeats = Math.max(0, (curSec - ce.gridPhaseSec) / spb);
    const mNum = Math.floor(totalBeats / 4) + 1;
    const bInM = (totalBeats % 4) + 1;
    if ($("ceBeatReadout")) {
      $("ceBeatReadout").textContent = `Compás #${mNum} · Beat ${bInM.toFixed(1)}`;
    }
    if (Math.abs(curSec - ce.lastCurSec) > 0.15) {
      ce.lastCurSec = curSec;
      updateScopeBadge(curSec);
    }
    if (!ce.hover && $("ceStatusCursor")) {
      $("ceStatusCursor").textContent = `Compás #${mNum} · Beat ${bInM.toFixed(1)} · ${B.fmtTime(curSec)}`;
    }

    renderScrubber(curSec);
    renderVerticalGrid(curSec);
    renderLivePreview(curSec);
    renderSectionsList(curSec);
  }

  bindUI();
  if (typeof ResizeObserver !== "undefined" && $("ceGridScroll")) {
    new ResizeObserver(() => { ce.lastHeaderSig = ""; }).observe($("ceGridScroll"));
  }
  window.addEventListener("resize", () => { ce.lastHeaderSig = ""; });
  window.ChartEditorPro = {
    onOpen,
    onProjectLoaded,
    onDifficultyChange,
    tick,
    handleKeyDown,
    snapTime: snapSec,
  };
})();
