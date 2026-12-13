/**
 * FNF MiMusica Studio v7 — Dedicated Pro Vertical 8-Column FNF Chart Editor
 * Modeled after the official Friday Night Funkin' V-Slice & Psych Engine Chart Editors:
 * - Full-height virtualized vertical 8-column checkerboard grid (Rival ←↓↑→ | BF ←↓↑→)
 * - Vertical vocal/instrumental waveform overlay behind the lanes for ms-exact alignment
 * - Real FNF vector arrows, draggable vertical Hold tails, hover ghost preview, marquee box select
 * - Q/E sustain step editing, 1-8 playhead quick-charting, Ctrl+C/X/V, Copy from diff, Metronome
 * - Side-by-side Live Mini-Highway Preview + Precision ms Note Inspector + 4K Pattern Stamps
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const B = () => window.StudioBridge;

  const RULER_W = 66;
  const SEP_W = 6;
  const TOP_PAD = 24;
  const BASE_PX_PER_BEAT = 96;
  const SNAP_LIST = [4, 8, 12, 16, 24, 32, 0];

  const COL_NAMES = [
    "Rival ←", "Rival ↓", "Rival ↑", "Rival →",
    "BF ←",    "BF ↓",    "BF ↑",    "BF →",
  ];

  const ce = {
    tool: "brush",       // brush | select | erase
    snap: 16,            // 4 | 8 | 12 | 16 | 24 | 32 | 0
    zoom: 1.5,           // 0.75 | 1 | 1.5 | 2 | 3
    waveMode: "vocals",  // vocals | inst | both | off
    metronome: false,
    lastMetBeat: -1,
    selected: new Set(), // Set of note object references in active diff array
    clipboard: [],       // [{ dt, d, l }]
    hover: null,         // { col, tSec, absY, measure, stepIdx, stepsPerMeasure }
    drag: null,          // { type: 'hold'|'move'|'marquee'|'erase', ... }
    marquee: null,       // { x0, y0, x1, y1 } in absolute canvas coords
    lastSecIdx: -1,
  };

  function getLayoutMetrics() {
    const hdr = $("ceGridHeader");
    const opp = hdr && hdr.querySelector(".ce-hdr-opp");
    const bf = hdr && hdr.querySelector(".ce-hdr-bf");
    if (hdr && opp && bf) {
      const hr = hdr.getBoundingClientRect();
      const or = opp.getBoundingClientRect();
      const br = bf.getBoundingClientRect();
      if (or.width >= 100 && br.width >= 100) {
        const rulerW = Math.round(or.left - hr.left);
        const oppW = or.width;
        const sepX = Math.round(or.right - hr.left);
        const sepW = Math.max(4, Math.round(br.left - or.right));
        const bfX = Math.round(br.left - hr.left);
        const cw = oppW / 4.0;
        return { rulerW, cw, sepX, sepW, bfX, endX: Math.round(br.right - hr.left) };
      }
    }
    const cw = window.innerWidth <= 1220 ? 42 : 48;
    const rulerW = RULER_W;
    const sepX = rulerW + 4 * cw;
    const sepW = SEP_W;
    const bfX = sepX + sepW;
    return { rulerW, cw, sepX, sepW, bfX, endX: bfX + 4 * cw };
  }

  function colW() {
    return getLayoutMetrics().cw;
  }

  function colToD(col) {
    return col < 4 ? col + 4 : col - 4;
  }

  function dToCol(d) {
    return d >= 4 ? d - 4 : d + 4;
  }

  function colX(col) {
    const m = getLayoutMetrics();
    return col < 4 ? (m.rulerW + col * m.cw) : (m.bfX + (col - 4) * m.cw);
  }

  function gridEndX() {
    return getLayoutMetrics().endX;
  }

  function getProject() {
    return B() && B().state ? B().state.project : null;
  }

  function getDiff() {
    return (B() && B().state && B().state.diff) || "hard";
  }

  function getNotes() {
    const p = getProject();
    if (!p || !p.chart || !p.chart.notes) return [];
    const d = getDiff();
    if (!p.chart.notes[d]) p.chart.notes[d] = [];
    return p.chart.notes[d];
  }

  function setNotes(arr) {
    const p = getProject();
    if (!p || !p.chart) return;
    p.chart.notes[getDiff()] = arr;
  }

  function getBpm() {
    const p = getProject();
    return Math.max(40, Math.min(260, Number(p && p.bpm) || 120));
  }

  function secPerBeat() {
    return 60.0 / getBpm();
  }

  function stepSec() {
    if (!ce.snap) return secPerBeat() / 4.0;
    return secPerBeat() / (ce.snap / 4.0);
  }

  function pxPerSec() {
    return (BASE_PX_PER_BEAT * ce.zoom) / secPerBeat();
  }

  function tToY(sec) {
    return TOP_PAD + Math.max(0, sec) * pxPerSec();
  }

  function yToT(absY) {
    const p = getProject();
    const dur = (p && p.duration) || 1;
    return Math.max(0, Math.min(dur, (absY - TOP_PAD) / pxPerSec()));
  }

  function snapSec(tSec) {
    const p = getProject();
    const dur = (p && p.duration) || 1;
    if (!ce.snap) return Math.max(0, Math.min(dur, tSec));
    const st = stepSec();
    return Math.max(0, Math.min(dur, Math.round(tSec / st) * st));
  }

  function updateSpacerHeight() {
    const p = getProject();
    const spacer = $("ceGridSpacer");
    if (!spacer || !p) return;
    const dur = Math.max(5, Number(p.duration) || 60);
    const totalH = Math.ceil(TOP_PAD + dur * pxPerSec() + 340);
    spacer.style.height = `${totalH}px`;
  }

  function scrollToTime(sec, centerFrac = 0.30) {
    const sc = $("ceGridScroll");
    if (!sc) return;
    const y = tToY(sec);
    sc.scrollTop = Math.max(0, y - sc.clientHeight * centerFrac);
  }

  // =========================================================================
  // METRONOME (Subtle woodblock beat click during playback)
  // =========================================================================
  function playMetronomeTick(isDownbeat) {
    const bridge = B();
    if (!bridge) return;
    bridge.ensureAudioCtx();
    const ctx = bridge.state.audioCtx;
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(isDownbeat ? 1320 : 880, now);
    osc.frequency.exponentialRampToValueAtTime(isDownbeat ? 620 : 420, now + 0.032);
    gain.gain.setValueAtTime(isDownbeat ? 0.16 : 0.09, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.038);
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.045);
  }

  function checkMetronome(curSec) {
    if (!ce.metronome || !B().state.isPlaying) {
      ce.lastMetBeat = -1;
      return;
    }
    const bIdx = Math.floor(curSec / secPerBeat());
    if (bIdx !== ce.lastMetBeat) {
      if (ce.lastMetBeat >= 0 && bIdx === ce.lastMetBeat + 1) {
        playMetronomeTick(bIdx % 4 === 0);
      }
      ce.lastMetBeat = bIdx;
    }
  }

  // =========================================================================
  // SECTION NAVIGATOR & NOTE INSPECTOR UI
  // =========================================================================
  function renderSectionsNav() {
    const box = $("ceSectionList");
    const cnt = $("ceSecCount");
    const p = getProject();
    if (!box || !p) return;
    const secs = p.sections || [];
    if (cnt) cnt.textContent = String(secs.length);
    const meta = B().SEC_META;
    const fmt = B().fmtShort;

    box.innerHTML = "";
    secs.forEach((s, i) => {
      const m = meta[s.type] || meta.silence;
      const el = document.createElement("div");
      el.className = "ce-sec-item" + (i === ce.lastSecIdx ? " active" : "");
      el.dataset.idx = String(i);
      el.innerHTML = `
        <div class="ce-sec-left">
          <span class="ce-sec-dot" style="background:${m.color}"></span>
          <span>#${i + 1} ${m.label}</span>
        </div>
        <span class="ce-sec-time">${fmt(s.t0)}</span>
      `;
      el.onclick = () => {
        B().seekTo(s.t0);
        scrollToTime(s.t0, 0.22);
      };
      box.appendChild(el);
    });
  }

  function updateSectionHighlight(curSec) {
    const hit = B().findSectionAt(curSec);
    const idx = hit ? hit.idx : -1;
    if (idx === ce.lastSecIdx) return;
    ce.lastSecIdx = idx;
    document.querySelectorAll("#ceSectionList .ce-sec-item").forEach((el) => {
      el.classList.toggle("active", Number(el.dataset.idx) === idx);
    });
  }

  function pruneSelection() {
    const arr = new Set(getNotes());
    for (const n of Array.from(ce.selected)) {
      if (!arr.has(n)) ce.selected.delete(n);
    }
  }

  function updateInspectorUI() {
    pruneSelection();
    const selArr = Array.from(ce.selected).sort((a, b) => a.t - b.t || a.d - b.d);
    const n = selArr.length;

    if ($("ceInspCount")) $("ceInspCount").textContent = `${n} sel.`;
    if ($("cePatScope")) $("cePatScope").textContent = n > 0 ? `${n} sel.` : "Compás actual";
    if ($("ceStatusSelection")) {
      $("ceStatusSelection").textContent = n > 0
        ? `${n} nota${n === 1 ? "" : "s"} seleccionada${n === 1 ? "" : "s"} · Q/E = Cola · Ctrl+C/V · M = Espejo · Del = Borrar`
        : "Clic = Colocar · Arrastra ↓ = Hold · Clic der. = Borrar · Q/E = Cola";
    }

    const pEmpty = $("ceInspEmpty");
    const pSingle = $("ceInspSingle");
    const pMulti = $("ceInspMulti");
    if (!pEmpty || !pSingle || !pMulti) return;

    pEmpty.classList.toggle("hidden", n !== 0);
    pSingle.classList.toggle("hidden", n !== 1);
    pMulti.classList.toggle("hidden", n <= 1);

    if (n === 1) {
      const note = selArr[0];
      $("ceInspTime").value = Math.round(note.t);
      $("ceInspLen").value = Math.round(note.l || 0);
      $("ceInspLane").value = String(note.d);
    } else if (n > 1) {
      const t0 = selArr[0].t / 1000.0;
      const t1 = selArr[selArr.length - 1].t / 1000.0;
      $("ceInspMultiDesc").textContent = `${n} notas seleccionadas (${B().fmtTime(t0)} → ${B().fmtTime(t1)}). Usa las acciones rápidas o Ctrl+C / Ctrl+V para duplicarlas.`;
    }
  }

  function commitNotesChange(keepSelectedRefs = true) {
    const prevSel = keepSelectedRefs ? Array.from(ce.selected) : [];
    const sorted = B().dedupeSortNotes(getNotes());
    setNotes(sorted);
    ce.selected.clear();
    if (keepSelectedRefs) {
      for (const old of prevSel) {
        const match = sorted.find((x) => Math.abs(x.t - old.t) < 0.5 && x.d === old.d);
        if (match) ce.selected.add(match);
      }
    }
    B().markCustomDirty(true);
    B().updateDifficultyPills();
    updateInspectorUI();
  }

  // =========================================================================
  // MAIN VERTICAL 8-COLUMN GRID RENDERER (Virtualized 60 FPS!)
  // =========================================================================
  function renderVerticalGrid(curSec) {
    const sc = $("ceGridScroll");
    const canvas = $("ceGridCanvas");
    const p = getProject();
    if (!sc || !canvas || !p) return;

    const lm = getLayoutMetrics();
    const minGridW = Math.max(310, Math.ceil((lm.endX || 312) + 6));
    const dpr = window.devicePixelRatio || 1;
    const vw = Math.max(minGridW, sc.clientWidth || minGridW);
    const vh = Math.max(260, sc.clientHeight || 420);
    if (canvas.width !== Math.round(vw * dpr) || canvas.height !== Math.round(vh * dpr)) {
      canvas.width = Math.round(vw * dpr);
      canvas.height = Math.round(vh * dpr);
      canvas.style.width = `${vw}px`;
      canvas.style.height = `${vh}px`;
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    const scrollTop = sc.scrollTop;
    const dur = Math.max(1, Number(p.duration) || 60);
    const pps = pxPerSec();
    const spb = secPerBeat();
    const rulerW = lm.rulerW;
    const cw = lm.cw;
    const sepX = lm.sepX;
    const sepW = lm.sepW;
    const gxEnd = lm.endX;
    const laneCols = B().LANE_COLORS;

    const visT0 = Math.max(0, (scrollTop - TOP_PAD - 80) / pps);
    const visT1 = Math.min(dur, (scrollTop + vh - TOP_PAD + 120) / pps);

    // 1) Base background
    ctx.fillStyle = "#080a13";
    ctx.fillRect(0, 0, vw, vh);

    // 2) Section background tint strips + left ruler color bars
    const secs = p.sections || [];
    const secMeta = B().SEC_META;
    for (let i = 0; i < secs.length; i++) {
      const s = secs[i];
      if (s.t1 < visT0 || s.t0 > visT1) continue;
      const y0 = tToY(s.t0) - scrollTop;
      const y1 = tToY(s.t1) - scrollTop;
      const m = secMeta[s.type] || secMeta.silence;
      // Subtle column tint showing who owns this section
      ctx.fillStyle = m.color;
      ctx.globalAlpha = 0.045;
      if (s.type === "opp") ctx.fillRect(colX(0), y0, cw * 4, y1 - y0);
      else if (s.type === "bf" || s.type === "melody") ctx.fillRect(colX(4), y0, cw * 4, y1 - y0);
      else if (s.type === "duet") ctx.fillRect(colX(0), y0, cw * 8 + SEP_W, y1 - y0);
      ctx.globalAlpha = 0.85;
      ctx.fillRect(0, y0, 4, Math.max(2, y1 - y0));
      ctx.globalAlpha = 1.0;
    }

    // 3) Classic FNF Checkerboard Cells (alternating dark/light per beat/subdivision!)
    const divPerBeat = ce.snap ? (ce.snap / 4) : 4;
    const rowStepSec = spb / divPerBeat;
    const firstRow = Math.max(0, Math.floor(visT0 / rowStepSec));
    const lastRow = Math.min(Math.ceil(dur / rowStepSec), Math.ceil(visT1 / rowStepSec) + 1);
    const rowH = rowStepSec * pps;

    for (let r = firstRow; r < lastRow; r++) {
      const y = tToY(r * rowStepSec) - scrollTop;
      if (y > vh || y + rowH < 0) continue;
      const drawH = Math.max(1, rowH);
      for (let c = 0; c < 8; c++) {
        const isAlt = (r + c) % 2 === 0;
        if (c < 4) {
          ctx.fillStyle = isAlt ? "rgba(255, 84, 112, 0.032)" : "rgba(255, 255, 255, 0.014)";
        } else {
          ctx.fillStyle = isAlt ? "rgba(0, 240, 255, 0.030)" : "rgba(255, 255, 255, 0.014)";
        }
        ctx.fillRect(colX(c), y, cw, drawH);
      }
    }

    // 4) Vertical Audio Waveform RIGHT BEHIND the 8 columns (ms-exact vocal visual guide!)
    if (ce.waveMode !== "off" && p.peaks) {
      const centerMidX = sepX + sepW * 0.5;
      const maxHalfW = 3.7 * cw;

      const drawWave = (arr, color) => {
        if (!arr || arr.length < 2) return;
        const idx0 = Math.max(0, Math.floor((visT0 / dur) * arr.length));
        const idx1 = Math.min(arr.length - 1, Math.ceil((visT1 / dur) * arr.length));
        const binSec = dur / arr.length;
        const binH = Math.max(1.5, binSec * pps);
        ctx.fillStyle = color;
        for (let i = idx0; i <= idx1; i++) {
          const v = arr[i];
          if (v < 0.025) continue;
          const wy = tToY(i * binSec) - scrollTop;
          const bw = v * maxHalfW;
          ctx.fillRect(centerMidX - bw, wy, bw * 2, binH + 0.5);
        }
      };
      if (ce.waveMode === "inst" || ce.waveMode === "both") {
        drawWave(p.peaks.inst, "rgba(56, 189, 248, 0.14)");
      }
      if (ce.waveMode === "vocals" || ce.waveMode === "both") {
        drawWave(p.peaks.vocals, "rgba(255, 46, 147, 0.22)");
      }
    }

    // 5) Vertical Column Lines + Gold Center Separator
    ctx.lineWidth = 1;
    for (let c = 0; c <= 8; c++) {
      if (c === 4) continue;
      const x = c < 4 ? (rulerW + c * cw) : (lm.bfX + (c - 4) * cw);
      ctx.strokeStyle = (c === 0 || c === 8) ? "rgba(255,255,255,0.16)" : "rgba(255,255,255,0.065)";
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, vh);
      ctx.stroke();
    }
    ctx.fillStyle = "rgba(249, 207, 81, 0.16)";
    ctx.fillRect(sepX, 0, sepW, vh);
    ctx.strokeStyle = "rgba(249, 207, 81, 0.55)";
    ctx.beginPath();
    ctx.moveTo(sepX, 0); ctx.lineTo(sepX, vh);
    ctx.moveTo(sepX + sepW, 0); ctx.lineTo(sepX + sepW, vh);
    ctx.stroke();

    // 6) Horizontal Measure / Beat / Subdivision Lines + Left Ruler Labels
    ctx.fillStyle = "#0e121f";
    ctx.fillRect(4, 0, rulerW - 4, vh);
    ctx.strokeStyle = "rgba(255,255,255,0.12)";
    ctx.beginPath();
    ctx.moveTo(rulerW, 0);
    ctx.lineTo(rulerW, vh);
    ctx.stroke();

    const stepsPerMeasure = Math.round(divPerBeat * 4);
    for (let r = firstRow; r <= lastRow; r++) {
      const t = r * rowStepSec;
      const y = Math.round(tToY(t) - scrollTop) + 0.5;
      if (y < -2 || y > vh + 2) continue;

      const isMeasure = (r % stepsPerMeasure === 0);
      const isBeat = (r % Math.round(divPerBeat) === 0);
      const isHalfBeat = !isBeat && (divPerBeat % 2 === 0) && (r % Math.round(divPerBeat / 2) === 0);

      if (isMeasure) {
        ctx.strokeStyle = "rgba(249, 207, 81, 0.62)";
        ctx.lineWidth = 1.6;
      } else if (isBeat) {
        ctx.strokeStyle = "rgba(148, 163, 184, 0.28)";
        ctx.lineWidth = 1.1;
      } else if (isHalfBeat) {
        ctx.strokeStyle = "rgba(56, 189, 248, 0.14)";
        ctx.lineWidth = 1;
      } else {
        ctx.strokeStyle = "rgba(255, 255, 255, 0.055)";
        ctx.lineWidth = 1;
      }

      ctx.beginPath();
      ctx.moveTo(rulerW, y);
      ctx.lineTo(gxEnd, y);
      ctx.stroke();

      if (isMeasure) {
        const mNum = Math.floor(r / stepsPerMeasure) + 1;
        ctx.font = "700 11px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#f9cf51";
        ctx.textAlign = "right";
        ctx.fillText(`#${mNum}`, rulerW - 7, y + 12);
        ctx.font = "500 9.5px 'JetBrains Mono', monospace";
        ctx.fillStyle = "#64748b";
        ctx.fillText(B().fmtShort(t), rulerW - 7, y + 23);
      } else if (isBeat && rowH * divPerBeat >= 62) {
        const bInM = (Math.floor(r / divPerBeat) % 4) + 1;
        ctx.font = "500 9.5px 'JetBrains Mono', monospace";
        ctx.fillStyle = "rgba(148,163,184,0.45)";
        ctx.textAlign = "right";
        ctx.fillText(`.${bInM}`, rulerW - 8, y + 10);
      }
    }

    // 7) Right Gutter: Synced Lyrics alongside their exact vertical time!
    const gutterW = vw - gxEnd;
    if (gutterW > 55) {
      ctx.fillStyle = "#0b0e19";
      ctx.fillRect(gxEnd, 0, gutterW, vh);
      ctx.strokeStyle = "rgba(255,255,255,0.10)";
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(gxEnd, 0);
      ctx.lineTo(gxEnd, vh);
      ctx.stroke();

      const synced = p.syncedLyrics || [];
      ctx.font = "500 11px Inter, sans-serif";
      ctx.textAlign = "left";
      let lastLyricY = -999;
      for (let i = 0; i < synced.length; i++) {
        const ln = synced[i];
        if (ln.t1 < visT0 || ln.t0 > visT1) continue;
        const ly = tToY(ln.t0) - scrollTop;
        if (ly - lastLyricY < 16) continue;
        const activeNow = curSec >= ln.t0 - 0.05 && curSec <= ln.t1 + 0.05;
        ctx.fillStyle = activeNow ? "#38bdf8" : "rgba(148, 163, 184, 0.72)";
        const raw = String(ln.text || "").replace(/\n/g, " ").trim();
        const maxCh = Math.max(8, Math.floor((gutterW - 16) / 6.3));
        const txt = raw.length > maxCh ? raw.slice(0, maxCh - 1) + "…" : raw;
        ctx.fillText(txt, gxEnd + 8, ly + 4);
        lastLyricY = ly;
      }
    }

    // 8) Hover Ghost Note Preview (exact snapped cell before click!)
    if (ce.hover && ce.tool === "brush" && !ce.drag) {
      const hy = tToY(ce.hover.tSec) - scrollTop;
      const hx = colX(ce.hover.col) + cw * 0.5;
      const hd = colToD(ce.hover.col);
      ctx.save();
      ctx.globalAlpha = 0.34;
      ctx.fillStyle = laneCols[hd % 4];
      ctx.fillRect(colX(ce.hover.col) + 1, hy - Math.min(18, rowH * 0.5), cw - 2, Math.min(36, Math.max(12, rowH)));
      ctx.globalAlpha = 0.70;
      B().drawArrow(ctx, hx, hy, Math.min(32, cw * 0.72), hd % 4, laneCols[hd % 4], "#ffffff", 1.5);
      ctx.restore();
    }

    // 9) Notes: Vertical Sustain Tails + Real Vector FNF Arrows + Selection Halos!
    const notes = getNotes();
    const arrowSz = Math.min(34, cw * 0.74);

    // Pass A: Sustain tails first so arrows sit crisply on top
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      if (!n.l || n.l <= 0) continue;
      const nt0 = n.t / 1000.0;
      const nt1 = (n.t + n.l) / 1000.0;
      if (nt1 < visT0 || nt0 > visT1) continue;

      const col = dToCol(n.d);
      const cx = colX(col) + cw * 0.5;
      const y0 = tToY(nt0) - scrollTop;
      const y1 = tToY(nt1) - scrollTop;
      const cHex = laneCols[n.d % 4];
      const isSel = ce.selected.has(n);

      ctx.save();
      ctx.fillStyle = cHex;
      ctx.globalAlpha = isSel ? 0.62 : 0.42;
      ctx.beginPath();
      ctx.roundRect(cx - 6, y0, 12, Math.max(8, y1 - y0), [0, 0, 6, 6]);
      ctx.fill();

      ctx.fillStyle = "#ffffff";
      ctx.globalAlpha = 0.28;
      ctx.fillRect(cx - 2, y0 + 2, 4, Math.max(4, y1 - y0 - 6));

      // Draggable tail handle bar at bottom of Hold!
      ctx.globalAlpha = 1.0;
      ctx.fillStyle = isSel ? "#ffffff" : "#f9cf51";
      ctx.beginPath();
      ctx.roundRect(cx - 10, y1 - 3, 20, 6, 3);
      ctx.fill();
      ctx.restore();
    }

    // Pass B: Arrow heads
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const nt = n.t / 1000.0;
      if (nt < visT0 - 0.1 || nt > visT1 + 0.1) continue;

      const col = dToCol(n.d);
      const cx = colX(col) + cw * 0.5;
      const cy = tToY(nt) - scrollTop;
      const cHex = laneCols[n.d % 4];
      const isSel = ce.selected.has(n);

      if (isSel) {
        ctx.save();
        ctx.fillStyle = "rgba(255, 255, 255, 0.16)";
        ctx.strokeStyle = "#f9cf51";
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(colX(col) + 2, cy - arrowSz * 0.56, cw - 4, arrowSz * 1.12, 6);
        ctx.fill();
        ctx.stroke();
        ctx.restore();
      }

      B().drawArrow(ctx, cx, cy, arrowSz, n.d % 4, cHex, isSel ? "#f9cf51" : "#0b0d18", isSel ? 2.4 : 2.0);
    }

    // 10) Box-Select Marquee Rectangle
    if (ce.marquee) {
      const mx0 = Math.min(ce.marquee.x0, ce.marquee.x1);
      const mx1 = Math.max(ce.marquee.x0, ce.marquee.x1);
      const my0 = Math.min(ce.marquee.y0, ce.marquee.y1) - scrollTop;
      const my1 = Math.max(ce.marquee.y0, ce.marquee.y1) - scrollTop;
      ctx.save();
      ctx.fillStyle = "rgba(59, 130, 246, 0.18)";
      ctx.strokeStyle = "rgba(96, 165, 250, 0.92)";
      ctx.lineWidth = 1.5;
      ctx.fillRect(mx0, my0, mx1 - mx0, my1 - my0);
      ctx.strokeRect(mx0, my0, mx1 - mx0, my1 - my0);
      ctx.restore();
    }

    // 11) Glowing Horizontal Playhead Line!
    const py = tToY(curSec) - scrollTop;
    if (py >= -4 && py <= vh + 4) {
      ctx.save();
      ctx.strokeStyle = "#f9cf51";
      ctx.lineWidth = 2.4;
      ctx.shadowColor = "rgba(249, 207, 81, 0.65)";
      ctx.shadowBlur = 8;
      ctx.beginPath();
      ctx.moveTo(0, py);
      ctx.lineTo(vw, py);
      ctx.stroke();
      // Playhead left triangle marker
      ctx.fillStyle = "#f9cf51";
      ctx.beginPath();
      ctx.moveTo(4, py - 6);
      ctx.lineTo(14, py);
      ctx.lineTo(4, py + 6);
      ctx.closePath();
      ctx.fill();
      ctx.restore();
    }

    ctx.restore();
  }

  // =========================================================================
  // SIDE-BY-SIDE LIVE MINI-HIGHWAY PREVIEW CANVAS
  // =========================================================================
  function renderMiniHighway(curSec) {
    const canvas = $("cePreviewCanvas");
    const p = getProject();
    if (!canvas || !p) return;

    const dpr = window.devicePixelRatio || 1;
    const w = canvas.clientWidth || 272;
    const h = canvas.clientHeight || 196;
    if (canvas.width !== Math.round(w * dpr) || canvas.height !== Math.round(h * dpr)) {
      canvas.width = Math.round(w * dpr);
      canvas.height = Math.round(h * dpr);
    }

    const ctx = canvas.getContext("2d");
    ctx.save();
    ctx.scale(dpr, dpr);

    ctx.fillStyle = "#080a14";
    ctx.fillRect(0, 0, w, h);

    const receptorY = 38;
    const laneStep = Math.min(28, (w * 0.44) / 4);
    const arrowSz = Math.min(22, laneStep * 0.78);
    const laneX = (d) => (d >= 4 ? w * 0.25 : w * 0.75) + ((d % 4) - 1.5) * laneStep;
    const laneCols = B().LANE_COLORS;

    // Divider + labels
    ctx.strokeStyle = "rgba(255,255,255,0.10)";
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(w / 2, 0);
    ctx.lineTo(w / 2, h);
    ctx.stroke();

    ctx.font = "700 9.5px Inter, sans-serif";
    ctx.textAlign = "center";
    ctx.fillStyle = "#ff6b8b";
    ctx.fillText("RIVAL", w * 0.25, 13);
    ctx.fillStyle = "#38bdf8";
    ctx.fillText("BOYFRIEND", w * 0.75, 13);

    const flash = B().state.receptorFlash;
    for (let d = 0; d < 8; d++) flash[d] = Math.max(0, flash[d] - 0.12);

    const notes = getNotes();
    const diff = getDiff();
    const scrollSpd = (p.chart && p.chart.scrollSpeed && p.chart.scrollSpeed[diff]) || B().DEFAULT_SPEEDS[diff] || 2.8;
    const pxPerMs = 0.145 * scrollSpd;
    const curMs = curSec * 1000.0;
    const visAheadMs = (h - receptorY + 50) / pxPerMs;

    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const dt = n.t - curMs;
      if (dt < -35) continue;
      if (dt > 24) break;
      if (B().state.isPlaying && dt <= 16 && dt >= -28) flash[n.d] = 1.0;
    }

    // Receptors
    for (let d = 0; d < 8; d++) {
      const x = laneX(d);
      const fl = flash[d];
      const c = laneCols[d % 4];
      B().drawArrow(ctx, x, receptorY, arrowSz * (1 + fl * 0.14), d % 4, fl > 0.15 ? c : "rgba(26,30,52,0.9)", fl > 0.15 ? "#ffffff" : "rgba(148,163,184,0.6)", 1.4);
    }

    // Notes + Sustains scrolling upward
    for (let i = 0; i < notes.length; i++) {
      const n = notes[i];
      const endMs = n.t + (n.l || 0);
      if (endMs < curMs - 60) continue;
      if (n.t > curMs + visAheadMs) break;
      const x = laneX(n.d);
      const y = receptorY + (n.t - curMs) * pxPerMs;
      const c = laneCols[n.d % 4];

      if (n.l && n.l > 0) {
        const yEnd = receptorY + (endMs - curMs) * pxPerMs;
        const yTop = Math.max(receptorY, y);
        if (yEnd > yTop) {
          ctx.fillStyle = c;
          ctx.globalAlpha = 0.50;
          ctx.fillRect(x - 3.5, yTop, 7, yEnd - yTop);
          ctx.globalAlpha = 1.0;
        }
      }
      if (y >= receptorY - 12 && y <= h + 24) {
        B().drawArrow(ctx, x, y, arrowSz, n.d % 4, c, "#090b14", 1.5);
      }
    }

    ctx.restore();

    // Update live mini lyric pill + clock/beat readouts
    const lyrEl = $("ceLyricBar");
    if (lyrEl) {
      const synced = p.syncedLyrics || [];
      let txt = "";
      for (let i = 0; i < synced.length; i++) {
        if (curSec >= synced[i].t0 - 0.04 && curSec <= synced[i].t1 + 0.06) {
          txt = String(synced[i].text || "").replace(/\n/g, " ").trim();
          break;
        }
      }
      lyrEl.textContent = txt;
      lyrEl.classList.toggle("hidden", !txt);
    }

    if ($("ceTimeReadout")) $("ceTimeReadout").textContent = B().fmtTime(curSec);
    if ($("ceBeatReadout")) {
      const totalBeats = curSec / secPerBeat();
      const measure = Math.floor(totalBeats / 4) + 1;
      const beatInM = (totalBeats % 4) + 1;
      $("ceBeatReadout").textContent = `Compás ${measure} · Beat ${beatInM.toFixed(1)}`;
    }
  }

  // =========================================================================
  // POINTER / HIT-TESTING ON THE VERTICAL 8-COLUMN GRID
  // =========================================================================
  function pointerToGrid(e) {
    const sc = $("ceGridScroll");
    const canvas = $("ceGridCanvas");
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left;
    const screenY = e.clientY - rect.top;
    const absY = screenY + sc.scrollTop;
    const tSec = yToT(absY);
    const snappedT = snapSec(tSec);

    const lm = getLayoutMetrics();
    let col = -1;
    if (x >= lm.rulerW && x < lm.sepX) {
      col = Math.min(3, Math.floor((x - lm.rulerW) / lm.cw));
    } else if (x >= lm.bfX && x < lm.endX) {
      col = 4 + Math.min(3, Math.floor((x - lm.bfX) / lm.cw));
    }

    const divPerBeat = ce.snap ? (ce.snap / 4) : 4;
    const stepsPerMeasure = Math.round(divPerBeat * 4);
    const stepIdxGlobal = Math.round(snappedT / (secPerBeat() / divPerBeat));
    const measure = Math.floor(stepIdxGlobal / stepsPerMeasure) + 1;
    const stepInM = (stepIdxGlobal % stepsPerMeasure) + 1;

    return { x, screenY, absY, tSec, snappedT, col, measure, stepInM, stepsPerMeasure };
  }

  function findNoteAt(x, absY) {
    const notes = getNotes();
    const cw = colW();
    for (let i = notes.length - 1; i >= 0; i--) {
      const n = notes[i];
      const col = dToCol(n.d);
      const cx0 = colX(col);
      if (x < cx0 || x > cx0 + cw) continue;
      const y0 = tToY(n.t / 1000.0);
      const y1 = n.l && n.l > 0 ? tToY((n.t + n.l) / 1000.0) : y0;
      if (n.l && n.l > 0 && Math.abs(absY - y1) <= 11) return { note: n, part: "hold" };
      if (Math.abs(absY - y0) <= 18) return { note: n, part: "head" };
      if (n.l && n.l > 0 && absY > y0 && absY < y1) return { note: n, part: "hold" };
    }
    return null;
  }

  function eraseNoteAt(x, absY) {
    const hit = findNoteAt(x, absY);
    if (!hit) return false;
    const arr = getNotes();
    const idx = arr.indexOf(hit.note);
    if (idx >= 0) {
      arr.splice(idx, 1);
      ce.selected.delete(hit.note);
      B().markCustomDirty(true);
      B().updateDifficultyPills();
      updateInspectorUI();
      return true;
    }
    return false;
  }

  function setupGridPointerEvents() {
    const canvas = $("ceGridCanvas");
    if (!canvas) return;

    canvas.addEventListener("contextmenu", (e) => e.preventDefault());

    // Touch-to-mouse bridge for Android/iOS phones inside Editor Pro 8C (1 finger = place/drag, 2 fingers = scroll)
    const dispatchTouchMouse = (type, touch) => {
      const target = type === "mousedown" ? canvas : window;
      target.dispatchEvent(new MouseEvent(type, {
        bubbles: true,
        cancelable: true,
        clientX: touch.clientX,
        clientY: touch.clientY,
        button: 0,
      }));
    };
    canvas.addEventListener("touchstart", (e) => {
      if (e.touches.length === 1) {
        e.preventDefault();
        dispatchTouchMouse("mousedown", e.touches[0]);
      }
    }, { passive: false });
    canvas.addEventListener("touchmove", (e) => {
      if (e.touches.length === 1 && ce.drag) {
        e.preventDefault();
        dispatchTouchMouse("mousemove", e.touches[0]);
      }
    }, { passive: false });
    canvas.addEventListener("touchend", (e) => {
      if (ce.drag && e.changedTouches.length > 0) {
        dispatchTouchMouse("mouseup", e.changedTouches[0]);
      }
    });

    canvas.addEventListener("mousedown", (e) => {
      const p = getProject();
      if (!p) return;
      const g = pointerToGrid(e);

      // Left ruler click -> Seek playhead immediately!
      if (g.x < getLayoutMetrics().rulerW) {
        B().seekTo(e.shiftKey ? g.tSec : g.snappedT);
        return;
      }

      // Right-click OR Eraser tool -> Fast sweep delete!
      if (e.button === 2 || ce.tool === "erase") {
        if (g.col < 0) return;
        B().pushUndo();
        ce.drag = { type: "erase" };
        eraseNoteAt(g.x, g.absY);
        return;
      }

      if (e.button !== 0) return;

      const hit = g.col >= 0 ? findNoteAt(g.x, g.absY) : null;

      // Marquee Box Selection (Select tool on empty space OR Shift+Drag on empty space)
      if (!hit && (ce.tool === "select" || e.shiftKey || g.col < 0)) {
        if (!e.shiftKey) ce.selected.clear();
        ce.marquee = { x0: g.x, y0: g.absY, x1: g.x, y1: g.absY };
        ce.drag = { type: "marquee" };
        updateInspectorUI();
        return;
      }

      // Existing note clicked -> select + drag move OR drag hold tail!
      if (hit) {
        if (e.altKey) {
          B().pushUndo();
          eraseNoteAt(g.x, g.absY);
          return;
        }
        if (e.shiftKey) {
          if (ce.selected.has(hit.note)) ce.selected.delete(hit.note);
          else ce.selected.add(hit.note);
          updateInspectorUI();
          return;
        }
        if (!ce.selected.has(hit.note)) {
          ce.selected.clear();
          ce.selected.add(hit.note);
        }
        B().pushUndo();
        if (hit.part === "hold") {
          ce.drag = { type: "hold", note: hit.note };
        } else {
          const origins = new Map();
          for (const n of ce.selected) {
            origins.set(n, { t: n.t, col: dToCol(n.d) });
          }
          ce.drag = {
            type: "move",
            anchorT: hit.note.t,
            anchorCol: dToCol(hit.note.d),
            startSnapSec: g.snappedT,
            startCol: g.col,
            origins,
          };
        }
        updateInspectorUI();
        return;
      }

      // Brush on empty cell -> Place snapped note & drag down immediately to draw Hold!
      if (g.col >= 0 && ce.tool === "brush") {
        B().pushUndo();
        const d = colToD(g.col);
        const tMs = Math.round(g.snappedT * 100000) / 100;
        const newNote = { t: tMs, d };
        const arr = getNotes();
        arr.push(newNote);
        const sorted = B().dedupeSortNotes(arr);
        setNotes(sorted);
        const inserted = sorted.find((n) => Math.abs(n.t - tMs) < 0.5 && n.d === d);
        ce.selected.clear();
        if (inserted) {
          ce.selected.add(inserted);
          ce.drag = { type: "hold", note: inserted };
        }
        // Soft hitsound feedback on note placement
        B().ensureAudioCtx();
        if (B().state.audioCtx) B().playHitsound(B().state.audioCtx.currentTime, d < 4, false);
        B().markCustomDirty(true);
        B().updateDifficultyPills();
        updateInspectorUI();
      }
    });

    canvas.addEventListener("mousemove", (e) => {
      const p = getProject();
      if (!p) return;
      const g = pointerToGrid(e);

      // Update live cursor status readout
      if ($("ceStatusCursor")) {
        const colLbl = g.col >= 0 ? ` · ${COL_NAMES[g.col]}` : "";
        const snapLbl = ce.snap ? `Paso ${g.stepInM}/${g.stepsPerMeasure}` : "Libre";
        $("ceStatusCursor").textContent = `Compás #${g.measure} · ${snapLbl} · ${B().fmtTime(g.snappedT)}${colLbl}`;
      }

      if (ce.drag) {
        if (ce.drag.type === "erase") {
          eraseNoteAt(g.x, g.absY);
          return;
        }
        if (ce.drag.type === "marquee" && ce.marquee) {
          ce.marquee.x1 = g.x;
          ce.marquee.y1 = g.absY;
          return;
        }
        if (ce.drag.type === "hold" && ce.drag.note) {
          const endSec = snapSec(g.tSec);
          const lenMs = Math.round((endSec * 1000.0 - ce.drag.note.t) * 100) / 100;
          const minHold = Math.max(90, stepSec() * 700);
          if (lenMs >= minHold) ce.drag.note.l = Math.min(6000, Math.round(lenMs));
          else delete ce.drag.note.l;
          B().markCustomDirty(true);
          updateInspectorUI();
          return;
        }
        if (ce.drag.type === "move") {
          const dtMs = (g.snappedT - ce.drag.startSnapSec) * 1000.0;
          const dCol = g.col >= 0 ? (g.col - ce.drag.startCol) : 0;
          const durMs = (p.duration || 1) * 1000.0;
          for (const [note, orig] of ce.drag.origins.entries()) {
            note.t = Math.round(Math.max(0, Math.min(durMs, orig.t + dtMs)) * 100) / 100;
            const nc = Math.max(0, Math.min(7, orig.col + dCol));
            note.d = colToD(nc);
          }
          B().markCustomDirty(true);
          updateInspectorUI();
          return;
        }
      }

      // Hover state + smart cursor
      if (g.col >= 0) {
        ce.hover = { col: g.col, tSec: g.snappedT, absY: g.absY };
        const hit = findNoteAt(g.x, g.absY);
        if (ce.tool === "erase") canvas.style.cursor = "not-allowed";
        else if (ce.tool === "select") canvas.style.cursor = hit ? (hit.part === "hold" ? "ns-resize" : "grab") : "crosshair";
        else canvas.style.cursor = hit ? (hit.part === "hold" ? "ns-resize" : "grab") : "crosshair";
      } else {
        ce.hover = null;
        canvas.style.cursor = g.x < getLayoutMetrics().rulerW ? "pointer" : "default";
      }
    });

    canvas.addEventListener("mouseleave", () => {
      ce.hover = null;
    });

    window.addEventListener("mouseup", () => {
      if (!ce.drag) return;
      const dtype = ce.drag.type;
      if (dtype === "marquee" && ce.marquee) {
        const x0 = Math.min(ce.marquee.x0, ce.marquee.x1);
        const x1 = Math.max(ce.marquee.x0, ce.marquee.x1);
        const y0 = Math.min(ce.marquee.y0, ce.marquee.y1);
        const y1 = Math.max(ce.marquee.y0, ce.marquee.y1);
        const cw = colW();
        const notes = getNotes();
        for (const n of notes) {
          const cx = colX(dToCol(n.d)) + cw * 0.5;
          const cy = tToY(n.t / 1000.0);
          if (cx >= x0 && cx <= x1 && cy >= y0 && cy <= y1) {
            ce.selected.add(n);
          }
        }
        ce.marquee = null;
        updateInspectorUI();
      } else if (dtype === "move" || dtype === "hold") {
        commitNotesChange(true);
      }
      ce.drag = null;
    });
  }

  // =========================================================================
  // EDITING OPERATIONS (Sustain Q/E, Copy/Paste, 4K Pattern Stamps, Diff Copy)
  // =========================================================================
  function adjustSelectedHold(deltaSteps) {
    pruneSelection();
    if (!ce.selected.size) return false;
    B().pushUndo();
    const stMs = Math.round(stepSec() * 1000.0);
    for (const n of ce.selected) {
      const curL = n.l || 0;
      const nxt = curL + deltaSteps * stMs;
      if (nxt < 80) delete n.l;
      else n.l = Math.min(6000, Math.round(nxt));
    }
    commitNotesChange(true);
    return true;
  }

  function deleteSelectedNotes() {
    pruneSelection();
    if (!ce.selected.size) return false;
    B().pushUndo();
    const kept = getNotes().filter((n) => !ce.selected.has(n));
    const count = getNotes().length - kept.length;
    setNotes(kept);
    ce.selected.clear();
    B().markCustomDirty(true);
    B().updateDifficultyPills();
    updateInspectorUI();
    B().showToast(`🗑 Borradas ${count} nota${count === 1 ? "" : "s"}.`);
    return true;
  }

  function copySelectedNotes(cut = false) {
    pruneSelection();
    if (!ce.selected.size) {
      B().showToast("Selecciona una o más notas primero para copiar.", true);
      return false;
    }
    const arr = Array.from(ce.selected).sort((a, b) => a.t - b.t || a.d - b.d);
    const t0 = arr[0].t;
    ce.clipboard = arr.map((n) => ({ dt: n.t - t0, d: n.d, l: n.l || 0 }));
    if (cut) {
      deleteSelectedNotes();
      B().showToast(`✂ Cortadas ${ce.clipboard.length} notas.`);
    } else {
      B().showToast(`📋 Copiadas ${ce.clipboard.length} notas. Mueve el cursor y pulsa Ctrl+V.`);
    }
    return true;
  }

  function pasteNotesAtPlayhead() {
    if (!ce.clipboard.length || !getProject()) return false;
    B().pushUndo();
    const baseMs = Math.round(snapSec(B().getCurrentTime()) * 100000) / 100;
    const durMs = (getProject().duration || 1) * 1000.0;
    const arr = getNotes();
    const pastedRefs = [];
    for (const item of ce.clipboard) {
      const nt = Math.round((baseMs + item.dt) * 100) / 100;
      if (nt < 0 || nt > durMs) continue;
      const obj = { t: nt, d: item.d };
      if (item.l && item.l >= 80) obj.l = item.l;
      arr.push(obj);
      pastedRefs.push(obj);
    }
    const sorted = B().dedupeSortNotes(arr);
    setNotes(sorted);
    ce.selected.clear();
    for (const ref of pastedRefs) {
      const match = sorted.find((x) => Math.abs(x.t - ref.t) < 0.5 && x.d === ref.d);
      if (match) ce.selected.add(match);
    }
    B().markCustomDirty(true);
    B().updateDifficultyPills();
    updateInspectorUI();
    B().showToast(`📌 Pegadas ${pastedRefs.length} notas en ${B().fmtTime(baseMs / 1000.0)}.`);
    return true;
  }

  function toggleNoteAtPlayheadCol(col) {
    if (!getProject()) return;
    const tSec = snapSec(B().getCurrentTime());
    const tMs = Math.round(tSec * 100000) / 100;
    const d = colToD(col);
    const arr = getNotes();
    const existIdx = arr.findIndex((n) => n.d === d && Math.abs(n.t - tMs) <= 22);
    B().pushUndo();
    if (existIdx >= 0) {
      const [rem] = arr.splice(existIdx, 1);
      ce.selected.delete(rem);
    } else {
      const nw = { t: tMs, d };
      arr.push(nw);
      ce.selected.clear();
      ce.selected.add(nw);
      B().ensureAudioCtx();
      if (B().state.audioCtx) B().playHitsound(B().state.audioCtx.currentTime, d < 4, false);
    }
    commitNotesChange(true);
  }

  function getTargetNotesForPattern() {
    pruneSelection();
    if (ce.selected.size > 0) {
      return {
        list: Array.from(ce.selected).sort((a, b) => a.t - b.t || a.d - b.d),
        label: `${ce.selected.size} notas seleccionadas`,
        isMeasure: false,
      };
    }
    // Current measure around playhead!
    const mLen = secPerBeat() * 4.0;
    const curM = Math.floor(B().getCurrentTime() / mLen);
    const t0Ms = curM * mLen * 1000.0 - 10;
    const t1Ms = (curM + 1) * mLen * 1000.0 - 10;
    const list = getNotes().filter((n) => n.t >= t0Ms && n.t < t1Ms);
    return { list, label: `Compás #${curM + 1}`, isMeasure: true, curM, mLen };
  }

  function applyPatternStamp(action) {
    if (!getProject()) return;
    const arr = getNotes();

    if (action === "copy_prev_measure") {
      const mLen = secPerBeat() * 4.0;
      const curM = Math.floor(B().getCurrentTime() / mLen);
      if (curM <= 0) { B().showToast("Estás en el compás #1; no hay compás anterior.", true); return; }
      const prevT0 = (curM - 1) * mLen * 1000.0 - 10;
      const prevT1 = curM * mLen * 1000.0 - 10;
      const shiftMs = mLen * 1000.0;
      const src = arr.filter((n) => n.t >= prevT0 && n.t < prevT1);
      if (!src.length) { B().showToast(`El compás #${curM} anterior no tiene notas.`, true); return; }
      B().pushUndo();
      for (const n of src) {
        const clone = { t: Math.round((n.t + shiftMs) * 100) / 100, d: n.d };
        if (n.l && n.l > 0) clone.l = n.l;
        arr.push(clone);
      }
      commitNotesChange(false);
      B().showToast(`📋 Copiadas ${src.length} notas del Compás #${curM} al #${curM + 1}.`);
      return;
    }

    const target = getTargetNotesForPattern();
    if (!target.list.length) {
      B().showToast(`No hay notas en ${target.label}. Selecciona notas o muévete a un compás con flechas.`, true);
      return;
    }

    B().pushUndo();
    const list = target.list;

    if (action === "clear") {
      const rmSet = new Set(list);
      setNotes(arr.filter((n) => !rmSet.has(n)));
      ce.selected.clear();
      B().markCustomDirty(true);
      B().updateDifficultyPills();
      updateInspectorUI();
      B().showToast(`🗑 Borradas ${list.length} notas en ${target.label}.`);
      return;
    }

    if (action === "quantize") {
      for (const n of list) {
        n.t = Math.round(snapSec(n.t / 1000.0) * 100000) / 100;
      }
      commitNotesChange(true);
      B().showToast(`📐 Cuantizadas ${list.length} notas a 1/${ce.snap || "Libre"} en ${target.label}.`);
      return;
    }

    if (action === "mirror") {
      for (const n of list) {
        const base = n.d < 4 ? 0 : 4;
        n.d = base + (3 - (n.d % 4));
      }
      commitNotesChange(true);
      B().showToast(`↔ Espejo aplicado en ${target.label}.`);
      return;
    }

    if (action === "swap") {
      for (const n of list) {
        n.d = n.d < 4 ? (n.d + 4) : (n.d - 4);
      }
      commitNotesChange(true);
      B().showToast(`⇄ Lado Rival ↔ BF intercambiado en ${target.label}.`);
      return;
    }

    if (action === "duet") {
      for (const n of list) {
        const oppD = n.d < 4 ? (4 + (3 - (n.d % 4))) : (3 - (n.d % 4));
        const clone = { t: n.t, d: oppD };
        if (n.l && n.l > 0) clone.l = n.l;
        arr.push(clone);
      }
      commitNotesChange(true);
      B().showToast(`👥 Dueto espejo duplicado en ${target.label}.`);
      return;
    }

    if (action === "chords") {
      const cmap = { 0: 3, 3: 0, 1: 2, 2: 1 };
      let added = 0;
      let lastT = -9999;
      for (const n of list) {
        if (n.l && n.l > 0) continue;
        if (n.t - lastT < 180) continue;
        const base = n.d < 4 ? 0 : 4;
        arr.push({ t: n.t, d: base + cmap[n.d % 4] });
        lastT = n.t;
        added++;
      }
      commitNotesChange(true);
      B().showToast(`✨ +${added} dobles notas agregadas en ${target.label}.`);
      return;
    }

    // Sequence patterns per side (stair_up, stair_down, wave, crossover, trill)
    const seqs = {
      stair_up:   [0, 1, 2, 3],
      stair_down: [3, 2, 1, 0],
      wave:       [0, 1, 2, 3, 2, 1],
      crossover:  [0, 2, 1, 3],
      trill:      [0, 2, 0, 2, 1, 3, 1, 3],
    };
    const seq = seqs[action];
    if (!seq) return;

    const bySide = [list.filter((n) => n.d < 4), list.filter((n) => n.d >= 4)];
    for (let s = 0; s < 2; s++) {
      const base = s === 0 ? 0 : 4;
      let k = 0;
      let prevT = -9999;
      for (const n of bySide[s]) {
        if (Math.abs(n.t - prevT) < 12) continue;
        n.d = base + seq[k % seq.length];
        k++;
        prevT = n.t;
      }
    }
    commitNotesChange(true);
    B().showToast(`✨ Patrón aplicado en ${target.label}.`);
  }

  function copyNotesFromDiff(srcDiff) {
    const p = getProject();
    if (!p || !p.chart || !p.chart.notes || !srcDiff) return;
    const curDiff = getDiff();
    if (srcDiff === curDiff) {
      B().showToast(`Ya estás editando ${curDiff.toUpperCase()}.`, true);
      return;
    }
    const srcArr = p.chart.notes[srcDiff] || [];
    if (!confirm(`¿Reemplazar las notas de ${curDiff.toUpperCase()} con una copia exacta de ${srcDiff.toUpperCase()} (${srcArr.length} notas)?`)) return;
    B().pushUndo();
    setNotes(JSON.parse(JSON.stringify(srcArr)));
    ce.selected.clear();
    commitNotesChange(false);
    B().showToast(`📋 Copiadas ${srcArr.length} notas de ${srcDiff.toUpperCase()} → ${curDiff.toUpperCase()}.`);
  }

  // =========================================================================
  // TOOLBAR, INSPECTOR & KEYBOARD SHORTCUT BINDINGS
  // =========================================================================
  function setTool(tool) {
    ce.tool = tool;
    document.querySelectorAll("#ceToolGroup button").forEach((b) => {
      b.classList.toggle("active", b.dataset.cetool === tool);
    });
  }

  function setSnap(val) {
    ce.snap = parseInt(val, 10) || 0;
    if ($("ceSnap")) $("ceSnap").value = String(ce.snap);
  }

  function bindEvents() {
    if ($("ceToolGroup")) {
      $("ceToolGroup").onclick = (e) => {
        const btn = e.target.closest("button");
        if (btn) setTool(btn.dataset.cetool);
      };
    }
    if ($("ceSnap")) $("ceSnap").onchange = (e) => setSnap(e.target.value);
    if ($("ceZoom")) {
      $("ceZoom").onchange = (e) => {
        const curT = B().getCurrentTime();
        ce.zoom = parseFloat(e.target.value) || 1.5;
        updateSpacerHeight();
        scrollToTime(curT, 0.30);
      };
    }
    if ($("ceWaveMode")) $("ceWaveMode").onchange = (e) => { ce.waveMode = e.target.value; };
    if ($("ceBtnMetronome")) {
      $("ceBtnMetronome").onclick = () => {
        ce.metronome = !ce.metronome;
        $("ceBtnMetronome").classList.toggle("active", ce.metronome);
      };
    }
    if ($("ceSelHitsound")) {
      $("ceSelHitsound").onchange = (e) => {
        B().state.hitsoundMode = e.target.value;
        if ($("selHitsound")) $("selHitsound").value = e.target.value;
      };
    }
    if ($("ceSelRate")) {
      $("ceSelRate").onchange = (e) => {
        const was = B().state.isPlaying;
        const t = B().getCurrentTime();
        B().state.playbackRate = parseFloat(e.target.value) || 1.0;
        if ($("selRate") && ["0.5", "0.75", "1", "1.25"].includes(e.target.value)) {
          $("selRate").value = e.target.value;
        }
        if (was) B().startAudio(t);
      };
    }
    if ($("ceBtnRec")) $("ceBtnRec").onclick = () => B().toggleLiveRec();
    if ($("ceBtnUndo")) $("ceBtnUndo").onclick = () => { B().undo(); updateInspectorUI(); };
    if ($("ceBtnRedo")) $("ceBtnRedo").onclick = () => { B().redo(); updateInspectorUI(); };
    if ($("ceBtnSave")) $("ceBtnSave").onclick = () => B().saveCustomNotes();
    if ($("ceSelCopyDiff")) {
      $("ceSelCopyDiff").onchange = (e) => {
        const val = e.target.value;
        e.target.value = "";
        if (val) copyNotesFromDiff(val);
      };
    }

    // Left Pattern Stamp buttons
    document.querySelectorAll("[data-cepat]").forEach((btn) => {
      btn.onclick = () => applyPatternStamp(btn.dataset.cepat);
    });

    // Right Transport buttons
    if ($("ceBtnPlay")) {
      $("ceBtnPlay").onclick = () => (B().state.isPlaying ? B().stopAudio() : B().startAudio());
    }
    if ($("ceBtnPrevMeasure")) {
      $("ceBtnPrevMeasure").onclick = () => {
        const mLen = secPerBeat() * 4.0;
        const curM = Math.max(0, Math.floor((B().getCurrentTime() - 0.05) / mLen));
        B().seekTo(curM * mLen);
        scrollToTime(curM * mLen, 0.28);
      };
    }
    if ($("ceBtnNextMeasure")) {
      $("ceBtnNextMeasure").onclick = () => {
        const mLen = secPerBeat() * 4.0;
        const nxtM = Math.floor(B().getCurrentTime() / mLen) + 1;
        B().seekTo(nxtM * mLen);
        scrollToTime(nxtM * mLen, 0.28);
      };
    }
    if ($("ceMixGroup")) {
      $("ceMixGroup").onclick = (e) => {
        const btn = e.target.closest("button");
        if (btn) B().setMixMode(btn.dataset.mix);
      };
    }

    // Precision Note Inspector bindings
    if ($("ceInspTime")) {
      $("ceInspTime").onchange = (e) => {
        if (ce.selected.size !== 1) return;
        const n = Array.from(ce.selected)[0];
        const v = Math.max(0, parseFloat(e.target.value) || 0);
        B().pushUndo();
        n.t = Math.round(v * 100) / 100;
        commitNotesChange(true);
      };
    }
    if ($("ceInspLen")) {
      $("ceInspLen").onchange = (e) => {
        if (ce.selected.size !== 1) return;
        const n = Array.from(ce.selected)[0];
        const v = Math.max(0, Math.min(6000, parseFloat(e.target.value) || 0));
        B().pushUndo();
        if (v < 80) delete n.l;
        else n.l = Math.round(v);
        commitNotesChange(true);
      };
    }
    if ($("ceInspLane")) {
      $("ceInspLane").onchange = (e) => {
        if (ce.selected.size !== 1) return;
        const n = Array.from(ce.selected)[0];
        const v = parseInt(e.target.value, 10);
        if (v >= 0 && v <= 7) {
          B().pushUndo();
          n.d = v;
          commitNotesChange(true);
        }
      };
    }
    if ($("ceBtnHoldMinus")) $("ceBtnHoldMinus").onclick = () => adjustSelectedHold(-1);
    if ($("ceBtnHoldPlus")) $("ceBtnHoldPlus").onclick = () => adjustSelectedHold(1);
    if ($("ceBtnHoldClear")) {
      $("ceBtnHoldClear").onclick = () => {
        if (!ce.selected.size) return;
        B().pushUndo();
        for (const n of ce.selected) delete n.l;
        commitNotesChange(true);
      };
    }
    if ($("ceBtnDeleteSel")) $("ceBtnDeleteSel").onclick = deleteSelectedNotes;
    if ($("ceBtnMultiHoldMinus")) $("ceBtnMultiHoldMinus").onclick = () => adjustSelectedHold(-1);
    if ($("ceBtnMultiHoldPlus")) $("ceBtnMultiHoldPlus").onclick = () => adjustSelectedHold(1);
    if ($("ceBtnMultiCopy")) $("ceBtnMultiCopy").onclick = () => copySelectedNotes(false);
    if ($("ceBtnMultiQuant")) $("ceBtnMultiQuant").onclick = () => applyPatternStamp("quantize");
    if ($("ceBtnMultiMirror")) $("ceBtnMultiMirror").onclick = () => applyPatternStamp("mirror");
    if ($("ceBtnMultiDel")) $("ceBtnMultiDel").onclick = deleteSelectedNotes;

    setupGridPointerEvents();
  }

  function handleKeyDown(e) {
    if (!getProject()) return false;
    const k = e.key.toLowerCase();

    // Clipboard & Select All
    if ((e.ctrlKey || e.metaKey) && k === "c") { e.preventDefault(); copySelectedNotes(false); return true; }
    if ((e.ctrlKey || e.metaKey) && k === "x") { e.preventDefault(); copySelectedNotes(true); return true; }
    if ((e.ctrlKey || e.metaKey) && k === "v") { e.preventDefault(); pasteNotesAtPlayhead(); return true; }
    if ((e.ctrlKey || e.metaKey) && k === "a") {
      e.preventDefault();
      ce.selected.clear();
      const hit = B().findSectionAt(B().getCurrentTime());
      const t0 = hit ? hit.sec.t0 * 1000 : 0;
      const t1 = hit ? hit.sec.t1 * 1000 : 1e9;
      getNotes().forEach((n) => { if (n.t >= t0 && n.t <= t1) ce.selected.add(n); });
      updateInspectorUI();
      B().showToast(`Seleccionadas ${ce.selected.size} notas de la sección actual.`);
      return true;
    }

    if (e.ctrlKey || e.metaKey || e.altKey) return false;

    // Sustain length Q / E (iconic FNF Chart Editor shortcuts!)
    if (k === "q" && ce.selected.size > 0) { e.preventDefault(); adjustSelectedHold(-1); return true; }
    if (k === "e" && ce.selected.size > 0) { e.preventDefault(); adjustSelectedHold(1); return true; }

    // Tools V / B / X
    if (k === "v") { e.preventDefault(); setTool("brush"); return true; }
    if (k === "b") { e.preventDefault(); setTool("select"); return true; }
    if (k === "x") { e.preventDefault(); setTool("erase"); return true; }

    // Cycle snap grid [ / ]
    if (e.key === "[" || e.key === "]") {
      e.preventDefault();
      const idx = SNAP_LIST.indexOf(ce.snap);
      const nxt = SNAP_LIST[(idx + (e.key === "]" ? 1 : -1) + SNAP_LIST.length) % SNAP_LIST.length];
      setSnap(nxt);
      B().showToast(`Cuadrícula: ${nxt ? `1/${nxt}` : "Libre"}`);
      return true;
    }

    // 1-8: Quick toggle/place note right at the playhead (Rival 1-4, BF 5-8)!
    if (["1", "2", "3", "4", "5", "6", "7", "8"].includes(e.key)) {
      e.preventDefault();
      toggleNoteAtPlayheadCol(parseInt(e.key, 10) - 1);
      return true;
    }

    // W / S or ArrowUp / ArrowDown: Step playhead up/down by 1 beat (Shift = 1 grid step!)
    if (k === "w" || e.code === "ArrowUp") {
      e.preventDefault();
      const delta = e.shiftKey ? stepSec() : secPerBeat();
      const nt = Math.max(0, B().getCurrentTime() - delta);
      B().seekTo(nt);
      scrollToTime(nt, 0.35);
      return true;
    }
    if (k === "s" || e.code === "ArrowDown") {
      e.preventDefault();
      const delta = e.shiftKey ? stepSec() : secPerBeat();
      const nt = Math.min(getProject().duration || 1, B().getCurrentTime() + delta);
      B().seekTo(nt);
      scrollToTime(nt, 0.35);
      return true;
    }

    // Delete / Backspace -> Delete selected notes!
    if ((e.key === "Delete" || e.key === "Backspace") && ce.selected.size > 0) {
      e.preventDefault();
      deleteSelectedNotes();
      return true;
    }

    // Mirror selected notes
    if (k === "m" && ce.selected.size > 0) {
      e.preventDefault();
      applyPatternStamp("mirror");
      return true;
    }

    return false;
  }

  function syncDiffBadge() {
    const badge = $("ceDiffBadge");
    if (!badge) return;
    const d = getDiff();
    badge.textContent = (B().DIFF_LABELS && B().DIFF_LABELS[d]) || d.toUpperCase();
    badge.className = `live-diff-pill diff-${d}`;
  }

  window.ChartEditorPro = {
    onOpen() {
      updateSpacerHeight();
      renderSectionsNav();
      syncDiffBadge();
      updateInspectorUI();
      if (getProject()) scrollToTime(B().getCurrentTime(), 0.30);
    },
    onProjectLoaded() {
      ce.selected.clear();
      ce.lastSecIdx = -1;
      updateSpacerHeight();
      renderSectionsNav();
      syncDiffBadge();
      updateInspectorUI();
    },
    onDifficultyChange() {
      ce.selected.clear();
      syncDiffBadge();
      updateInspectorUI();
    },
    tick(curSec) {
      checkMetronome(curSec);
      updateSectionHighlight(curSec);
      if (B().state.isPlaying) {
        const sc = $("ceGridScroll");
        if (sc) {
          const py = tToY(curSec);
          const targetTop = Math.max(0, py - sc.clientHeight * 0.32);
          sc.scrollTop = targetTop;
        }
      }
      renderVerticalGrid(curSec);
      renderMiniHighway(curSec);
    },
    handleKeyDown,
  };

  bindEvents();
})();
