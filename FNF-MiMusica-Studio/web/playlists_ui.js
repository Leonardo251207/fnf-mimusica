/**
 * FNF MiMusica Studio v7 — Spotify-Style Playlists Manager UI
 * Create, edit, reorder, and sync playlists directly to mods/MiMusica/data/playlists.json
 * so players can binge continuous song sessions inside Friday Night Funkin' v0.8.6!
 */
(() => {
  const $ = (id) => document.getElementById(id);
  const B = () => window.StudioBridge;

  const plState = {
    selectedId: null,
    draft: null, // mutable copy of currently edited playlist
    catalogQuery: "",
    dirty: false,
  };

  function getModSongs() {
    return (B() && B().state && B().state.modSongs) || [];
  }

  function getPlaylists() {
    return (B() && B().state && B().state.playlists) || [];
  }

  function songById(sid) {
    return getModSongs().find((s) => s.id === sid) || null;
  }

  function fmtDurTotal(sec) {
    const s = Math.max(0, Math.round(Number(sec) || 0));
    const h = Math.floor(s / 3600);
    const m = Math.floor((s % 3600) / 60);
    const r = s % 60;
    if (h > 0) return `${h}h ${m}m`;
    return `${m}:${r < 10 ? "0" : ""}${r}`;
  }

  function updateNavCount() {
    const badge = $("plNavCount");
    if (badge) badge.textContent = String(getPlaylists().length);
  }

  function applyHeroTint(hex) {
    const hero = $("plHeroBanner");
    const cov = $("plHeroCover");
    if (!hero || !cov) return;
    const c = /^#[0-9a-fA-F]{6}$/.test(hex || "") ? hex : "#1db954";
    cov.style.background = c;
    hero.style.background = `linear-gradient(135deg, ${c}3d 0%, rgba(15, 23, 42, 0.90) 68%)`;
  }

  function renderPlaylistSidebar() {
    const box = $("plList");
    if (!box) return;
    const list = getPlaylists();
    updateNavCount();

    if (!list.length) {
      box.innerHTML = `<div class="empty-hint">Todavía no tienes playlists guardadas. Pulsa <strong>+ Nueva</strong> o usa los botones rápidos de arriba.</div>`;
      return;
    }

    const esc = B().escapeHtml;
    box.innerHTML = "";
    list.forEach((pl) => {
      const card = document.createElement("div");
      card.className = "pl-card" + (plState.selectedId === pl.id ? " active" : "");
      const cnt = (pl.songs || []).length;
      const dur = fmtDurTotal(pl.totalDuration || 0);
      const diffLbl = (pl.difficulty || "hard").toUpperCase();
      card.innerHTML = `
        <div class="pl-swatch" style="background:${esc(pl.color || "#1db954")}">♫</div>
        <div class="pl-card-info">
          <div class="pl-card-name" title="${esc(pl.name)}">${esc(pl.name)}</div>
          <div class="pl-card-meta">
            <span>${cnt} canc.</span>
            <span>·</span>
            <span>${dur}</span>
            <span class="tag-mini">${esc(diffLbl)}</span>
          </div>
        </div>
      `;
      card.onclick = () => selectPlaylist(pl.id);
      box.appendChild(card);
    });
  }

  function selectPlaylist(pid) {
    const found = getPlaylists().find((p) => p.id === pid);
    if (!found) {
      plState.selectedId = null;
      plState.draft = null;
      renderDetail();
      renderPlaylistSidebar();
      return;
    }
    plState.selectedId = found.id;
    plState.draft = {
      id: found.id,
      name: found.name || "Nueva Playlist",
      description: found.description || "",
      color: found.color || "#1db954",
      difficulty: found.difficulty || "hard",
      shuffle: Boolean(found.shuffle),
      loop: Boolean(found.loop),
      songs: Array.isArray(found.songs) ? found.songs.slice() : [],
    };
    plState.dirty = false;
    renderPlaylistSidebar();
    renderDetail();
  }

  function startNewPlaylist(preset = null) {
    const songs = getModSongs();
    let name = "Nueva Playlist";
    let desc = "";
    let color = "#1db954";
    let songIds = [];

    if (preset === "all") {
      name = "Todas mis canciones";
      desc = "Sesión completa con toda tu biblioteca de MiMusica";
      color = "#a855f7";
      songIds = songs.map((s) => s.id);
    } else if (preset === "rap") {
      name = "Batallas Rap 1v1";
      desc = "Duelos épicos 1 vs 1 uno tras otro";
      color = "#ff2e93";
      songIds = songs
        .filter((s) => /\bvs\.?\b|versus|batalla|combate/i.test(s.title || s.id))
        .map((s) => s.id);
      if (!songIds.length) songIds = songs.slice(0, 5).map((s) => s.id);
    }

    plState.selectedId = null;
    plState.draft = {
      id: "",
      name,
      description: desc,
      color,
      difficulty: "hard",
      shuffle: false,
      loop: false,
      songs: songIds,
    };
    plState.dirty = true;
    renderPlaylistSidebar();
    renderDetail();
    if ($("plInpName")) $("plInpName").focus();
    if (preset) saveCurrentPlaylist();
  }

  function renderDetail() {
    const empty = $("plEmptyDetail");
    const shell = $("plDetailShell");
    if (!empty || !shell) return;

    const d = plState.draft;
    if (!d) {
      empty.classList.remove("hidden");
      shell.classList.add("hidden");
      return;
    }
    empty.classList.add("hidden");
    shell.classList.remove("hidden");

    $("plInpName").value = d.name || "";
    $("plInpDesc").value = d.description || "";
    $("plInpColor").value = d.color || "#1db954";
    $("plSelDiff").value = d.difficulty || "hard";
    $("plChkShuffle").checked = Boolean(d.shuffle);
    $("plChkLoop").checked = Boolean(d.loop);
    $("btnDeletePlaylist").classList.toggle("hidden", !d.id);
    applyHeroTint(d.color);

    renderQueueList();
    renderCatalogList();
  }

  function renderQueueList() {
    const box = $("plQueueList");
    const meta = $("plMetaStats");
    if (!box || !plState.draft) return;
    const esc = B().escapeHtml;
    const ids = plState.draft.songs || [];

    let totalSec = 0;
    ids.forEach((sid) => {
      const s = songById(sid);
      if (s && s.duration) totalSec += Number(s.duration) || 0;
    });
    if (meta) {
      meta.textContent = `${ids.length} ${ids.length === 1 ? "canción" : "canciones"} · ${fmtDurTotal(totalSec)}`;
    }

    if (!ids.length) {
      box.innerHTML = `<div class="empty-hint">Esta playlist está vacía. Haz clic en <strong>+ Agregar</strong> en el catálogo de la derecha para armar tu sesión.</div>`;
      return;
    }

    box.innerHTML = "";
    ids.forEach((sid, idx) => {
      const s = songById(sid);
      const title = s ? s.title : sid;
      const artist = s ? (s.artist || "Mi Música") : "";
      const dur = s && s.duration ? B().fmtShort(s.duration) : "--:--";
      const row = document.createElement("div");
      row.className = "pl-track-row";
      row.innerHTML = `
        <span class="pl-track-num">${String(idx + 1).padStart(2, "0")}</span>
        <img class="pl-track-thumb" src="/api/projects/${encodeURIComponent(sid)}/banner" alt="" onerror="this.style.visibility='hidden'" />
        <div class="pl-track-meta">
          <div class="pl-track-title" title="${esc(title)}">${esc(title)}</div>
          <div class="pl-track-sub">${esc(artist)} · ${dur}</div>
        </div>
        <div class="pl-track-btns">
          <button class="btn-mini" data-act="up" ${idx === 0 ? "disabled" : ""} title="Subir en la cola">↑</button>
          <button class="btn-mini" data-act="down" ${idx === ids.length - 1 ? "disabled" : ""} title="Bajar en la cola">↓</button>
          <button class="btn-mini btn-danger" data-act="rm" title="Quitar de la playlist">✕</button>
        </div>
      `;
      row.querySelector('[data-act="up"]').onclick = () => {
        if (idx <= 0) return;
        const [m] = ids.splice(idx, 1);
        ids.splice(idx - 1, 0, m);
        plState.dirty = true;
        renderQueueList();
        renderCatalogList();
      };
      row.querySelector('[data-act="down"]').onclick = () => {
        if (idx >= ids.length - 1) return;
        const [m] = ids.splice(idx, 1);
        ids.splice(idx + 1, 0, m);
        plState.dirty = true;
        renderQueueList();
        renderCatalogList();
      };
      row.querySelector('[data-act="rm"]').onclick = () => {
        ids.splice(idx, 1);
        plState.dirty = true;
        renderQueueList();
        renderCatalogList();
      };
      box.appendChild(row);
    });
  }

  function renderCatalogList() {
    const box = $("plCatalogList");
    if (!box || !plState.draft) return;
    const esc = B().escapeHtml;
    const q = (plState.catalogQuery || "").trim().toLowerCase();
    const songs = getModSongs().filter((s) =>
      !q || (s.title || "").toLowerCase().includes(q) || (s.artist || "").toLowerCase().includes(q)
    );
    const inQueueCounts = new Map();
    (plState.draft.songs || []).forEach((id) => inQueueCounts.set(id, (inQueueCounts.get(id) || 0) + 1));

    if (!songs.length) {
      box.innerHTML = `<div class="empty-hint">${q ? "Sin coincidencias en el mod." : "No hay canciones instaladas en el mod todavía."}</div>`;
      return;
    }

    box.innerHTML = "";
    songs.forEach((s) => {
      const cnt = inQueueCounts.get(s.id) || 0;
      const row = document.createElement("div");
      row.className = "pl-track-row";
      row.innerHTML = `
        <img class="pl-track-thumb" src="/api/projects/${encodeURIComponent(s.id)}/banner" alt="" onerror="this.style.visibility='hidden'" />
        <div class="pl-track-meta">
          <div class="pl-track-title" title="${esc(s.title)}">${esc(s.title)}</div>
          <div class="pl-track-sub">${Math.round(s.bpm || 120)} BPM · ${B().fmtShort(s.duration || 0)}${cnt > 0 ? ` · ✓ En cola (${cnt})` : ""}</div>
        </div>
        <button class="btn-mini ${cnt > 0 ? "" : "btn-primary"}" title="Agregar al final de esta playlist">${cnt > 0 ? "+ Otra vez" : "+ Agregar"}</button>
      `;
      row.querySelector("button").onclick = () => {
        plState.draft.songs.push(s.id);
        plState.dirty = true;
        renderQueueList();
        renderCatalogList();
      };
      box.appendChild(row);
    });
  }

  async function saveCurrentPlaylist() {
    const d = plState.draft;
    if (!d) return;
    d.name = ($("plInpName").value || "").trim() || "Nueva Playlist";
    d.description = ($("plInpDesc").value || "").trim();
    d.color = $("plInpColor").value || "#1db954";
    d.difficulty = $("plSelDiff").value || "hard";
    d.shuffle = Boolean($("plChkShuffle").checked);
    d.loop = Boolean($("plChkLoop").checked);

    const btn = $("btnSavePlaylist");
    if (btn) btn.disabled = true;
    try {
      const res = await fetch("/api/playlists", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(d),
      });
      const data = await res.json();
      if (!data.ok) throw new Error(data.error || "Error guardando playlist");
      B().state.playlists = data.playlists || [];
      plState.selectedId = data.playlist.id;
      plState.draft = {
        ...data.playlist,
        songs: (data.playlist.songs || []).slice(),
      };
      plState.dirty = false;
      renderPlaylistSidebar();
      renderDetail();
      B().showToast(`Playlist "${data.playlist.name}" guardada en FNF (${(data.playlist.songs || []).length} canciones). Pulsa [P] en Freeplay.`);
    } catch (err) {
      B().showToast(err.message, true);
    } finally {
      if (btn) btn.disabled = false;
    }
  }

  async function deleteCurrentPlaylist() {
    const d = plState.draft;
    if (!d || !d.id) return;
    if (!confirm(`¿Eliminar la playlist "${d.name}"? (Tus canciones del mod NO se borran.)`)) return;
    try {
      const res = await fetch(`/api/playlists/${encodeURIComponent(d.id)}`, { method: "DELETE" });
      const data = await res.json();
      if (!data.ok) throw new Error(data.error || "Error eliminando playlist");
      B().state.playlists = data.playlists || [];
      const next = B().state.playlists[0];
      if (next) selectPlaylist(next.id);
      else {
        plState.selectedId = null;
        plState.draft = null;
        renderPlaylistSidebar();
        renderDetail();
      }
      B().showToast("Playlist eliminada.");
    } catch (err) {
      B().showToast(err.message, true);
    }
  }

  function bindEvents() {
    if ($("btnNewPlaylist")) $("btnNewPlaylist").onclick = () => startNewPlaylist(null);
    if ($("btnEmptyCreatePl")) $("btnEmptyCreatePl").onclick = () => startNewPlaylist(null);
    if ($("btnPlPresetAll")) $("btnPlPresetAll").onclick = () => startNewPlaylist("all");
    if ($("btnPlPresetRap")) $("btnPlPresetRap").onclick = () => startNewPlaylist("rap");
    if ($("btnSavePlaylist")) $("btnSavePlaylist").onclick = saveCurrentPlaylist;
    if ($("btnDeletePlaylist")) $("btnDeletePlaylist").onclick = deleteCurrentPlaylist;
    if ($("btnClearPlQueue")) {
      $("btnClearPlQueue").onclick = () => {
        if (!plState.draft) return;
        plState.draft.songs = [];
        plState.dirty = true;
        renderQueueList();
        renderCatalogList();
      };
    }
    if ($("plInpColor")) {
      $("plInpColor").oninput = (e) => {
        if (plState.draft) plState.draft.color = e.target.value;
        applyHeroTint(e.target.value);
      };
    }
    if ($("plCatalogSearch")) {
      $("plCatalogSearch").oninput = (e) => {
        plState.catalogQuery = e.target.value || "";
        renderCatalogList();
      };
    }
  }

  window.PlaylistsUI = {
    onDataUpdated() {
      renderPlaylistSidebar();
      if (plState.selectedId && !getPlaylists().some((p) => p.id === plState.selectedId)) {
        plState.selectedId = null;
        plState.draft = null;
      }
      if (!plState.draft && getPlaylists().length > 0) {
        selectPlaylist(getPlaylists()[0].id);
      } else {
        renderDetail();
      }
    },
    onOpen() {
      renderPlaylistSidebar();
      if (!plState.draft && getPlaylists().length > 0) {
        selectPlaylist(getPlaylists()[0].id);
      } else {
        renderDetail();
      }
    },
  };

  bindEvents();
})();
