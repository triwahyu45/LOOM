(() => {
  "use strict";

  const MODE_LABELS = {
    ref: "Original / Ref",
    layers: "Tier-2 Layers (Vector/SVG)",
    mvs: "Motion Vectors (H.264)",
    residual: "Residual ×16 (signed)",
    exact: "Full Exact",
    diff: "Diff Heatmap (abs err)",
    wire: "Wireframe (IDs / z / holes)",
  };

  const MODE_ORDER = ["ref", "layers", "mvs", "residual", "exact", "diff", "wire"];

  const state = {
    manifest: null,
    shots: [],
    ordinals: [],
    idx: 0,
    mode: "layers",
    compareMode: "ref",
    wipeEnabled: false,
    wipePos: 0.5,
    vectorOverlay: false,
    showFlowNote: false,
    playing: false,
    speed: 1,
    fps: 24,
    timer: null,
    hiddenLayers: new Set(),
    soloLayer: null,
    currentShotId: null,
    currentLayers: null,
    zoom: 1,
    panX: 0,
    panY: 0,
    dragging: false,
    dragStartX: 0,
    dragStartY: 0,
    primaryImg: null,
    secondaryImg: null,
    primaryStatus: "",
    secondaryStatus: "",
  };

  // Bounded client-side LRU image cache
  const imgCache = new Map();
  const IMG_CACHE_MAX = 48;

  const ctrl = {
    primary: null,
    secondary: null,
    metrics: null,
  };

  const el = {
    packMeta: document.getElementById("packMeta"),
    exactBadge: document.getElementById("exactBadge"),
    refBadge: document.getElementById("refBadge"),
    modeBar: document.getElementById("modeBar"),
    stage: document.getElementById("stage"),
    canvas: document.getElementById("mainCanvas"),
    wipeHandle: document.getElementById("wipeHandle"),
    stageBadgeL: document.getElementById("stageBadgeL"),
    stageBadgeR: document.getElementById("stageBadgeR"),
    stageNotice: document.getElementById("stageNotice"),
    legendContent: document.getElementById("legendContent"),
    vectorOverlayToggle: document.getElementById("vectorOverlayToggle"),
    flowToggleWrap: document.getElementById("flowToggleWrap"),
    flowToggle: document.getElementById("flowToggle"),
    resetZoomBtn: document.getElementById("resetZoomBtn"),
    prevShotBtn: document.getElementById("prevShotBtn"),
    prevFrameBtn: document.getElementById("prevFrameBtn"),
    playBtn: document.getElementById("playBtn"),
    nextFrameBtn: document.getElementById("nextFrameBtn"),
    nextShotBtn: document.getElementById("nextShotBtn"),
    frameReadout: document.getElementById("frameReadout"),
    speedSelect: document.getElementById("speedSelect"),
    scrubber: document.getElementById("scrubber"),
    wipeToggle: document.getElementById("wipeToggle"),
    compareModeSelect: document.getElementById("compareModeSelect"),
    wipeSlider: document.getElementById("wipeSlider"),
    mOrd: document.getElementById("mOrd"),
    mPts: document.getElementById("mPts"),
    mType: document.getElementById("mType"),
    mShot: document.getElementById("mShot"),
    mPsnr: document.getElementById("mPsnr"),
    mSsim: document.getElementById("mSsim"),
    mMaxErr: document.getElementById("mMaxErr"),
    mRShare: document.getElementById("mRShare"),
    storageNote: document.getElementById("storageNote"),
    shotsList: document.getElementById("shotsList"),
    layersList: document.getElementById("layersList"),
    resetLayersBtn: document.getElementById("resetLayersBtn"),
  };

  const ctx2d = el.canvas.getContext("2d");

  function parseFps(raw) {
    if (typeof raw === "number" && Number.isFinite(raw) && raw > 0) return raw;
    if (typeof raw === "string") {
      if (raw.includes("/")) {
        const [a, b] = raw.split("/").map(Number);
        if (Number.isFinite(a) && Number.isFinite(b) && b > 0) return a / b;
      }
      const n = Number(raw);
      if (Number.isFinite(n) && n > 0) return n;
    }
    return 24;
  }

  function formatBytes(bytes) {
    if (!Number.isFinite(bytes) || bytes <= 0) return "0 B";
    if (bytes < 1024) return `${bytes} B`;
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KiB`;
    return `${(bytes / (1024 * 1024)).toFixed(2)} MiB`;
  }

  function currentOrdinal() {
    return state.ordinals[state.idx] ?? 0;
  }

  function shotForOrdinal(ord) {
    for (const s of state.shots) {
      if (ord >= s.start && ord < s.end) return s;
    }
    return state.shots[0] || null;
  }

  function cacheGet(key) {
    if (!imgCache.has(key)) return null;
    const val = imgCache.get(key);
    imgCache.delete(key);
    imgCache.set(key, val);
    return val;
  }

  function cacheSet(key, val) {
    if (imgCache.has(key)) imgCache.delete(key);
    imgCache.set(key, val);
    while (imgCache.size > IMG_CACHE_MAX) {
      const oldest = imgCache.keys().next().value;
      imgCache.delete(oldest);
    }
  }

  function buildFrameUrl(ord, mode) {
    const params = new URLSearchParams({ mode });
    if (mode === "layers" || mode === "wire" || mode === "diff") {
      if (state.soloLayer) params.set("solo", state.soloLayer);
      else if (state.hiddenLayers.size > 0) {
        params.set("hidden", Array.from(state.hiddenLayers).sort().join(","));
      }
    }
    return `/api/frame/${ord}?${params.toString()}`;
  }

  function abortSlot(slot) {
    if (ctrl[slot]) {
      ctrl[slot].abort();
      ctrl[slot] = null;
    }
  }

  async function fetchFrameImage(url, slot) {
    const hit = cacheGet(url);
    if (hit) return { img: hit, notice: "" };

    abortSlot(slot);
    const ac = new AbortController();
    ctrl[slot] = ac;

    try {
      const res = await fetch(url, { signal: ac.signal });
      if (!res.ok) {
        let reason = `HTTP ${res.status}`;
        try {
          const err = await res.json();
          reason = err.reason || err.error || reason;
        } catch (_) {}
        return { img: null, notice: reason };
      }
      const blob = await res.blob();
      const bmp = await createImageBitmap(blob);
      cacheSet(url, bmp);
      return { img: bmp, notice: "" };
    } catch (err) {
      if (err && err.name === "AbortError") return null;
      return { img: null, notice: "Fetch error" };
    } finally {
      if (ctrl[slot] === ac) ctrl[slot] = null;
    }
  }

  function updateLegend() {
    el.flowToggleWrap.hidden = state.mode !== "mvs";
    if (state.mode === "mvs") {
      const flowNote = state.showFlowNote
        ? `<span class="legend-swatch"><span class="swatch-dot" style="background:#a78bfa"></span>Est. flow (toggle only; real H.264 MVs shown)</span>`
        : "";
      el.legendContent.innerHTML =
        `<span class="legend-swatch"><span class="swatch-dot" style="background:#48dbfb"></span>Past ref (source &lt; 0)</span>` +
        `<span class="legend-swatch"><span class="swatch-dot" style="background:#ffbe40"></span>Future ref (source &gt; 0)</span>` +
        `<span class="legend-swatch">Intra / missing = unavailable (not zero)</span>` +
        flowNote;
    } else if (state.mode === "residual") {
      el.legendContent.innerHTML =
        `<span class="legend-swatch">Signed X′ − B (×16):</span>` +
        `<span class="legend-swatch">-8 <span class="legend-grad" style="background:linear-gradient(90deg,#000,#808080,#fff)"></span> +8 (neutral gray = 0)</span>`;
    } else if (state.mode === "diff") {
      el.legendContent.innerHTML =
        `<span class="legend-swatch">Abs native Y error:</span>` +
        `<span class="legend-swatch">0 <span class="legend-grad" style="background:linear-gradient(90deg,#000,#420a68,#bc3754,#f98e09,#fcffa4)"></span> 64+</span>`;
    } else if (state.mode === "wire") {
      el.legendContent.innerHTML =
        `<span class="legend-swatch"><span class="swatch-dot" style="background:#6eb2ff"></span>Layer bbox</span>` +
        `<span class="legend-swatch"><span class="swatch-dot" style="background:#40f0aa"></span>Compound hole path</span>`;
    } else {
      el.legendContent.innerHTML =
        `<span class="legend-hint">Scroll/pinch to zoom · Drag to pan · Space Play · ←/→ Step · 1–7 Modes</span>`;
    }
  }

  function updateStageBadges() {
    let leftText = MODE_LABELS[state.mode] || state.mode;
    if (state.mode === "exact") {
      leftText = state.manifest?.exact_verified ? "Full Exact · CPU VERIFIED" : "Full Exact · UNVERIFIED";
    } else if (state.mode === "layers" && state.vectorOverlay) {
      leftText += " · SVG Overlay";
    }
    el.stageBadgeL.textContent = leftText;

    if (state.wipeEnabled) {
      let rightText = MODE_LABELS[state.compareMode] || state.compareMode;
      if (state.compareMode === "exact" && state.manifest?.exact_verified) {
        rightText = "Full Exact · CPU VERIFIED";
      }
      el.stageBadgeR.textContent = rightText;
      el.stageBadgeR.hidden = false;
      el.wipeHandle.hidden = false;
      el.wipeHandle.style.left = `${(state.wipePos * 100).toFixed(2)}%`;
    } else {
      el.stageBadgeR.hidden = true;
      el.wipeHandle.hidden = true;
    }

    const notice = state.primaryStatus || (state.wipeEnabled ? state.secondaryStatus : "");
    el.stageNotice.textContent = notice;
    el.stageNotice.hidden = !notice;
  }

  function drawVectorOverlayOnCanvas(w, h) {
    if (!state.vectorOverlay || !state.currentLayers || !state.manifest) return;
    const nodes = state.currentLayers.nodes || [];
    const palette = state.currentLayers.palette || {};
    const sx = w / (state.manifest.width || w);
    const sy = h / (state.manifest.height || h);

    ctx2d.save();
    ctx2d.scale(sx, sy);
    for (const node of nodes) {
      if (state.soloLayer && node.id !== state.soloLayer) continue;
      if (state.hiddenLayers.has(node.id)) continue;
      const ds = node.paths_d || (node.d ? [node.d] : []);
      if (!ds.length) continue;
      try {
        for (const d of ds) {
          const p = new Path2D(d);
          const stroke = palette[node.fillRole] || "#58a6ff";
          ctx2d.lineWidth = Math.max(1, 1.5 / sx);
          ctx2d.strokeStyle = stroke;
          ctx2d.stroke(p);
        }
      } catch (_) {}
    }
    ctx2d.restore();
  }

  function drawCanvas() {
    const cw = el.canvas.width;
    const ch = el.canvas.height;
    ctx2d.save();
    ctx2d.setTransform(1, 0, 0, 1, 0, 0);
    ctx2d.fillStyle = "#06080c";
    ctx2d.fillRect(0, 0, cw, ch);

    ctx2d.translate(cw / 2 + state.panX, ch / 2 + state.panY);
    ctx2d.scale(state.zoom, state.zoom);
    ctx2d.translate(-cw / 2, -ch / 2);

    if (state.wipeEnabled && state.secondaryImg) {
      const splitX = cw * state.wipePos;
      // Right side: secondary
      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.rect(splitX, 0, cw - splitX, ch);
      ctx2d.clip();
      ctx2d.drawImage(state.secondaryImg, 0, 0, cw, ch);
      ctx2d.restore();

      // Left side: primary
      ctx2d.save();
      ctx2d.beginPath();
      ctx2d.rect(0, 0, splitX, ch);
      ctx2d.clip();
      if (state.primaryImg) {
        ctx2d.drawImage(state.primaryImg, 0, 0, cw, ch);
        if (state.mode === "layers" && state.vectorOverlay) drawVectorOverlayOnCanvas(cw, ch);
      }
      ctx2d.restore();
    } else if (state.primaryImg) {
      ctx2d.drawImage(state.primaryImg, 0, 0, cw, ch);
      if (state.mode === "layers" && state.vectorOverlay) drawVectorOverlayOnCanvas(cw, ch);
    }

    ctx2d.restore();
    el.resetZoomBtn.textContent = `${Math.round(state.zoom * 100)}%`;
    updateStageBadges();
  }

  function resizeCanvasToStage() {
    const rect = el.stage.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.round(rect.width * dpr));
    const h = Math.max(1, Math.round(rect.height * dpr));
    if (el.canvas.width !== w || el.canvas.height !== h) {
      el.canvas.width = w;
      el.canvas.height = h;
      drawCanvas();
    }
  }

  function syncModeButtons() {
    const modesInfo = state.manifest?.modes || {};
    for (const btn of el.modeBar.querySelectorAll(".mode-btn")) {
      const m = btn.dataset.mode;
      const info = modesInfo[m];
      const enabled = info ? Boolean(info.enabled) : true;
      btn.disabled = !enabled;
      btn.classList.toggle("active", state.mode === m);
      if (!enabled && info?.reason) btn.title = `${MODE_LABELS[m]} — ${info.reason}`;
      else btn.title = MODE_LABELS[m] || m;
    }
    for (const opt of el.compareModeSelect.options) {
      const info = modesInfo[opt.value];
      opt.disabled = info ? !info.enabled : false;
    }
    if (el.compareModeSelect.selectedOptions[0]?.disabled) {
      el.compareModeSelect.value = "layers";
      state.compareMode = "layers";
    }
  }

  function setMode(mode) {
    const info = state.manifest?.modes?.[mode];
    if (info && !info.enabled) return;
    state.mode = mode;
    syncModeButtons();
    updateLegend();
    refreshFrame();
  }

  function renderShots() {
    el.shotsList.innerHTML = "";
    for (const s of state.shots) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "shot-chip" + (s.id === state.currentShotId ? " active" : "");
      btn.textContent = `S${s.id} (${s.start}–${Math.max(s.start, s.end - 1)})`;
      btn.onclick = () => jumpToOrdinal(s.start);
      el.shotsList.appendChild(btn);
    }
  }

  function renderLayers() {
    const data = state.currentLayers;
    el.layersList.innerHTML = "";
    if (!data || !data.nodes || data.nodes.length === 0) {
      el.layersList.innerHTML = `<div class="empty-hint">No layers for this shot.</div>`;
      return;
    }
    const palette = data.palette || {};
    const nodes = [...data.nodes].sort((a, b) => (b.z ?? 0) - (a.z ?? 0));
    for (const node of nodes) {
      const nid = String(node.id || "");
      const row = document.createElement("div");
      row.className = "layer-row";

      const chk = document.createElement("input");
      chk.type = "checkbox";
      chk.checked = !state.hiddenLayers.has(nid);
      chk.title = "Toggle layer visibility";
      chk.onchange = () => {
        if (chk.checked) state.hiddenLayers.delete(nid);
        else state.hiddenLayers.add(nid);
        state.soloLayer = null;
        renderLayers();
        refreshFrame();
      };

      const swatch = document.createElement("span");
      swatch.className = "layer-swatch";
      swatch.style.background = palette[node.fillRole] || node.fill || "#64748b";

      const info = document.createElement("div");
      info.className = "layer-info";
      const holeTag = (node.subpath_count || 1) > 1 ? " · hole" : "";
      const conf = Number.isFinite(node.confidence) ? `${Math.round(node.confidence * 100)}%` : "—";
      info.innerHTML =
        `<div class="layer-id">${nid}</div>` +
        `<div class="layer-sub">z=${node.z ?? 0} · ${node.role || "shape"} · ${conf}${holeTag}</div>`;

      const solo = document.createElement("button");
      solo.type = "button";
      solo.className = "solo-btn" + (state.soloLayer === nid ? " active" : "");
      solo.textContent = "S";
      solo.title = "Solo this layer";
      solo.onclick = () => {
        state.soloLayer = state.soloLayer === nid ? null : nid;
        renderLayers();
        refreshFrame();
      };

      row.append(chk, swatch, info, solo);
      el.layersList.appendChild(row);
    }
  }

  async function ensureShotLayers(shotId) {
    if (!shotId || shotId === state.currentShotId) return;
    state.currentShotId = shotId;
    state.hiddenLayers.clear();
    state.soloLayer = null;
    renderShots();
    try {
      const res = await fetch(`/api/layers/${encodeURIComponent(shotId)}?with_paths=1`);
      if (!res.ok) {
        state.currentLayers = null;
      } else {
        state.currentLayers = await res.json();
      }
    } catch (_) {
      state.currentLayers = null;
    }
    renderLayers();
    if (state.vectorOverlay) drawCanvas();
  }

  async function fetchMetrics(ord) {
    abortSlot("metrics");
    const ac = new AbortController();
    ctrl.metrics = ac;
    try {
      const res = await fetch(`/api/metrics/${ord}`, { signal: ac.signal });
      if (!res.ok) return;
      const m = await res.json();
      el.mOrd.textContent = String(m.ordinal);
      el.mPts.textContent = m.pts || "—";
      el.mType.textContent = `${m.frame_type || "?"}${m.key_frame ? " (K)" : ""}`;
      el.mShot.textContent = m.shot_id ? `S${m.shot_id}` : "—";

      const stats = state.mode === "exact" && m.exact ? m.exact : m.tier2;
      if (stats) {
        el.mPsnr.textContent = stats.psnr_inf ? "∞ (exact)" : stats.psnr != null ? String(stats.psnr) : "—";
        el.mSsim.textContent = stats.ssim != null ? stats.ssim.toFixed(4) : "—";
        el.mMaxErr.textContent = stats.max_err != null ? String(stats.max_err) : "—";
      } else {
        el.mPsnr.textContent = "—";
        el.mSsim.textContent = "—";
        el.mMaxErr.textContent = "—";
      }
      const st = m.storage || {};
      const share = typeof st.r_share === "number" ? `${(st.r_share * 100).toFixed(1)}%` : "—";
      el.mRShare.textContent = share;
      el.storageNote.textContent = `M=${formatBytes(st.m_bytes || 0)} · R=${formatBytes(st.r_bytes || 0)} · R/(M+R) is storage share, not % explained.`;
    } catch (_) {
    } finally {
      if (ctrl.metrics === ac) ctrl.metrics = null;
    }
  }

  async function refreshFrame() {
    if (!state.ordinals.length) return;
    const ord = currentOrdinal();
    el.scrubber.value = String(state.idx);
    el.frameReadout.textContent = `f${ord} · ${state.idx + 1}/${state.ordinals.length}`;

    const shot = shotForOrdinal(ord);
    if (shot) ensureShotLayers(shot.id);

    const pUrl = buildFrameUrl(ord, state.mode);
    const pPromise = fetchFrameImage(pUrl, "primary");
    const sPromise = state.wipeEnabled
      ? fetchFrameImage(buildFrameUrl(ord, state.compareMode), "secondary")
      : Promise.resolve({ img: null, notice: "" });

    const [pRes, sRes] = await Promise.all([pPromise, sPromise]);
    if (pRes) {
      state.primaryImg = pRes.img;
      state.primaryStatus = pRes.notice;
    }
    if (sRes) {
      state.secondaryImg = sRes.img;
      state.secondaryStatus = sRes.notice;
    }
    drawCanvas();
    fetchMetrics(ord);
  }

  function jumpToOrdinal(targetOrd) {
    if (!state.ordinals.length) return;
    let best = 0;
    let bestDist = Infinity;
    for (let i = 0; i < state.ordinals.length; i++) {
      const d = Math.abs(state.ordinals[i] - targetOrd);
      if (d < bestDist) {
        bestDist = d;
        best = i;
      }
    }
    state.idx = best;
    refreshFrame();
  }

  function stepShot(dir) {
    if (!state.shots.length) return;
    const ord = currentOrdinal();
    const curIdx = state.shots.findIndex((s) => ord >= s.start && ord < s.end);
    const nextIdx = curIdx < 0 ? 0 : Math.max(0, Math.min(state.shots.length - 1, curIdx + dir));
    jumpToOrdinal(state.shots[nextIdx].start);
  }

  function togglePlay() {
    state.playing = !state.playing;
    el.playBtn.textContent = state.playing ? "Pause" : "Play";
    if (state.timer) {
      clearInterval(state.timer);
      state.timer = null;
    }
    if (state.playing && state.ordinals.length > 1) {
      const ms = Math.max(16, Math.round(1000 / (state.fps * state.speed)));
      state.timer = setInterval(() => {
        state.idx = (state.idx + 1) % state.ordinals.length;
        refreshFrame();
      }, ms);
    }
  }

  function bindEvents() {
    for (const btn of el.modeBar.querySelectorAll(".mode-btn")) {
      btn.addEventListener("click", () => setMode(btn.dataset.mode));
    }
    el.scrubber.addEventListener("input", () => {
      state.idx = Number(el.scrubber.value);
      refreshFrame();
    });
    el.prevFrameBtn.addEventListener("click", () => {
      state.idx = Math.max(0, state.idx - 1);
      refreshFrame();
    });
    el.nextFrameBtn.addEventListener("click", () => {
      state.idx = Math.min(state.ordinals.length - 1, state.idx + 1);
      refreshFrame();
    });
    el.prevShotBtn.addEventListener("click", () => stepShot(-1));
    el.nextShotBtn.addEventListener("click", () => stepShot(1));
    el.playBtn.addEventListener("click", togglePlay);
    el.speedSelect.addEventListener("change", () => {
      state.speed = Number(el.speedSelect.value) || 1;
      if (state.playing) {
        togglePlay();
        togglePlay();
      }
    });
    el.wipeToggle.addEventListener("change", () => {
      state.wipeEnabled = el.wipeToggle.checked;
      el.wipeSlider.disabled = !state.wipeEnabled;
      refreshFrame();
    });
    el.compareModeSelect.addEventListener("change", () => {
      state.compareMode = el.compareModeSelect.value;
      if (state.wipeEnabled) refreshFrame();
    });
    el.wipeSlider.addEventListener("input", () => {
      state.wipePos = Number(el.wipeSlider.value) / 100;
      drawCanvas();
    });
    el.vectorOverlayToggle.addEventListener("change", () => {
      state.vectorOverlay = el.vectorOverlayToggle.checked;
      drawCanvas();
    });
    el.flowToggle.addEventListener("change", () => {
      state.showFlowNote = el.flowToggle.checked;
      updateLegend();
    });
    el.resetZoomBtn.addEventListener("click", () => {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      drawCanvas();
    });
    el.resetLayersBtn.addEventListener("click", () => {
      state.hiddenLayers.clear();
      state.soloLayer = null;
      renderLayers();
      refreshFrame();
    });

    // Zoom & pan
    el.canvas.addEventListener(
      "wheel",
      (ev) => {
        ev.preventDefault();
        const factor = ev.deltaY < 0 ? 1.15 : 1 / 1.15;
        state.zoom = Math.max(1, Math.min(8, state.zoom * factor));
        if (state.zoom === 1) {
          state.panX = 0;
          state.panY = 0;
        }
        drawCanvas();
      },
      { passive: false }
    );
    el.canvas.addEventListener("pointerdown", (ev) => {
      state.dragging = true;
      state.dragStartX = ev.clientX - state.panX;
      state.dragStartY = ev.clientY - state.panY;
      el.canvas.setPointerCapture(ev.pointerId);
    });
    el.canvas.addEventListener("pointermove", (ev) => {
      if (!state.dragging || state.zoom <= 1) return;
      state.panX = ev.clientX - state.dragStartX;
      state.panY = ev.clientY - state.dragStartY;
      drawCanvas();
    });
    el.canvas.addEventListener("pointerup", () => {
      state.dragging = false;
    });
    el.canvas.addEventListener("dblclick", () => {
      state.zoom = 1;
      state.panX = 0;
      state.panY = 0;
      drawCanvas();
    });

    // Keyboard shortcuts
    window.addEventListener("keydown", (ev) => {
      if (ev.target && ["INPUT", "SELECT", "TEXTAREA"].includes(ev.target.tagName)) return;
      if (ev.code === "Space") {
        ev.preventDefault();
        togglePlay();
      } else if (ev.key === "ArrowLeft") {
        state.idx = Math.max(0, state.idx - 1);
        refreshFrame();
      } else if (ev.key === "ArrowRight") {
        state.idx = Math.min(state.ordinals.length - 1, state.idx + 1);
        refreshFrame();
      } else if (ev.key === "[") {
        stepShot(-1);
      } else if (ev.key === "]") {
        stepShot(1);
      } else if (ev.key === "w" || ev.key === "W") {
        el.wipeToggle.checked = !el.wipeToggle.checked;
        el.wipeToggle.dispatchEvent(new Event("change"));
      } else if (ev.key === "r" || ev.key === "R") {
        el.resetZoomBtn.click();
      } else if (ev.key >= "1" && ev.key <= "7") {
        const m = MODE_ORDER[Number(ev.key) - 1];
        if (m) setMode(m);
      }
    });

    window.addEventListener("resize", resizeCanvasToStage);
  }

  async function init() {
    bindEvents();
    const [mRes, sRes] = await Promise.all([fetch("/api/manifest"), fetch("/api/shots")]);
    state.manifest = await mRes.json();
    const shotsData = await sRes.json();
    state.shots = shotsData.shots || [];
    state.ordinals = state.manifest.frame_ordinals || [];
    state.fps = parseFps(state.manifest.fps);

    const w = state.manifest.width || 16;
    const h = state.manifest.height || 9;
    document.documentElement.style.setProperty("--stage-aspect", `${w} / ${h}`);
    el.packMeta.textContent = `${w}×${h} · ${state.ordinals.length} frames · ${state.shots.length} shots`;

    if (state.manifest.is_edited) {
      el.exactBadge.textContent = "EDITED — T3 INVALIDATED";
      el.exactBadge.className = "pill pill-warn";
    } else if (state.manifest.exact_verified) {
      el.exactBadge.textContent = "EXACT VERIFIED";
      el.exactBadge.className = "pill pill-ok";
    } else if (state.manifest.has_exact) {
      el.exactBadge.textContent = "T3 UNVERIFIED";
      el.exactBadge.className = "pill pill-warn";
    } else {
      el.exactBadge.textContent = "GRAPH ONLY";
      el.exactBadge.className = "pill pill-muted";
    }

    if (state.manifest.has_ref) {
      el.refBadge.textContent = "REF ATTACHED";
      el.refBadge.className = "pill pill-ok";
    } else {
      el.refBadge.textContent = "NO REF";
      el.refBadge.className = "pill pill-muted";
    }

    el.scrubber.max = String(Math.max(0, state.ordinals.length - 1));
    syncModeButtons();
    updateLegend();
    resizeCanvasToStage();
    renderShots();
    if (state.ordinals.length > 0) refreshFrame();
  }

  init().catch((err) => {
    el.packMeta.textContent = `Inspector init failed: ${err?.message || err}`;
  });
})();
