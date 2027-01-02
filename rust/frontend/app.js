(() => {
  const { invoke } = window.__TAURI__.core;
  const { listen } = window.__TAURI__.event;

  const $ = (id) => document.getElementById(id);

  const state = {
    config: null,
    servers: [],
    accounts: [],
    emulators: [],
    installedByInstance: {},
    unregisteredPackages: [],
    batchJobs: [],
    selectedAccountId: "",
    selectedServerCustomRules: [],

    // Tab 1 manual calculator & interactive canvas state
    selectedTierIdx: 0,
    facing: 1, // +1 right, -1 left
    windDir: 0, // -1 left, 0 calm, +1 right
    windMag: 0.0,
    customAngle: 65.0,
    liveDialAngle: null,
    inlineMapVisible: true,
    lastMinimapUrl: null,
    lastTiers: [],
    lastStrategies: [],
    lastCustomPoints: [],
    lastDx: 10.0,
    lastDy: 0.0,
    lastWindEff: 0.0,

    // Interactive screenshot backdrop & ruler state
    bgImage: null,
    bgSelfPx: null,
    bgEnemyPx: null,
    bgPxPerScreen: 800.0,
    canvasMode: "auto", // "auto" | "ruler"
    canvasDragging: null, // null | "self" | "enemy" | "ruler" | "grid-enemy"
    rulerP1: null,
    rulerP2: null,
    lastGridMap: null,

    // Running states
    liveRunning: false,
    pvpRunning: false,
    afkRunning: false,
    utilRunning: false,
    utilActiveTask: "",
    utilRunScope: "current",
    utilConcurrentMulti: false,
    utilLuckyClose: true,
    utilPackTarget: "both",
    utilPackClose: true,
    batchModalCaller: "afk",
    hudVisible: false,
    activeTab: "assist",

    // Incremental render & preview polling caches
    lastLiveViewRev: 0,
    lastLiveRunningUi: null,
    lastPvpRunningUi: null,
    lastAfkRunningUi: null,
    lastUtilRunningUi: null,
    lastUtilTaskUi: null,
    pvpPreviewSeq: 0,
    afkPreviewSeq: 0,
    utilPreviewSeq: 0,
  };

  let toastTimer = null;
  function showToast(msg, ms = 2600) {
    const el = $("toast");
    el.textContent = msg;
    el.classList.add("show");
    clearTimeout(toastTimer);
    toastTimer = setTimeout(() => el.classList.remove("show"), ms);
  }

  function fmtTime(sec) {
    const s = Math.max(0, Math.floor(sec || 0));
    const m = Math.floor(s / 60);
    const r = s % 60;
    return `${String(m).padStart(2, "0")}:${String(r).padStart(2, "0")}`;
  }

  function escHtml(str) {
    return String(str ?? "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");
  }

  function activeProfile() {
    if (!state.config || !Array.isArray(state.config.profiles) || state.config.profiles.length === 0) {
      return null;
    }
    return state.config.profiles.find((p) => p.name === state.config.active_profile) || state.config.profiles[0];
  }

  function selectedInstanceKey(emuSelId) {
    const idx = parseInt($(emuSelId).value, 10) || 0;
    const found = state.emulators.find((e) => e.index === idx);
    return found ? found.instance_key : `ldplayer:${idx}`;
  }

  function serverQuota(srv, acc) {
    const defQ = srv ? srv.daily_match_quota : 15;
    if (acc && acc.daily_target_override > 0) return acc.daily_target_override;
    return defQ;
  }

  function accountRemaining(srv, acc) {
    if (!acc) return srv ? srv.daily_match_quota : 15;
    return Math.max(0, serverQuota(srv, acc) - (acc.completed_today || 0));
  }

  // ==================== Sidebar Always-on-Top & HUD Sync ====================
  function syncOntopButton(on) {
    const b = $("btn-ontop");
    b.classList.toggle("side-tool-active", !!on);
    const lbl = $("lbl-ontop-btn");
    if (lbl) lbl.textContent = on ? "窗口已置顶" : "窗口置顶";
  }

  function syncHudButton(vis) {
    state.hudVisible = !!vis;
    const b = $("btn-hud");
    b.classList.toggle("side-tool-active", state.hudVisible);
    const lbl = $("lbl-hud-btn");
    if (lbl) lbl.textContent = state.hudVisible ? "关闭浮窗" : "迷你浮窗";
  }

  // ==================== Trajectory HiDPI Canvas (Grid + Screenshot Backdrop + Ruler) ====================
  function currentUnitsPerScreen() {
    const prof = activeProfile();
    return Math.max(1.0, prof ? prof.params.units_per_screen : 12.0);
  }

  function bgImageDrawRect(W, H) {
    if (!state.bgImage) return { x: 0, y: 0, w: W, h: H };
    const pad = 8;
    const availW = Math.max(20, W - pad * 2);
    const availH = Math.max(20, H - pad * 2);
    const iw = state.bgImage.naturalWidth || state.bgImage.width || 1;
    const ih = state.bgImage.naturalHeight || state.bgImage.height || 1;
    const scale = Math.min(availW / iw, availH / ih);
    const dw = iw * scale;
    const dh = ih * scale;
    return { x: (W - dw) * 0.5, y: (H - dh) * 0.5, w: dw, h: dh, iw, ih, scale };
  }

  function imgToCanvas(pt, rect) {
    return {
      x: rect.x + (pt.x / Math.max(1, rect.iw)) * rect.w,
      y: rect.y + (pt.y / Math.max(1, rect.ih)) * rect.h,
    };
  }

  function canvasToImg(cx, cy, rect) {
    return {
      x: Math.max(0, Math.min(rect.iw, ((cx - rect.x) / Math.max(1, rect.w)) * rect.iw)),
      y: Math.max(0, Math.min(rect.ih, ((cy - rect.y) / Math.max(1, rect.h)) * rect.ih)),
    };
  }

  function updateCanvasHint() {
    const hint = $("canvas-hint");
    const wrap = $("traj-canvas")?.parentElement;
    const btnRuler = $("btn-canvas-ruler");
    if (!hint || !wrap) return;
    const isRuler = state.canvasMode === "ruler";
    wrap.classList.toggle("ruler-mode", isRuler);
    if (btnRuler) btnRuler.classList.toggle("active", isRuler);
    hint.classList.toggle("ruler", isRuler);
    if (isRuler) {
      hint.textContent = "在截图上按住左键拖动 1 屏水平宽度后松手完成标定（Esc 取消）";
    } else if (state.bgImage) {
      hint.textContent = `底图测距：左键我方/拖点 · 右键敌方 · 1屏=${Math.round(state.bgPxPerScreen)}px`;
    } else {
      hint.textContent = "可拖动红点测距，或按 Ctrl+V 粘贴游戏截图";
    }
  }

  function syncGeometryFromBackdrop() {
    if (!state.bgImage || !state.bgSelfPx || !state.bgEnemyPx) return;
    const ppu = Math.max(1.0, state.bgPxPerScreen / currentUnitsPerScreen());
    const dxSigned = (state.bgEnemyPx.x - state.bgSelfPx.x) / ppu;
    const dy = (state.bgSelfPx.y - state.bgEnemyPx.y) / ppu;
    const dxAbs = Math.max(0.1, Math.min(45, Math.abs(dxSigned)));
    const dyClamped = Math.max(-25, Math.min(25, dy));
    state.facing = dxSigned >= 0 ? 1 : -1;
    $("num-dx").value = dxAbs.toFixed(2);
    $("num-dy").value = dyClamped.toFixed(2);
    scheduleManual();
  }

  function loadBackdropDataUrl(dataUrl, toastLabel) {
    const img = new Image();
    img.onload = () => {
      state.bgImage = img;
      const w = img.naturalWidth || img.width;
      const h = img.naturalHeight || img.height;
      const savedPx = state.config?.calibrated_screen_px || 0;
      state.bgPxPerScreen = savedPx >= 60 ? savedPx : Math.max(120, w * 0.72);
      state.bgSelfPx = { x: w * 0.25, y: h * 0.65 };
      state.bgEnemyPx = { x: w * 0.75, y: h * 0.65 };
      state.canvasMode = "auto";
      state.rulerP1 = null;
      state.rulerP2 = null;
      updateCanvasHint();
      syncGeometryFromBackdrop();
      drawTrajectoryCanvas();
      showToast(toastLabel || `已载入截图 (${w}×${h})，左键拖我方、右键点敌方`);
    };
    img.onerror = () => showToast("图片载入失败，请确认文件格式有效");
    img.src = dataUrl;
  }

  function updateAvoidanceButton() {
    const btn = $("btn-avoid-obstacle");
    if (!btn) return;
    const tiers = state.lastTiers || [];
    const cur = tiers[state.selectedTierIdx];
    const clearTier = tiers.find((t) => !t.blocked && !t.out_of_sector);
    if (cur && cur.blocked && clearTier) {
      btn.style.display = "inline-flex";
      btn.textContent = `挡路 · 切${clearTier.tier_name} ${Math.round(clearTier.angle_deg)}°`;
    } else {
      btn.style.display = "none";
    }
  }

  function drawTrajectoryCanvas() {
    const canvas = $("traj-canvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;
    const dpr = window.devicePixelRatio || 1;
    const targetW = Math.round(rect.width * dpr);
    const targetH = Math.round(rect.height * dpr);
    if (canvas.width !== targetW || canvas.height !== targetH) {
      canvas.width = targetW;
      canvas.height = targetH;
    }

    const ctx = canvas.getContext("2d");
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    const W = rect.width;
    const H = rect.height;

    ctx.fillStyle = "#121621";
    ctx.fillRect(0, 0, W, H);

    const dx = Math.max(0.5, state.lastDx);
    const dy = state.lastDy;
    const tiers = state.lastTiers || [];
    const colors = ["#38bdf8", "#34d399", "#f59e0b"];

    let toX;
    let toY;
    let imgRect = null;

    if (state.bgImage && state.bgSelfPx && state.bgEnemyPx) {
      state.lastGridMap = null;
      imgRect = bgImageDrawRect(W, H);
      ctx.drawImage(state.bgImage, imgRect.x, imgRect.y, imgRect.w, imgRect.h);
      ctx.fillStyle = "rgba(11, 18, 32, 0.22)";
      ctx.fillRect(imgRect.x, imgRect.y, imgRect.w, imgRect.h);

      const ppu = Math.max(1.0, state.bgPxPerScreen / currentUnitsPerScreen());
      const sxImg = state.bgSelfPx.x;
      const syImg = state.bgSelfPx.y;
      const f = state.bgEnemyPx.x >= state.bgSelfPx.x ? 1 : -1;
      toX = (wx) => imgRect.x + ((sxImg + f * wx * ppu) / Math.max(1, imgRect.iw)) * imgRect.w;
      toY = (wy) => imgRect.y + ((syImg - wy * ppu) / Math.max(1, imgRect.ih)) * imgRect.h;
    } else {
      let maxX = dx * 1.15;
      let minY = Math.min(0, dy) - 1.2;
      let maxY = Math.max(2.0, dy) + 1.5;
      for (const t of tiers) {
        for (const [px, py] of t.points || []) {
          if (px > maxX) maxX = px * 1.06;
          if (py > maxY) maxY = py * 1.14;
          if (py < minY) minY = py - 0.8;
        }
      }
      for (const [px, py] of state.lastCustomPoints || []) {
        if (px > maxX) maxX = px * 1.06;
        if (py > maxY) maxY = py * 1.14;
        if (py < minY) minY = py - 0.8;
      }

      const padL = 40, padR = 24, padT = 26, padB = 28;
      const plotW = Math.max(40, W - padL - padR);
      const plotH = Math.max(40, H - padT - padB);
      toX = (x) => padL + (x / Math.max(0.5, maxX)) * plotW;
      toY = (y) => padT + ((maxY - y) / Math.max(0.5, maxY - minY)) * plotH;
      state.lastGridMap = { padL, padT, plotW, plotH, maxX, minY, maxY };

      ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
      ctx.lineWidth = 1;
      const xStep = maxX > 16 ? 4 : 2;
      for (let gx = 0; gx <= maxX; gx += xStep) {
        const sx = toX(gx);
        ctx.beginPath();
        ctx.moveTo(sx, padT);
        ctx.lineTo(sx, H - padB);
        ctx.stroke();
        ctx.fillStyle = "#64748b";
        ctx.font = "11px 'Microsoft YaHei UI', 'Microsoft YaHei', 'Segoe UI', sans-serif";
        ctx.fillText(gx.toFixed(0), sx - 4, H - 10);
      }

      const y0 = toY(0);
      ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(padL, y0);
      ctx.lineTo(W - padR, y0);
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // 3 Tier Curves
    tiers.forEach((t, i) => {
      const pts = t.points || [];
      if (pts.length < 2) return;
      const isSel = i === state.selectedTierIdx;
      ctx.strokeStyle = colors[i % colors.length];
      ctx.globalAlpha = isSel ? 1.0 : 0.42;
      ctx.lineWidth = isSel ? 2.8 : 1.5;
      ctx.setLineDash(t.blocked ? [6, 4] : []);

      ctx.beginPath();
      pts.forEach(([px, py], idx) => {
        const sx = toX(px);
        const sy = toY(py);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      if (isSel) {
        let apexPt = pts[0];
        for (const pt of pts) {
          if (pt[1] > apexPt[1]) apexPt = pt;
        }
        ctx.setLineDash([]);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = colors[i % colors.length];
        ctx.font = "600 12px 'Microsoft YaHei UI', 'Microsoft YaHei', 'Segoe UI', sans-serif";
        ctx.fillText(
          `${t.tier_name} ${Math.round(t.angle_deg)}° / 力度 ${t.force.toFixed(1)} (${t.badge_text})`,
          Math.min(W - 210, Math.max(12, toX(apexPt[0]) - 65)),
          Math.max(18, Math.min(H - 36, toY(apexPt[1]) - 8))
        );
      }
    });
    ctx.globalAlpha = 1.0;
    ctx.setLineDash([]);

    // Custom angle curve (amber dashed)
    if (state.lastCustomPoints && state.lastCustomPoints.length >= 2) {
      ctx.strokeStyle = "#fbbf24";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([4, 3]);
      ctx.beginPath();
      state.lastCustomPoints.forEach(([px, py], idx) => {
        const sx = toX(px);
        const sy = toY(py);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();
      ctx.setLineDash([]);
    }

    // Launcher (我) & Target (敌) dots
    const selfC = state.bgImage && state.bgSelfPx ? imgToCanvas(state.bgSelfPx, imgRect) : { x: toX(0), y: toY(0) };
    const enemyC = state.bgImage && state.bgEnemyPx ? imgToCanvas(state.bgEnemyPx, imgRect) : { x: toX(dx), y: toY(dy) };

    ctx.fillStyle = "#2563eb";
    ctx.strokeStyle = "#ffffff";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.arc(selfC.x, selfC.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(enemyC.x, enemyC.y, 7, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    if (state.bgImage) {
      ctx.font = "700 11px 'Microsoft YaHei UI', 'Microsoft YaHei', sans-serif";
      ctx.fillStyle = "#93c5fd";
      ctx.fillText("我", selfC.x - 5, selfC.y - 11);
      ctx.fillStyle = "#fca5a5";
      ctx.fillText("敌", enemyC.x - 5, enemyC.y - 11);
    }

    // Active 1-screen ruler overlay
    if (state.bgImage && state.rulerP1 && state.rulerP2 && imgRect) {
      const c1 = imgToCanvas(state.rulerP1, imgRect);
      const c2 = imgToCanvas(state.rulerP2, imgRect);
      const distPx = Math.hypot(state.rulerP2.x - state.rulerP1.x, state.rulerP2.y - state.rulerP1.y);
      ctx.strokeStyle = "#f59e0b";
      ctx.lineWidth = 2.5;
      ctx.beginPath();
      ctx.moveTo(c1.x, c1.y);
      ctx.lineTo(c2.x, c2.y);
      ctx.stroke();
      ctx.fillStyle = "#fef3c7";
      ctx.font = "700 12px 'Microsoft YaHei UI', 'Microsoft YaHei', sans-serif";
      ctx.fillText(`1屏 ≈ ${Math.round(distPx)} px`, (c1.x + c2.x) * 0.5 - 38, Math.min(c1.y, c2.y) - 8);
    }

    // Wind badge top-right
    const w = state.lastWindEff || 0;
    const wTxt = Math.abs(w) < 0.05 ? "无风 0.0" : (w > 0 ? `顺风 → +${w.toFixed(1)}` : `逆风 ← ${w.toFixed(1)}`);
    ctx.fillStyle = "rgba(30, 41, 59, 0.88)";
    ctx.beginPath();
    ctx.roundRect(W - 126, 8, 116, 24, 6);
    ctx.fill();
    ctx.fillStyle = Math.abs(w) < 0.05 ? "#94a3b8" : (w > 0 ? "#4ade80" : "#fb923c");
    ctx.font = "600 11.5px 'Microsoft YaHei UI', 'Microsoft YaHei', 'Segoe UI', sans-serif";
    ctx.fillText(wTxt, W - 118, 24);
  }

  function renderTierCards(tiers) {
    state.lastTiers = tiers || [];
    const cards = document.querySelectorAll("#tier-cards .tier-card");
    const fallbackNames = ["高抛", "半抛", "低抛"];
    cards.forEach((card, i) => {
      const t = state.lastTiers[i];
      card.classList.toggle("selected", i === state.selectedTierIdx);
      const nameEl = card.querySelector(".tier-name");
      const badgeEl = card.querySelector(".tier-badge");
      const angEl = card.querySelector(".tier-angle");
      const pwrEl = card.querySelector(".tier-force");
      const metaEl = card.querySelector(".tier-meta");
      if (!t) {
        nameEl.textContent = fallbackNames[i];
        badgeEl.className = "tier-badge clear";
        badgeEl.textContent = "不可达";
        angEl.textContent = "--°";
        pwrEl.textContent = "--";
        metaEl.innerHTML = "<span>滞空 --</span><span>顶点 --</span><span>风偏 --</span>";
        return;
      }
      nameEl.textContent = t.tier_name;
      badgeEl.className = `tier-badge ${t.badge_kind || "clear"}`;
      badgeEl.textContent = t.badge_text || "✓通";
      angEl.textContent = `${Math.round(t.angle_deg)}°`;
      pwrEl.textContent = t.force.toFixed(1);
      metaEl.innerHTML = `<span>滞空 ${t.flight_time.toFixed(2)}s</span><span>顶点 ${t.apex_y.toFixed(1)}</span><span>±0.5风 ${t.wind_drift_per_05 >= 0 ? "+" : ""}${t.wind_drift_per_05.toFixed(2)}</span>`;
    });
    updateAvoidanceButton();
    drawTrajectoryCanvas();
  }

  function renderStrategyTable(strategies) {
    state.lastStrategies = strategies || [];
    const tbody = $("tbody-strategies");
    if (state.lastStrategies.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--ink-3);">当前参数无可解弹道</td></tr>`;
      return;
    }
    tbody.innerHTML = state.lastStrategies.map((s, idx) => {
      const isCur = Math.abs(s.angle_deg - state.customAngle) < 0.35;
      return `
      <tr data-strat-idx="${idx}" class="${isCur ? "selected" : ""}">
        <td>${escHtml(s.label)}</td>
        <td><strong>${s.angle_deg.toFixed(1)}°</strong></td>
        <td style="color:#c2410c;font-weight:700;">${s.force.toFixed(1)}</td>
        <td>${s.flight_time.toFixed(2)}s</td>
        <td>${s.wind_drift_per_05 >= 0 ? "+" : ""}${s.wind_drift_per_05.toFixed(2)}</td>
        <td>${escHtml(s.tag || "")}</td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll("tr[data-strat-idx]").forEach((tr) => {
      tr.addEventListener("click", () => {
        const idx = parseInt(tr.dataset.stratIdx, 10);
        const s = state.lastStrategies[idx];
        if (!s) return;
        setCustomAngle(s.angle_deg, true);
      });
    });
  }

  // ==================== Tab 1 Manual Wind / Facing / Angle ====================
  function computeManualWindEff() {
    if (state.windDir === 0 || state.windMag < 0.05) return 0.0;
    const isRelative = state.config?.wind_mode === "relative";
    return isRelative ? state.windDir * state.windMag : state.windDir * state.windMag * state.facing;
  }

  function updateWindBadge() {
    const eff = computeManualWindEff();
    const badge = $("lbl-wind-badge");
    badge.classList.remove("tail", "head");
    if (Math.abs(eff) < 0.05) {
      badge.textContent = "无风";
    } else if (eff > 0) {
      badge.classList.add("tail");
      badge.textContent = `顺风 +${eff.toFixed(1)}`;
    } else {
      badge.classList.add("head");
      badge.textContent = `逆风 ${eff.toFixed(1)}`;
    }
    $("btn-w-left").classList.toggle("active", state.windDir === -1);
    $("btn-w-zero").classList.toggle("active", state.windDir === 0);
    $("btn-w-right").classList.toggle("active", state.windDir === 1);
    $("btn-facing").textContent = state.facing > 0 ? "向右 →" : "← 向左";
  }

  function setCustomAngle(deg, triggerRecalc = true) {
    const clamped = Math.max(1, Math.min(88, Math.round(deg * 2) / 2));
    state.customAngle = clamped;
    $("rng-angle").value = String(clamped);
    $("num-angle").value = clamped.toFixed(1);
    document.querySelectorAll(".quick-ang").forEach((b) => {
      b.classList.toggle("active", Math.abs(parseFloat(b.dataset.angle) - clamped) < 0.35);
    });
    $("btn-quick-high").classList.toggle("active", clamped >= 75);
    if (triggerRecalc) scheduleManual();
  }

  let manualTimer = null;
  async function recalcManual() {
    if (state.liveRunning) return;
    const dx = Math.max(0.1, parseFloat($("num-dx").value) || 10.0);
    const dy = parseFloat($("num-dy").value) || 0.0;
    const windEff = computeManualWindEff();
    state.lastDx = dx;
    state.lastDy = dy;
    state.lastWindEff = windEff;
    updateWindBadge();

    try {
      const resp = await invoke("compute_manual_ballistics", {
        req: { dx, dy, wind_eff: windEff, custom_angle: state.customAngle },
      });
      state.lastCustomPoints = resp.custom_points || [];
      renderTierCards(resp.tiers);
      renderStrategyTable(resp.strategies);
      $("tele-scene").textContent = "手动验算";
      $("tele-dx").textContent = dx.toFixed(2);
      $("tele-dy").textContent = (dy >= 0 ? "+" : "") + dy.toFixed(2);
      $("tele-wind").textContent = (windEff >= 0 ? "+" : "") + windEff.toFixed(1);
    } catch (e) {
      console.error(e);
    }
  }

  function scheduleManual() {
    clearTimeout(manualTimer);
    manualTimer = setTimeout(recalcManual, 35);
  }

  function syncTitlebarLivePill() {
    const pill = $("tb-live-pill");
    const txt = $("tb-live-text");
    if (!pill || !txt) return;
    pill.classList.remove("show", "pvp");
    if (state.pvpRunning) {
      pill.classList.add("show", "pvp");
      txt.textContent = "AI 对战运行中";
    } else if (state.afkRunning) {
      pill.classList.add("show");
      txt.textContent = "日常挂机运行中";
    } else if (state.utilRunning) {
      pill.classList.add("show");
      txt.textContent = state.utilActiveTask === "treasure_pack" ? "自动开宝物礼包中" : "自动抽幸运星中";
    } else if (state.liveRunning) {
      pill.classList.add("show");
      txt.textContent = "实时弹道识别中";
    }
  }

  function syncSegmentedControl(groupId, val) {
    const grp = $(groupId);
    if (!grp) return;
    grp.querySelectorAll(".seg-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.val === val);
    });
  }

  function segValue(groupId, fallback = "") {
    const act = $(groupId)?.querySelector(".seg-btn.active");
    return act ? act.dataset.val : fallback;
  }

  function setChip(id, on) {
    const el = $(id);
    if (!el) return;
    el.classList.toggle("active", !!on);
    el.setAttribute("aria-pressed", on ? "true" : "false");
  }

  function isChip(id) {
    return !!$(id)?.classList.contains("active");
  }

  function bindChip(id, isLockedFn, onChange) {
    const el = $(id);
    if (!el) return;
    el.addEventListener("click", () => {
      if (isLockedFn && isLockedFn()) return;
      setChip(id, !isChip(id));
      if (onChange) onChange(isChip(id));
    });
  }

  function bindSeg(groupId, isLockedFn, onChange) {
    document.querySelectorAll(`#${groupId} .seg-btn`).forEach((b) => {
      b.addEventListener("click", () => {
        if (isLockedFn && isLockedFn()) return;
        syncSegmentedControl(groupId, b.dataset.val);
        if (onChange) onChange(b.dataset.val);
      });
    });
  }

  function syncPvpLaunchSegFromChips() {
    const isFull = isChip("chip-pvp-boot") || isChip("chip-pvp-login") || isChip("chip-pvp-room");
    syncSegmentedControl("seg-pvp-launch", isFull ? "full" : "takeover");
  }

  function syncAfkLaunchSegFromChips() {
    const isFull = isChip("chip-afk-boot") || isChip("chip-afk-login");
    syncSegmentedControl("seg-afk-launch", isFull ? "full" : "takeover");
  }

  // ==================== Live Assist Event Handling ====================
  function applyLivePayload(p) {
    if (!p) return;
    state.liveRunning = !!p.running;
    if (state.lastLiveRunningUi !== state.liveRunning) {
      state.lastLiveRunningUi = state.liveRunning;
      const dot = $("nav-dot-assist");
      if (dot) dot.classList.toggle("on", state.liveRunning);
      syncTitlebarLivePill();
      const btn = $("btn-live-toggle");
      if (state.liveRunning) {
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg> 停止实时识别 <kbd>F2</kbd>`;
        btn.className = "btn btn-danger";
      } else {
        btn.innerHTML = `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg> 开始实时识别 <kbd>F2</kbd>`;
        btn.className = "btn btn-primary";
      }
    }

    const stPill = $("lbl-live-status");
    stPill.textContent = p.capture_status || (p.running ? "运行中" : "未启动 · 可下方手动验算");
    stPill.className = "status-pill" + (p.running ? " live" : "");
    $("lbl-frame-ms").textContent = p.frame_ms ? `${p.frame_ms.toFixed(1)} ms` : "-- ms";

    if (!p.running) {
      state.lastLiveViewRev = 0;
      $("live-minimap-row").style.display = "none";
      $("live-dial-bar").style.display = "none";
      $("tele-warn").style.display = "none";
      state.liveDialAngle = null;
      return;
    }

    $("tele-scene").textContent = p.scene_label || p.scene || "识别中";
    $("tele-dx").textContent = p.dx != null ? p.dx.toFixed(2) : "--";
    $("tele-dy").textContent = p.dy != null ? `${p.dy >= 0 ? "+" : ""}${p.dy.toFixed(2)}` : "--";
    $("tele-wind").textContent = `${p.wind_eff >= 0 ? "+" : ""}${(p.wind_eff || 0).toFixed(1)}`;
    $("tele-dial").textContent = p.dial_angle_deg != null
      ? `${Math.round(p.dial_angle_deg)}°` + (p.dial_sector_min != null ? ` [${Math.round(p.dial_sector_min)}~${Math.round(p.dial_sector_max)}]` : "")
      : "--";
    $("tele-pwr").textContent = p.power_mark != null ? `${p.power_mark.toFixed(1)}力` : "--";
    $("tele-terrain").textContent = p.terrain_source || "--";
    $("tele-fusion").textContent = p.inworld_fusion_source || "小地图";
    $("tele-enemy").textContent = p.enemy_count > 0 ? `${p.enemy_index + 1}/${p.enemy_count}` : "0/0";
    $("tele-warn").style.display = p.turn_around_warning ? "inline-block" : "none";

    // Live dial direct force bar
    const dialBar = $("live-dial-bar");
    if (p.dial_angle_deg != null && p.live_dial_force != null) {
      state.liveDialAngle = p.dial_angle_deg;
      dialBar.style.display = "flex";
      dialBar.classList.toggle("blocked", !!p.live_dial_blocked);
      const lockPrefix = p.charging_locked ? "⚡蓄力锁定 · " : "";
      $("lbl-live-dial-text").textContent =
        `${lockPrefix}当前角盘 ${Math.round(p.dial_angle_deg)}° → 实算力度 ${p.live_dial_force.toFixed(1)} · ${p.live_dial_blocked ? "路径有障碍" : "路径畅通"}`;
    } else if (p.charging_locked) {
      state.liveDialAngle = null;
      dialBar.style.display = "flex";
      dialBar.classList.remove("blocked");
      $("lbl-live-dial-text").textContent = "⚡ 蓄力中 · 已锁定当前角度与力度推荐";
    } else {
      state.liveDialAngle = null;
      dialBar.style.display = "none";
    }

    if (p.minimap_preview_url) {
      state.lastMinimapUrl = p.minimap_preview_url;
      $("img-live-mm").src = p.minimap_preview_url;
      $("live-minimap-row").style.display = state.inlineMapVisible ? "flex" : "none";
    }

    if (p.dx != null && p.dy != null) {
      const viewRev = p.view_revision || 0;
      if (viewRev === 0 || viewRev !== state.lastLiveViewRev) {
        state.lastLiveViewRev = viewRev;
        state.lastDx = p.dx;
        state.lastDy = p.dy;
        state.lastWindEff = p.wind_eff || 0;
        state.lastCustomPoints = [];
        renderTierCards(p.tiers || []);
        renderStrategyTable(p.strategies || []);
      }
    }
  }

  // ==================== Populating Selects (Profiles / Emulators / Servers / Accounts) ====================
  function fillProfileSelects() {
    if (!state.config) return;
    const opts = state.config.profiles
      .map((p) => `<option value="${escHtml(p.name)}">${escHtml(p.name)}</option>`)
      .join("");
    $("sel-quick-profile").innerHTML = opts;
    $("sel-quick-profile").value = state.config.active_profile;
    $("set-profile").innerHTML = opts;
    $("set-profile").value = state.config.active_profile;
    updateSettingsScaleInfo();
  }

  function fillEmulatorSelects() {
    const html = state.emulators.length > 0
      ? state.emulators.map((e) => `<option value="${e.index}">${escHtml(e.display_label)}</option>`).join("")
      : `<option value="0">[0] 默认模拟器实例</option>`;
    $("pvp-emu").innerHTML = html;
    $("afk-emu").innerHTML = html;
    if ($("util-emu")) $("util-emu").innerHTML = html;
    if (state.config) {
      $("pvp-emu").value = String(state.config.pvp_emulator_index ?? 0);
      $("afk-emu").value = String(state.config.auto_emulator_index ?? 0);
      if ($("util-emu")) $("util-emu").value = String(state.config.util_emulator_index ?? 0);
    }
    fillServerSelectFor("pvp-emu", "pvp-srv", $("pvp-srv").value || state.config?.pvp_server_id);
    fillServerSelectFor("afk-emu", "afk-srv", $("afk-srv").value || state.config?.auto_server_id);
    if ($("util-emu")) {
      fillServerSelectFor("util-emu", "util-srv", $("util-srv").value || state.config?.util_server_id);
    }
  }

  function fillServerSelectFor(emuSelId, srvSelId, preferredId) {
    const instKey = selectedInstanceKey(emuSelId);
    const installed = new Set(state.installedByInstance[instKey] || []);
    const html = state.servers.map((s) => {
      const badge = installed.has(s.server_id) ? "✓已装 · " : "";
      return `<option value="${escHtml(s.server_id)}">${badge}${escHtml(s.name)} (日配额 ${s.daily_match_quota})</option>`;
    }).join("");
    $(srvSelId).innerHTML = html;
    if (preferredId && state.servers.some((s) => s.server_id === preferredId)) {
      $(srvSelId).value = preferredId;
    }
  }

  function fillAllServerSelects() {
    fillServerSelectFor("pvp-emu", "pvp-srv", $("pvp-srv").value || state.config?.pvp_server_id);
    fillServerSelectFor("afk-emu", "afk-srv", $("afk-srv").value || state.config?.auto_server_id);
    if ($("util-emu")) {
      fillServerSelectFor("util-emu", "util-srv", $("util-srv").value || state.config?.util_server_id);
    }

    const vaHtml = state.servers.map((s) => {
      const desc = s.drop_summary || `每日${s.daily_match_quota}局`;
      return `<option value="${escHtml(s.server_id)}">${escHtml(s.name)} (${escHtml(desc)})</option>`;
    }).join("");
    $("va-srv").innerHTML = vaHtml;

    fillPvpAccountSelect($("pvp-acc").value || state.config?.pvp_account_id);
    fillAfkAccountSelect($("afk-acc").value || state.config?.auto_account_id);
    fillUtilAccountSelect($("util-acc")?.value || state.config?.util_account_id);
    updateAfkRuleHint();
    syncAfkMatchLimitUi();
  }

  function fillUtilAccountSelect(preferredId) {
    const sel = $("util-acc");
    if (!sel) return;
    const sid = $("util-srv").value;
    const filtered = state.accounts.filter((a) => a.server_id === sid && a.enabled);
    let html = `<option value="">（当前模拟器直跑 / 保持已登录账号）</option>`;
    html += filtered
      .map((a) => `<option value="${escHtml(a.account_id)}">${escHtml(a.display_label)}</option>`)
      .join("");
    sel.innerHTML = html;
    if (preferredId && filtered.some((a) => a.account_id === preferredId)) {
      sel.value = preferredId;
    }
  }

  function fillPvpAccountSelect(preferredId) {
    const sid = $("pvp-srv").value;
    const filtered = state.accounts.filter((a) => a.server_id === sid && a.enabled);
    let html = `<option value="">（不自动登录 / 保持游戏当前账号）</option>`;
    html += filtered
      .map((a) => `<option value="${escHtml(a.account_id)}">${escHtml(a.display_label)} · 今日已打 ${a.completed_today} 局</option>`)
      .join("");
    $("pvp-acc").innerHTML = html;
    if (preferredId && filtered.some((a) => a.account_id === preferredId)) {
      $("pvp-acc").value = preferredId;
    }
  }

  function fillAfkAccountSelect(preferredId) {
    const sid = $("afk-srv").value;
    const srv = state.servers.find((s) => s.server_id === sid);
    const filtered = state.accounts.filter((a) => a.server_id === sid && a.enabled);
    let html = `<option value="">（不自动登录 / 保持游戏当前账号）</option>`;
    html += filtered.map((a) => {
      const q = serverQuota(srv, a);
      return `<option value="${escHtml(a.account_id)}">${escHtml(a.display_label)} · 今日 ${a.completed_today}/${q} 局 · 签到 ${a.signin_stage_today}/2</option>`;
    }).join("");
    $("afk-acc").innerHTML = html;
    if (preferredId && filtered.some((a) => a.account_id === preferredId)) {
      $("afk-acc").value = preferredId;
    }
    syncAfkMatchLimitUi();
  }

  // ==================== Tab 3 Dynamic Rules, Strategy Locks & Quota Takeover ====================
  function updateAfkRuleHint() {
    const sid = $("afk-srv").value;
    const srv = state.servers.find((s) => s.server_id === sid);
    if (!srv) {
      $("afk-rule-hint").textContent = "战前自动核对：未选择私服";
      return;
    }
    const useSniper = segValue("seg-afk-sniper", "on") === "on";
    const turnAct = $("afk-turn-action").value;
    const effRules = (srv.required_equipments || []).filter((r) => {
      if (!r.enabled) return false;
      if (!useSniper && r.key === "handheld_weapon") return false;
      if (turnAct !== "self_damage" && r.key === "forbidden_blood_chalice") return false;
      return true;
    });
    const eqText = effRules.length > 0 ? effRules.map((r) => r.label).join(" + ") : "无需额外必检装备";
    const dropText = srv.drop_summary || `每日 ${srv.daily_match_quota} 局`;
    $("afk-rule-hint").textContent = `战前自动核对：${eqText}\n对局产出目标：${dropText}`;
  }

  function syncAfkStrategyInputs() {
    const act = $("afk-turn-action").value;
    const locked = state.afkRunning;
    $("afk-buff-taps").disabled = locked || act !== "self_damage";
    $("afk-hold-ms").disabled = locked || (act !== "self_damage" && act !== "dig_bury");
    $("afk-move-ms").disabled = locked || act !== "self_damage";
    updateAfkRuleHint();
  }

  function syncAfkMatchLimitUi() {
    const respectQuota = segValue("seg-afk-quota-mode", "quota") === "quota";
    const postAct = $("afk-post-action").value;
    const isContinue = postAct === "continue_farming";
    const lbl = $("afk-matches-lbl");
    const pill = $("afk-quota-pill");
    const inpWrap = $("afk-matches-input-wrap");

    const srv = state.servers.find((s) => s.server_id === $("afk-srv").value);
    const acc = state.accounts.find((a) => a.account_id === $("afk-acc").value);
    const defQ = srv ? srv.daily_match_quota : 15;
    const q = acc ? serverQuota(srv, acc) : defQ;
    const done = acc ? (acc.completed_today || 0) : 0;
    const signStage = acc ? (acc.signin_stage_today || 0) : 0;

    // Update Hero Quota Progress Bar
    const fillEl = $("afk-quota-fill");
    const progTxt = $("afk-hero-progress");
    if (fillEl && progTxt) {
      const pct = q > 0 ? Math.min(100, Math.round((done / q) * 100)) : 0;
      fillEl.style.width = `${pct}%`;
      fillEl.classList.toggle("full", q > 0 && done >= q);
      const who = acc ? `${acc.username} · ` : (srv ? `${srv.name} · ` : "");
      progTxt.textContent = `${who}今日进度 ${done} / ${q} 局 · 签到 ${signStage}/2`;
    }

    if (respectQuota && !isContinue) {
      lbl.textContent = "配额局数";
      if (acc && srv) {
        const rem = accountRemaining(srv, acc);
        pill.textContent = rem > 0 ? `剩 ${rem} 局 (按配额)` : `今日已满 (${q}局)`;
      } else {
        pill.textContent = `共 ${defQ} 局 (按配额)`;
      }
      pill.style.display = "block";
      inpWrap.style.display = "none";
    } else {
      lbl.textContent = respectQuota && isContinue ? "续刷局数" : "手动局数";
      pill.style.display = "none";
      inpWrap.style.display = "inline-flex";
      const v = parseInt($("afk-max-matches").value, 10) || 0;
      $("afk-max-unit").textContent = v === 0 ? "局 (无限)" : "局";
    }
  }

  function syncPvpMaxUnit() {
    const v = parseInt($("pvp-max-matches").value, 10) || 0;
    $("pvp-max-unit").textContent = v === 0 ? "持续连战" : "局";
  }

  // Lock controls while automation worker is active
  function setPvpControlsLocked(locked) {
    const ids = [
      "pvp-max-matches", "pvp-emu", "btn-pvp-refresh-emu",
      "pvp-srv", "btn-pvp-scan", "btn-pvp-manage-srv", "pvp-acc", "btn-pvp-manage-acc",
      "pvp-post-action", "pvp-tactic", "pvp-crater-mode",
      "chip-pvp-boot", "chip-pvp-login", "chip-pvp-room", "chip-pvp-watchdog",
      "chip-pvp-slope-walk", "chip-pvp-flight", "chip-pvp-props",
      "chip-pvp-popups", "chip-pvp-flip",
    ];
    ids.forEach((id) => {
      const el = $(id);
      if (el) el.disabled = locked;
    });
    [
      "#seg-pvp-autostart .seg-btn",
      "#seg-pvp-launch .seg-btn",
      "#seg-pvp-tactic .seg-btn",
      "#seg-pvp-ult-mode .seg-btn",
    ].forEach((sel) => {
      document.querySelectorAll(sel).forEach((b) => { b.disabled = locked; });
    });
  }

  function setAfkControlsLocked(locked) {
    const ids = [
      "btn-afk-batch", "afk-emu", "btn-afk-refresh-emu",
      "afk-srv", "btn-afk-scan", "btn-afk-manage-srv", "afk-acc", "btn-afk-manage-acc",
      "afk-post-action", "afk-turn-action", "afk-max-matches",
      "chip-afk-signin", "chip-afk-loadout", "chip-afk-room",
      "chip-afk-boot", "chip-afk-login", "chip-afk-watchdog",
      "chip-afk-popups", "chip-afk-flip",
    ];
    ids.forEach((id) => {
      const el = $(id);
      if (el) el.disabled = locked;
    });
    [
      "#seg-afk-launch .seg-btn",
      "#seg-afk-quota-mode .seg-btn",
      "#seg-afk-sniper .seg-btn",
      "#seg-afk-action .seg-btn",
    ].forEach((sel) => {
      document.querySelectorAll(sel).forEach((b) => { b.disabled = locked; });
    });
    syncAfkStrategyInputs();
  }

  // ==================== PvP & AFK Monitor Rendering ====================
  function setPreviewImage(boxId, alt, previewUrl) {
    if (!previewUrl) return;
    const box = $(boxId);
    if (!box) return;
    let img = box.querySelector("img");
    if (!img) {
      box.textContent = "";
      img = document.createElement("img");
      img.alt = alt;
      box.appendChild(img);
    }
    img.src = previewUrl;
  }

  function renderPvpStats(running, st, previewUrl) {
    state.pvpRunning = !!running;
    if (state.lastPvpRunningUi !== state.pvpRunning) {
      state.lastPvpRunningUi = state.pvpRunning;
      const dot = $("nav-dot-pvp");
      if (dot) dot.classList.toggle("on", state.pvpRunning);
      syncTitlebarLivePill();
      setPvpControlsLocked(state.pvpRunning);
      const btn = $("btn-pvp-toggle");
      btn.innerHTML = state.pvpRunning
        ? `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg> 急停 AI 对战 <kbd>F4</kbd>`
        : `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg> 一键全自动 AI 对战 <kbd>F4</kbd>`;
      btn.className = state.pvpRunning ? "btn btn-danger btn-hero" : "btn btn-primary btn-hero";
    }

    if (st) {
      const lbl = $("pvp-state-label");
      lbl.textContent = st.state_label || (running ? "运行中" : "待命中");
      lbl.className = "monitor-state" + (st.state === "ERROR" ? " error" : (running ? " pvp-running" : ""));
      if (st.detail) $("pvp-detail").textContent = st.detail;
      $("pvp-m-time").textContent = fmtTime(st.elapsed_secs);

      $("pvp-k-matches").textContent = String(st.matches_completed || 0);
      $("pvp-k-shots").textContent = String(st.ballistic_shots || 0);
      $("pvp-k-hits").textContent = `${st.ballistic_hits || 0} / ${st.ballistic_evaluated || 0}`;
      $("pvp-k-pwr").textContent = st.last_power_mark != null ? st.last_power_mark.toFixed(1) : "--";
    } else if (!running) {
      $("pvp-state-label").textContent = "待命中";
      $("pvp-state-label").className = "monitor-state";
    }
    setPreviewImage("pvp-preview-box", "对战实时画面", previewUrl);
  }

  function renderAfkStats(running, st, previewUrl) {
    state.afkRunning = !!running;
    if (state.lastAfkRunningUi !== state.afkRunning) {
      state.lastAfkRunningUi = state.afkRunning;
      const dot = $("nav-dot-afk");
      if (dot) dot.classList.toggle("on", state.afkRunning);
      syncTitlebarLivePill();
      setAfkControlsLocked(state.afkRunning);
      const btn = $("btn-afk-toggle");
      btn.innerHTML = state.afkRunning
        ? `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg> 急停挂机 <kbd>F4</kbd>`
        : `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg> 一键全自动挂机 <kbd>F4</kbd>`;
      btn.className = state.afkRunning ? "btn btn-danger btn-hero" : "btn btn-primary btn-hero";
    }

    if (st) {
      const lbl = $("afk-state-label");
      lbl.textContent = st.state_label || (running ? "运行中" : "已停止");
      lbl.className = "monitor-state" + (st.state === "ERROR" ? " error" : (running ? " running" : ""));
      if (st.detail) $("afk-detail").textContent = st.detail;
      $("afk-m-time").textContent = fmtTime(st.elapsed_secs);

      $("afk-k-matches").textContent = String(st.matches_completed || 0);
      $("afk-k-sniper").textContent = String(st.sniper_shots || 0);
      const passN = st.pass_turns || 0;
      $("afk-k-self").textContent = passN > 0 ? `${st.self_shots || 0} / ${passN}` : String(st.self_shots || 0);
      $("afk-k-pwr").textContent = st.last_power_mark != null ? st.last_power_mark.toFixed(1) : "--";
    } else if (!running) {
      $("afk-state-label").textContent = "已停止";
      $("afk-state-label").className = "monitor-state";
    }
    setPreviewImage("afk-preview-box", "挂机实时画面", previewUrl);
  }

  // ==================== Tab 4: City Utilities Rendering & Controls ====================
  function syncUtilUnits() {
    const lm = parseInt($("util-lucky-max")?.value, 10) || 0;
    if ($("util-lucky-max-unit")) {
      $("util-lucky-max-unit").textContent = lm === 0 ? "次 (抽光)" : "次";
    }
    const pm = parseInt($("util-pack-max")?.value, 10) || 0;
    if ($("util-pack-max-unit")) {
      $("util-pack-max-unit").textContent = pm === 0 ? "个 (开完)" : "个";
    }
  }

  function syncUtilScopeUi() {
    const isQueue = state.utilRunScope === "queue";
    syncSegmentedControl("seg-util-scope", isQueue ? "queue" : "current");
    syncSegmentedControl("seg-util-multi", state.utilConcurrentMulti ? "concurrent" : "seq");
    if ($("util-single-env")) $("util-single-env").style.display = isQueue ? "none" : "grid";
    if ($("util-queue-env")) $("util-queue-env").style.display = isQueue ? "flex" : "none";
    updateQueueBadge();
  }

  function setUtilControlsLocked(locked) {
    const ids = [
      "util-emu", "btn-util-refresh-emu", "util-srv", "btn-util-scan", "btn-util-manage-srv",
      "util-acc", "btn-util-manage-acc", "btn-util-batch", "btn-util-queue-acc",
      "util-post-action", "util-lucky-max", "util-lucky-reserve",
      "util-pack-max", "util-pack-reserve",
    ];
    ids.forEach((id) => {
      const el = $(id);
      if (el) el.disabled = locked;
    });
    [
      "#seg-util-scope .seg-btn",
      "#seg-util-multi .seg-btn",
      "#seg-util-lucky-close .seg-btn",
      "#seg-util-pack-target .seg-btn",
      "#seg-util-pack-close .seg-btn",
    ].forEach((sel) => {
      document.querySelectorAll(sel).forEach((b) => { b.disabled = locked; });
    });
  }

  function renderUtilStats(running, st, previewUrl) {
    state.utilRunning = !!running;
    if (st && st.utility_task) {
      state.utilActiveTask = st.utility_task;
    } else if (!running) {
      state.utilActiveTask = "";
    }
    if (state.lastUtilRunningUi !== state.utilRunning || state.lastUtilTaskUi !== state.utilActiveTask) {
      state.lastUtilRunningUi = state.utilRunning;
      state.lastUtilTaskUi = state.utilActiveTask;
      const dot = $("nav-dot-util");
      if (dot) dot.classList.toggle("on", state.utilRunning);
      syncTitlebarLivePill();
      setUtilControlsLocked(state.utilRunning);

      const luckyBtn = $("btn-util-lucky");
      const packBtn = $("btn-util-pack");
      const luckyRunning = state.utilRunning && state.utilActiveTask === "lucky_star";
      const packRunning = state.utilRunning && state.utilActiveTask === "treasure_pack";

      if (luckyBtn) {
        luckyBtn.disabled = packRunning;
        luckyBtn.className = luckyRunning ? "btn btn-danger btn-tool-go" : "btn btn-primary btn-tool-go";
        luckyBtn.innerHTML = luckyRunning
          ? `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg> 停止抽幸运星`
          : `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg> 开始抽幸运星`;
      }
      if (packBtn) {
        packBtn.disabled = luckyRunning;
        packBtn.className = packRunning ? "btn btn-danger btn-tool-go" : "btn btn-primary btn-tool-go";
        packBtn.innerHTML = packRunning
          ? `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><rect x="6" y="6" width="12" height="12" rx="1.5"/></svg> 停止开宝物礼包`
          : `<svg viewBox="0 0 24 24" fill="currentColor" stroke="none"><polygon points="6 4 20 12 6 20 6 4"/></svg> 开始开宝物礼包`;
      }
    }

    if (st) {
      const lbl = $("util-state-label");
      lbl.textContent = st.state_label || (running ? "运行中" : "待命中");
      lbl.className = "monitor-state" + (st.state === "ERROR" ? " error" : (running ? " running" : ""));
      if (st.detail) $("util-detail").textContent = st.detail;
      $("util-m-time").textContent = fmtTime(st.elapsed_secs);
      $("util-k-done").textContent = String(st.utility_done || 0);
      $("util-k-rem").textContent = st.utility_remaining != null ? String(st.utility_remaining) : "--";
      $("util-k-acc").textContent = String(st.utility_accounts_done || 0);
      $("util-k-spec").textContent = String(st.utility_special_hits || 0);
    } else if (!running) {
      $("util-state-label").textContent = "待命中";
      $("util-state-label").className = "monitor-state";
    }
    setPreviewImage("util-preview-box", "实用工具实时画面", previewUrl);
  }

  const MAX_CONSOLE_LINES = 300;
  const consoleBuffers = new Map();
  const consoleDirty = new Set();
  let consoleRafId = 0;

  function flushConsoles() {
    consoleRafId = 0;
    for (const elId of consoleDirty) {
      const el = $(elId);
      const buf = consoleBuffers.get(elId);
      if (el && buf) {
        el.textContent = buf.join("\n");
        el.scrollTop = el.scrollHeight;
      }
    }
    consoleDirty.clear();
  }

  function appendConsoleLine(elId, line) {
    let buf = consoleBuffers.get(elId);
    if (!buf) {
      buf = [];
      consoleBuffers.set(elId, buf);
    }
    buf.push(line);
    if (buf.length > MAX_CONSOLE_LINES) {
      buf.splice(0, buf.length - MAX_CONSOLE_LINES);
    }
    consoleDirty.add(elId);
    if (!consoleRafId) {
      consoleRafId = requestAnimationFrame(flushConsoles);
    }
  }

  function clearConsole(elId) {
    consoleBuffers.set(elId, []);
    consoleDirty.delete(elId);
    const el = $(elId);
    if (el) el.textContent = "";
  }

  // ==================== Modal Helpers ====================
  function openModal(id) { $(id).classList.add("open"); }
  function closeAllModals() {
    document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.remove("open"));
  }

  // ==================== Modal 1: Settings ====================
  function updateSettingsScaleInfo() {
    if (!state.config) return;
    const prof = activeProfile();
    const ups = prof ? prof.params.units_per_screen : 12;
    const kw = prof ? prof.params.wind_accel : 0.0068;
    const cm = $("set-capture-mode").value || state.config.capture_mode || "auto";
    const srcName = cm === "adb" ? "ADB 原生帧缓冲" : (cm === "manual" ? "手动框选 (F3)" : "自动寻窗");
    const reg = state.config.game_region;
    const regTxt = (cm === "manual" && Array.isArray(reg) && reg.length === 4)
      ? `${srcName} (${reg[2]}×${reg[3]} @ ${reg[0]},${reg[1]})`
      : srcName;
    $("set-scale-info").textContent = `${regTxt} | 1屏=${ups}距 | 风力 k_w=${kw.toFixed(5)}`;

    const isAdb = cm === "adb";
    $("set-adb-serial").disabled = !isAdb;
    $("btn-probe-adb").disabled = !isAdb;
  }

  function openSettingsModal() {
    if (!state.config) return;
    const cfg = state.config;
    const prof = activeProfile();
    $("set-profile").value = cfg.active_profile;
    const ups = Math.round(prof ? prof.params.units_per_screen : 12);
    $("set-ups").value = ups === 12 ? "12" : (ups <= 10 ? "10" : "20");
    $("set-ang-min").value = Math.round(cfg.angle_min || 10);
    $("set-ang-max").value = Math.round(cfg.angle_max || 85);
    syncSegmentedControl("seg-set-hk", cfg.global_hotkeys ? "on" : "off");
    syncSegmentedControl("seg-set-hud", cfg.auto_mini_hud ? "on" : "off");
    syncSegmentedControl("seg-set-record", cfg.record_matches ? "on" : "off");
    $("set-capture-mode").value = cfg.capture_mode || "auto";
    if (cfg.farm_device_serial) {
      const sel = $("set-adb-serial");
      if (!Array.from(sel.options).some((o) => o.value === cfg.farm_device_serial)) {
        const opt = document.createElement("option");
        opt.value = cfg.farm_device_serial;
        opt.textContent = cfg.farm_device_serial;
        sel.appendChild(opt);
      }
      sel.value = cfg.farm_device_serial;
    }
    updateSettingsScaleInfo();
    openModal("modal-settings");
  }

  // ==================== Modal 2: Accounts Vault ====================
  function renderAccountsTable() {
    const tbody = $("tbody-accounts");
    if (state.accounts.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--ink-3);">尚未保存账号，请在下方表单添加</td></tr>`;
      return;
    }
    tbody.innerHTML = state.accounts.map((a) => {
      const srv = state.servers.find((s) => s.server_id === a.server_id);
      const srvName = srv ? srv.name : a.server_id;
      const quota = serverQuota(srv, a);
      const sel = a.account_id === state.selectedAccountId ? "selected" : "";
      return `
      <tr data-acc-id="${escHtml(a.account_id)}" class="${sel}">
        <td style="text-align:center;">${a.enabled ? "✓" : "○"}</td>
        <td>${escHtml(srvName)}</td>
        <td><strong>${escHtml(a.username)}</strong></td>
        <td>${escHtml(a.remark || "")}</td>
        <td>${a.has_password ? "已存密文" : "未设密码"}</td>
        <td>${a.completed_today}/${quota}局 · 签${a.signin_stage_today}/2</td>
      </tr>`;
    }).join("");

    tbody.querySelectorAll("tr[data-acc-id]").forEach((tr) => {
      tr.addEventListener("click", () => {
        state.selectedAccountId = tr.dataset.accId;
        const acc = state.accounts.find((a) => a.account_id === state.selectedAccountId);
        if (!acc) return;
        $("va-srv").value = acc.server_id;
        $("va-user").value = acc.username;
        $("va-pass").value = "";
        $("va-remark").value = acc.remark || "";
        $("va-quota").value = acc.daily_target_override || 0;
        syncSegmentedControl("seg-va-enabled", acc.enabled ? "on" : "off");
        renderAccountsTable();
      });
    });
  }

  function openAccountsModal(initialServerId) {
    if (initialServerId && state.servers.some((s) => s.server_id === initialServerId)) {
      $("va-srv").value = initialServerId;
    }
    renderAccountsTable();
    openModal("modal-accounts");
  }

  // ==================== Modal 3: Server Registry ====================
  function populateServerModalPicker(selectId) {
    const picker = $("sv-picker");
    picker.innerHTML = state.servers.map((s) => {
      const tag = s.builtin ? "内置" : "扩展";
      return `<option value="${escHtml(s.server_id)}">[${tag}] ${escHtml(s.name)} (${escHtml(s.package_name)})</option>`;
    }).join("");
    if (selectId && state.servers.some((s) => s.server_id === selectId)) {
      picker.value = selectId;
    }
    loadSelectedServerIntoForm();
  }

  function loadSelectedServerIntoForm() {
    const sid = $("sv-picker").value;
    const srv = state.servers.find((s) => s.server_id === sid);
    if (!srv) return;
    $("sv-id").value = srv.server_id;
    $("sv-id").readOnly = !!srv.builtin;
    $("sv-name").value = srv.name;
    $("sv-pkg").value = srv.package_name;
    $("sv-comp").value = srv.launcher_component || "";
    $("sv-quota").value = srv.daily_match_quota ?? 15;
    $("sv-drop").value = srv.drop_summary || "";
    $("btn-sv-del").disabled = !!srv.builtin;

    const eqKeys = new Set((srv.required_equipments || []).filter((r) => r.enabled).map((r) => r.key));
    setChip("chip-sv-chalice", eqKeys.has("forbidden_blood_chalice"));
    setChip("chip-sv-handheld", eqKeys.has("handheld_weapon"));
    setChip("chip-sv-monocle", eqKeys.has("monocle_lens"));
    setChip("chip-sv-azure", eqKeys.has("azure_star"));
    const std = new Set(["forbidden_blood_chalice", "handheld_weapon", "monocle_lens", "azure_star"]);
    state.selectedServerCustomRules = (srv.required_equipments || []).filter((r) => !std.has(r.key));
    renderCustomEquipChips();
  }

  function renderCustomEquipChips() {
    const wrap = $("sv-custom-eq-wrap");
    if (!wrap) return;
    if (!state.selectedServerCustomRules || state.selectedServerCustomRules.length === 0) {
      wrap.textContent = "附加新服专属装备模板：无";
      return;
    }
    wrap.innerHTML = `<span>附加新服专属装备模板：</span>` +
      state.selectedServerCustomRules.map((r, idx) =>
        `<span class="custom-eq-chip">${escHtml(r.label)} <button data-rm-ceq="${idx}" title="移除该模板">×</button></span>`
      ).join("");
    wrap.querySelectorAll("button[data-rm-ceq]").forEach((b) => {
      b.addEventListener("click", () => {
        state.selectedServerCustomRules.splice(parseInt(b.dataset.rmCeq, 10), 1);
        renderCustomEquipChips();
      });
    });
  }

  function openServersModal(initialServerId) {
    const unregBar = $("sv-unreg-bar");
    if (state.unregisteredPackages.length > 0) {
      unregBar.style.display = "flex";
      $("sv-unreg-sel").innerHTML = state.unregisteredPackages
        .map((p) => `<option value="${escHtml(p)}">${escHtml(p)}</option>`)
        .join("");
    } else {
      unregBar.style.display = "none";
    }
    populateServerModalPicker(initialServerId);
    openModal("modal-servers");
  }

  // ==================== Modal 4: Batch Queue ====================
  function updateQueueBadge() {
    const badge = $("lbl-afk-queue-badge");
    if (state.batchJobs.length > 0) {
      badge.style.display = "inline-block";
      badge.textContent = `已配置队列：${state.batchJobs.length} 个任务`;
    } else {
      badge.style.display = "none";
    }
    const uBadge = $("lbl-util-queue-badge");
    const uSum = $("util-queue-summary");
    if (uBadge) {
      if (state.utilRunScope === "queue" && state.batchJobs.length > 0) {
        uBadge.style.display = "inline-block";
        uBadge.textContent = `队列：${state.batchJobs.length} 个账号`;
      } else {
        uBadge.style.display = "none";
      }
    }
    if (uSum) {
      if (state.batchJobs.length === 0) {
        uSum.textContent = "尚未配置队列：点击上方【配置多账号 / 多开轮刷队列】导入账号，选好后点击下方【开始抽幸运星】或【开始开宝物礼包】即可轮跑。";
      } else {
        const preview = state.batchJobs.slice(0, 4).map((j) => {
          const acc = state.accounts.find((a) => a.account_id === j.account_id);
          return `[实例${j.emulator_index}] ${acc ? acc.display_label : (j.account_id || "当前号")}`;
        }).join(" → ");
        const more = state.batchJobs.length > 4 ? ` 等共 ${state.batchJobs.length} 项` : `（共 ${state.batchJobs.length} 项）`;
        uSum.textContent = `当前队列：${preview}${more}`;
      }
    }
  }

  function renderBatchTable() {
    const tbody = $("tbody-batch");
    if (state.batchJobs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--ink-3);">队列为空，可点击上方快捷导入或下方逐条添加</td></tr>`;
      updateQueueBadge();
      return;
    }
    tbody.innerHTML = state.batchJobs.map((j, idx) => {
      const srv = state.servers.find((s) => s.server_id === j.server_id);
      const acc = state.accounts.find((a) => a.account_id === j.account_id);
      const rem = accountRemaining(srv, acc);
      return `
      <tr>
        <td>实例 [${j.emulator_index}]</td>
        <td>${escHtml(srv ? srv.name : j.server_id)}</td>
        <td>${escHtml(acc ? acc.display_label : j.account_id || "当前号")}</td>
        <td>剩 ${rem} 局</td>
        <td><button class="btn btn-sm" data-rm-batch="${idx}">删</button></td>
      </tr>`;
    }).join("");
    tbody.querySelectorAll("button[data-rm-batch]").forEach((b) => {
      b.addEventListener("click", () => {
        state.batchJobs.splice(parseInt(b.dataset.rmBatch, 10), 1);
        renderBatchTable();
      });
    });
    updateQueueBadge();
  }

  function openBatchModal(caller = "afk") {
    state.batchModalCaller = caller;
    const instSel = $("batch-inst");
    if (state.emulators.length > 0) {
      instSel.innerHTML = state.emulators
        .map((e) => `<option value="${e.index}">${escHtml(e.display_label)}</option>`)
        .join("");
    } else {
      instSel.innerHTML = [0, 1, 2, 3]
        .map((i) => `<option value="${i}">[${i}] 雷电模拟器-${i}</option>`)
        .join("");
    }
    $("batch-acc").innerHTML = state.accounts.map((a) => {
      const srv = state.servers.find((s) => s.server_id === a.server_id);
      const sname = srv ? srv.name : a.server_id;
      return `<option value="${escHtml(a.account_id)}">[${escHtml(sname)}] ${escHtml(a.display_label)}</option>`;
    }).join("");
    const batchConcurrent = caller === "util"
      ? !!state.utilConcurrentMulti
      : !!state.config?.auto_concurrent_multi;
    syncSegmentedControl("seg-batch-multi", batchConcurrent ? "concurrent" : "seq");
    if ($("btn-batch-run")) {
      $("btn-batch-run").textContent = caller === "util" ? "保存队列并返回" : "立即启动队列";
    }
    renderBatchTable();
    openModal("modal-batch");
  }

  // ==================== Config Sync ====================
  function syncConfigToUi(cfg) {
    state.config = cfg;
    fillProfileSelects();
    syncOntopButton(cfg.always_on_top);
    $("sel-capture-mode").value = cfg.capture_mode || "auto";
    $("sel-live-team").value = cfg.self_team || "blue";

    // PvP controls (segmented controls & tactile pill chips)
    $("pvp-max-matches").value = cfg.pvp_max_matches ?? 1;
    syncPvpMaxUnit();
    syncSegmentedControl("seg-pvp-autostart", cfg.pvp_auto_start_room ? "auto" : "manual");
    setChip("chip-pvp-boot", !!cfg.pvp_auto_boot);
    setChip("chip-pvp-login", !!cfg.pvp_auto_login);
    setChip("chip-pvp-room", !!cfg.pvp_auto_room);
    setChip("chip-pvp-watchdog", !!cfg.pvp_watchdog);
    syncPvpLaunchSegFromChips();
    $("pvp-post-action").value = cfg.pvp_post_action || "none";
    $("pvp-tactic").value = cfg.pvp_tactic || "smart_siege";
    syncSegmentedControl("seg-pvp-tactic", $("pvp-tactic").value);
    const ultMode = !cfg.pvp_use_ult
      ? "off"
      : (cfg.pvp_ult_pierces_terrain ? "pierce" : "break_first");
    syncSegmentedControl("seg-pvp-ult-mode", ultMode);
    setChip("chip-pvp-slope-walk", !!cfg.pvp_allow_slope_walk);
    setChip("chip-pvp-flight", !!cfg.pvp_allow_flight_escape);
    setChip("chip-pvp-props", !!cfg.pvp_use_props);
    if ($("pvp-crater-mode")) {
      $("pvp-crater-mode").value = cfg.pvp_weapon_crater_mode || "auto";
    }
    setChip("chip-pvp-flip", !!cfg.pvp_quick_flip);
    setChip("chip-pvp-popups", !!cfg.pvp_auto_popups);

    // AFK controls (segmented controls & tactile pill chips)
    setChip("chip-afk-boot", !!cfg.auto_boot_emulator);
    setChip("chip-afk-login", !!cfg.auto_launch_login);
    setChip("chip-afk-signin", !!cfg.auto_daily_signin);
    setChip("chip-afk-loadout", !!cfg.auto_verify_loadout);
    setChip("chip-afk-room", !!cfg.auto_enter_room);
    setChip("chip-afk-watchdog", !!cfg.auto_watchdog);
    syncAfkLaunchSegFromChips();
    syncSegmentedControl("seg-afk-quota-mode", cfg.auto_respect_quota ? "quota" : "manual");
    $("afk-post-action").value = cfg.auto_post_action || "none";
    syncSegmentedControl("seg-afk-sniper", cfg.farm_use_sniper ? "on" : "off");
    $("afk-turn-action").value = cfg.farm_afk_turn_action || "self_damage";
    syncSegmentedControl("seg-afk-action", $("afk-turn-action").value);
    $("afk-buff-taps").value = cfg.farm_self_buff_taps ?? 2;
    $("afk-hold-ms").value = cfg.farm_self_fire_hold_ms ?? 65;
    $("afk-move-ms").value = cfg.farm_self_move_ms ?? 240;
    $("afk-max-matches").value = cfg.farm_max_matches ?? 0;
    setChip("chip-afk-flip", !!cfg.farm_quick_flip);
    setChip("chip-afk-popups", !!cfg.farm_auto_popups);

    syncAfkStrategyInputs();
    syncAfkMatchLimitUi();

    // City Utility controls (zero-checkbox segmented & button state)
    state.utilRunScope = cfg.util_run_scope === "queue" ? "queue" : "current";
    state.utilConcurrentMulti = !!cfg.util_concurrent_multi;
    state.utilLuckyClose = cfg.util_lucky_close_on_finish !== false;
    state.utilPackTarget = cfg.util_pack_target || "both";
    state.utilPackClose = cfg.util_pack_close_on_finish !== false;
    if ($("util-lucky-max")) $("util-lucky-max").value = cfg.util_lucky_max_draws ?? 0;
    if ($("util-lucky-reserve")) $("util-lucky-reserve").value = cfg.util_lucky_reserve ?? 0;
    if ($("util-pack-max")) $("util-pack-max").value = cfg.util_pack_max_opens ?? 0;
    if ($("util-pack-reserve")) $("util-pack-reserve").value = cfg.util_pack_reserve ?? 0;
    if ($("util-post-action")) $("util-post-action").value = cfg.util_post_action || "none";
    syncSegmentedControl("seg-util-lucky-close", state.utilLuckyClose ? "close" : "stay");
    syncSegmentedControl("seg-util-pack-target", state.utilPackTarget);
    syncSegmentedControl("seg-util-pack-close", state.utilPackClose ? "close" : "stay");
    syncUtilUnits();
    syncUtilScopeUi();
  }

  async function savePartialConfig(mutator) {
    if (!state.config) return;
    const next = structuredClone(state.config);
    mutator(next);
    state.config = await invoke("save_app_config", { config: next });
    syncConfigToUi(state.config);
  }

  async function refreshEmulators() {
    state.emulators = await invoke("list_emulator_instances");
    fillEmulatorSelects();
    showToast(`已扫描模拟器实例: ${state.emulators.length} 个`);
  }

  // ==================== Custom Titlebar & Event Bindings ====================
  ["btn-win-min", "btn-win-max", "btn-win-close"].forEach((id) => {
    const el = $(id);
    if (el) el.addEventListener("mousedown", (e) => e.stopPropagation());
  });
  $("btn-win-min")?.addEventListener("click", () => invoke("main_win_minimize"));
  $("btn-win-max")?.addEventListener("click", () => invoke("main_win_toggle_maximize"));
  $("btn-win-close")?.addEventListener("click", () => invoke("main_win_close"));
  $("custom-titlebar")?.addEventListener("dblclick", (e) => {
    if (!e.target.closest("button")) invoke("main_win_toggle_maximize");
  });

  // Segmented pill & tactile chip bindings for PvP, AFK & Modals
  bindSeg("seg-pvp-autostart", () => state.pvpRunning);
  bindSeg("seg-pvp-launch", () => state.pvpRunning, (val) => {
    const isFull = val === "full";
    setChip("chip-pvp-boot", isFull);
    setChip("chip-pvp-login", isFull);
    setChip("chip-pvp-room", isFull);
    if (isFull) setChip("chip-pvp-watchdog", true);
  });
  bindChip("chip-pvp-boot", () => state.pvpRunning, syncPvpLaunchSegFromChips);
  bindChip("chip-pvp-login", () => state.pvpRunning, syncPvpLaunchSegFromChips);
  bindChip("chip-pvp-room", () => state.pvpRunning, syncPvpLaunchSegFromChips);
  bindChip("chip-pvp-watchdog", () => state.pvpRunning);
  bindSeg("seg-pvp-tactic", () => state.pvpRunning, (val) => {
    $("pvp-tactic").value = val;
  });
  bindSeg("seg-pvp-ult-mode", () => state.pvpRunning);
  bindChip("chip-pvp-slope-walk", () => state.pvpRunning);
  bindChip("chip-pvp-flight", () => state.pvpRunning);
  bindChip("chip-pvp-props", () => state.pvpRunning);
  bindChip("chip-pvp-popups", () => state.pvpRunning);
  bindChip("chip-pvp-flip", () => state.pvpRunning);

  bindSeg("seg-afk-launch", () => state.afkRunning, (val) => {
    const isFull = val === "full";
    setChip("chip-afk-boot", isFull);
    setChip("chip-afk-login", isFull);
    if (isFull) {
      setChip("chip-afk-room", true);
      setChip("chip-afk-watchdog", true);
    }
  });
  bindSeg("seg-afk-quota-mode", () => state.afkRunning, syncAfkMatchLimitUi);
  bindChip("chip-afk-boot", () => state.afkRunning, syncAfkLaunchSegFromChips);
  bindChip("chip-afk-login", () => state.afkRunning, syncAfkLaunchSegFromChips);
  bindChip("chip-afk-signin", () => state.afkRunning);
  bindChip("chip-afk-loadout", () => state.afkRunning);
  bindChip("chip-afk-room", () => state.afkRunning);
  bindChip("chip-afk-watchdog", () => state.afkRunning);
  bindSeg("seg-afk-sniper", () => state.afkRunning, syncAfkStrategyInputs);
  bindSeg("seg-afk-action", () => state.afkRunning, (val) => {
    $("afk-turn-action").value = val;
    syncAfkStrategyInputs();
  });
  bindChip("chip-afk-popups", () => state.afkRunning);
  bindChip("chip-afk-flip", () => state.afkRunning);

  // Modal segmented controls & server equipment chips
  bindSeg("seg-set-hk", null);
  bindSeg("seg-set-hud", null);
  bindSeg("seg-set-record", null);
  bindSeg("seg-va-enabled", null);
  bindSeg("seg-batch-multi", null);
  bindChip("chip-sv-chalice", null);
  bindChip("chip-sv-handheld", null);
  bindChip("chip-sv-monocle", null);
  bindChip("chip-sv-azure", null);

  document.querySelectorAll(".tab-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const tab = btn.dataset.tab;
      state.activeTab = tab;
      document.querySelectorAll(".tab-btn").forEach((b) => b.classList.toggle("active", b === btn));
      document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("active", p.id === `tab-${tab}`));
      await invoke("set_active_tab", { tab });
      if (tab === "assist") drawTrajectoryCanvas();
    });
  });

  // Top bar utilities
  $("btn-hud").addEventListener("click", async () => {
    try {
      const vis = await invoke("toggle_mini_hud", { show: null });
      syncHudButton(vis);
    } catch (err) {
      showToast(`浮窗切换失败: ${err}`, 3500);
    }
  });

  async function exportFeedback() {
    showToast("正在生成脱敏反馈压缩包...");
    try {
      const res = await invoke("export_feedback_zip", { reveal: true });
      const kb = (res.size_bytes / 1024).toFixed(1);
      showToast(`已生成脱敏反馈包 (${kb} KB，含 ${res.file_count} 个文件)`, 4200);
    } catch (err) {
      showToast(`导出失败: ${err}`, 4000);
    }
  }
  $("btn-feedback").addEventListener("click", exportFeedback);
  $("btn-set-feedback").addEventListener("click", exportFeedback);
  $("btn-settings").addEventListener("click", openSettingsModal);
  $("btn-ontop").addEventListener("click", async () => {
    const nextOn = !state.config?.always_on_top;
    await savePartialConfig((c) => { c.always_on_top = nextOn; });
  });

  document.querySelectorAll(".close-modal").forEach((b) =>
    b.addEventListener("click", closeAllModals)
  );

  // Tab 1 bindings
  document.querySelectorAll("#tier-cards .tier-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedTierIdx = parseInt(card.dataset.tier, 10) || 0;
      renderTierCards(state.lastTiers);
    });
  });

  $("num-dx").addEventListener("input", scheduleManual);
  $("num-dy").addEventListener("input", scheduleManual);
  $("btn-facing").addEventListener("click", () => {
    state.facing = state.facing > 0 ? -1 : 1;
    scheduleManual();
  });
  $("btn-w-left").addEventListener("click", () => {
    state.windDir = -1;
    if (state.windMag < 0.05) {
      state.windMag = 1.0;
      $("num-wind-mag").value = "1.0";
    }
    scheduleManual();
  });
  $("btn-w-zero").addEventListener("click", () => {
    state.windDir = 0;
    state.windMag = 0.0;
    $("num-wind-mag").value = "0.0";
    scheduleManual();
  });
  $("btn-w-right").addEventListener("click", () => {
    state.windDir = 1;
    if (state.windMag < 0.05) {
      state.windMag = 1.0;
      $("num-wind-mag").value = "1.0";
    }
    scheduleManual();
  });
  $("num-wind-mag").addEventListener("input", () => {
    state.windMag = Math.max(0, Math.min(12, parseFloat($("num-wind-mag").value) || 0));
    if (state.windMag >= 0.05 && state.windDir === 0) state.windDir = 1;
    if (state.windMag < 0.05) state.windDir = 0;
    scheduleManual();
  });

  $("rng-angle").addEventListener("input", () => setCustomAngle(parseFloat($("rng-angle").value) || 65, true));
  $("num-angle").addEventListener("input", () => setCustomAngle(parseFloat($("num-angle").value) || 65, true));
  document.querySelectorAll(".quick-ang").forEach((b) => {
    b.addEventListener("click", () => setCustomAngle(parseFloat(b.dataset.angle), true));
  });
  $("btn-quick-high").addEventListener("click", () => {
    const highTier = state.lastTiers[0];
    setCustomAngle(highTier ? highTier.angle_deg : 80, true);
  });
  $("btn-sync-dial").addEventListener("click", () => {
    if (state.liveDialAngle != null) {
      setCustomAngle(state.liveDialAngle, false);
      showToast(`已将角度滑块同步为游戏内角盘 ${Math.round(state.liveDialAngle)}°`);
    }
  });

  $("sel-quick-profile").addEventListener("change", async () => {
    const val = $("sel-quick-profile").value;
    await savePartialConfig((c) => { c.active_profile = val; });
    recalcManual();
  });

  $("btn-live-toggle").addEventListener("click", async () => {
    const on = await invoke("toggle_live_assist", { enable: null });
    state.liveRunning = on;
    const snap = await invoke("get_live_snapshot");
    applyLivePayload(snap);
  });
  $("btn-pick-region").addEventListener("click", async () => {
    try {
      await invoke("open_region_picker");
    } catch (err) {
      showToast(`框选启动失败: ${err}`);
    }
  });
  $("sel-capture-mode").addEventListener("change", async () => {
    const cm = $("sel-capture-mode").value;
    await savePartialConfig((c) => { c.capture_mode = cm; });
    showToast(`采集源已切换为: ${$("sel-capture-mode").selectedOptions[0].textContent}`);
  });
  $("sel-live-team").addEventListener("change", async () => {
    await invoke("set_live_team", { team: $("sel-live-team").value });
  });
  $("btn-cycle-enemy").addEventListener("click", async () => {
    const idx = await invoke("cycle_live_enemy");
    showToast(`已切换锁定敌方序号 #${idx + 1}`);
  });

  $("btn-inline-map").addEventListener("click", () => {
    state.inlineMapVisible = !state.inlineMapVisible;
    $("btn-inline-map").classList.toggle("active", state.inlineMapVisible);
    if (state.liveRunning && state.lastMinimapUrl) {
      $("live-minimap-row").style.display = state.inlineMapVisible ? "flex" : "none";
    }
  });

  $("btn-avoid-obstacle").addEventListener("click", () => {
    const idx = (state.lastTiers || []).findIndex((t) => !t.blocked && !t.out_of_sector);
    if (idx < 0) return;
    state.selectedTierIdx = idx;
    const t = state.lastTiers[idx];
    setCustomAngle(t.angle_deg, false);
    renderTierCards(state.lastTiers);
    showToast(`已避障切换至 ${t.tier_name} ${Math.round(t.angle_deg)}° (力度 ${t.force.toFixed(1)})`);
  });

  // Canvas offline screenshot paste / import / 1-screen ruler / clear / drag
  function loadFileAsBackdrop(file, label) {
    if (!file) return;
    const reader = new FileReader();
    reader.onload = () => loadBackdropDataUrl(String(reader.result || ""), label);
    reader.readAsDataURL(file);
  }

  $("btn-paste-img").addEventListener("click", async () => {
    try {
      if (navigator.clipboard && navigator.clipboard.read) {
        const items = await navigator.clipboard.read();
        for (const item of items) {
          const imgType = item.types.find((t) => t.startsWith("image/"));
          if (imgType) {
            const blob = await item.getType(imgType);
            loadFileAsBackdrop(blob, "已粘贴剪贴板截图，左键拖我方、右键点敌方");
            return;
          }
        }
        showToast("剪贴板中未检测到图片，请先截图后再粘贴");
        return;
      }
    } catch (_) {}
    showToast("请直接按 Ctrl+V 粘贴截图，或点击右侧【导入图片】");
  });

  window.addEventListener("paste", (ev) => {
    if (state.activeTab !== "assist") return;
    const items = ev.clipboardData?.items;
    if (!items) return;
    for (const it of items) {
      if (it.type && it.type.startsWith("image/")) {
        const f = it.getAsFile();
        if (f) {
          ev.preventDefault();
          loadFileAsBackdrop(f, "已通过 Ctrl+V 载入截图，左键拖我方、右键点敌方");
        }
        return;
      }
    }
  });

  $("btn-import-img").addEventListener("click", () => $("file-import-img").click());
  $("file-import-img").addEventListener("change", (ev) => {
    const f = ev.target.files?.[0];
    if (f) loadFileAsBackdrop(f, `已导入截图 ${f.name}`);
    ev.target.value = "";
  });

  $("btn-canvas-ruler").addEventListener("click", () => {
    if (!state.bgImage) {
      showToast("请先粘贴或导入一张游戏截图，再在图上拉 1 屏标尺");
      return;
    }
    state.canvasMode = state.canvasMode === "ruler" ? "auto" : "ruler";
    state.rulerP1 = null;
    state.rulerP2 = null;
    updateCanvasHint();
    drawTrajectoryCanvas();
  });

  $("btn-clear-bg").addEventListener("click", () => {
    state.bgImage = null;
    state.bgSelfPx = null;
    state.bgEnemyPx = null;
    state.canvasMode = "auto";
    state.rulerP1 = null;
    state.rulerP2 = null;
    updateCanvasHint();
    drawTrajectoryCanvas();
    showToast("已清空底图，恢复坐标网格视图");
  });

  window.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape" && state.canvasMode === "ruler") {
      state.canvasMode = "auto";
      state.rulerP1 = null;
      state.rulerP2 = null;
      updateCanvasHint();
      drawTrajectoryCanvas();
    }
  });

  const trajCanvas = $("traj-canvas");
  trajCanvas.addEventListener("contextmenu", (ev) => ev.preventDefault());
  trajCanvas.addEventListener("mousedown", (ev) => {
    const r = trajCanvas.getBoundingClientRect();
    const cx = ev.clientX - r.left;
    const cy = ev.clientY - r.top;

    if (state.bgImage && state.bgSelfPx && state.bgEnemyPx) {
      const imgRect = bgImageDrawRect(r.width, r.height);
      const imgPt = canvasToImg(cx, cy, imgRect);
      if (state.canvasMode === "ruler" && ev.button === 0) {
        state.canvasDragging = "ruler";
        state.rulerP1 = imgPt;
        state.rulerP2 = imgPt;
        drawTrajectoryCanvas();
        return;
      }
      if (ev.button === 2) {
        state.bgEnemyPx = imgPt;
        state.canvasDragging = "enemy";
        syncGeometryFromBackdrop();
        drawTrajectoryCanvas();
        return;
      }
      if (ev.button === 0) {
        const sc = imgToCanvas(state.bgSelfPx, imgRect);
        const ec = imgToCanvas(state.bgEnemyPx, imgRect);
        if (Math.hypot(cx - ec.x, cy - ec.y) <= 18) {
          state.canvasDragging = "enemy";
        } else if (Math.hypot(cx - sc.x, cy - sc.y) <= 18) {
          state.canvasDragging = "self";
        } else {
          state.bgSelfPx = imgPt;
          state.canvasDragging = "self";
          syncGeometryFromBackdrop();
        }
        drawTrajectoryCanvas();
      }
      return;
    }

    // Coordinate grid mode: drag red enemy dot directly
    if (ev.button === 0 && !state.liveRunning && state.lastGridMap) {
      const gm = state.lastGridMap;
      const ex = gm.padL + (state.lastDx / Math.max(0.5, gm.maxX)) * gm.plotW;
      const ey = gm.padT + ((gm.maxY - state.lastDy) / Math.max(0.5, gm.maxY - gm.minY)) * gm.plotH;
      if (Math.hypot(cx - ex, cy - ey) <= 22) {
        state.canvasDragging = "grid-enemy";
      }
    }
  });

  window.addEventListener("mousemove", (ev) => {
    if (!state.canvasDragging) return;
    const r = trajCanvas.getBoundingClientRect();
    const cx = ev.clientX - r.left;
    const cy = ev.clientY - r.top;

    if (state.bgImage && state.bgSelfPx && state.bgEnemyPx) {
      const imgRect = bgImageDrawRect(r.width, r.height);
      const imgPt = canvasToImg(cx, cy, imgRect);
      if (state.canvasDragging === "ruler") {
        state.rulerP2 = imgPt;
      } else if (state.canvasDragging === "self") {
        state.bgSelfPx = imgPt;
        syncGeometryFromBackdrop();
      } else if (state.canvasDragging === "enemy") {
        state.bgEnemyPx = imgPt;
        syncGeometryFromBackdrop();
      }
      drawTrajectoryCanvas();
      return;
    }

    if (state.canvasDragging === "grid-enemy" && state.lastGridMap) {
      const gm = state.lastGridMap;
      const wx = Math.max(0.5, Math.min(35, ((cx - gm.padL) / Math.max(1, gm.plotW)) * gm.maxX));
      const wy = Math.max(-15, Math.min(15, gm.maxY - ((cy - gm.padT) / Math.max(1, gm.plotH)) * (gm.maxY - gm.minY)));
      $("num-dx").value = wx.toFixed(1);
      $("num-dy").value = wy.toFixed(1);
      scheduleManual();
    }
  });

  window.addEventListener("mouseup", async () => {
    if (!state.canvasDragging) return;
    const mode = state.canvasDragging;
    state.canvasDragging = null;
    if (mode === "ruler" && state.rulerP1 && state.rulerP2) {
      const pxDist = Math.hypot(state.rulerP2.x - state.rulerP1.x, state.rulerP2.y - state.rulerP1.y);
      state.canvasMode = "auto";
      state.rulerP1 = null;
      state.rulerP2 = null;
      if (pxDist >= 40) {
        state.bgPxPerScreen = pxDist;
        await savePartialConfig((c) => { c.calibrated_screen_px = Math.round(pxDist); });
        syncGeometryFromBackdrop();
        showToast(`1 屏像素尺已标定为 ${Math.round(pxDist)} px`);
      } else {
        showToast("拉尺过短（需 ≥ 40px），已取消标定");
      }
      updateCanvasHint();
      drawTrajectoryCanvas();
    }
  });

  // Modal 1: Settings bindings
  $("set-capture-mode").addEventListener("change", updateSettingsScaleInfo);
  $("set-profile").addEventListener("change", () => {
    const prof = state.config?.profiles.find((p) => p.name === $("set-profile").value);
    if (prof) {
      const ups = Math.round(prof.params.units_per_screen);
      $("set-ups").value = ups === 12 ? "12" : (ups <= 10 ? "10" : "20");
    }
  });
  $("btn-open-datadir").addEventListener("click", () => invoke("open_data_dir"));
  $("btn-probe-adb").addEventListener("click", async () => {
    const devs = await invoke("list_adb_devices", { adbPath: state.config?.farm_adb_path || null });
    const sel = $("set-adb-serial");
    sel.innerHTML = `<option value="">自动连接首个在线模拟器</option>` +
      devs.map((d) => `<option value="${escHtml(d.serial)}">${escHtml(d.display_label)}</option>`).join("");
    showToast(`探测到 ${devs.length} 台在线 ADB 设备`);
  });
  $("btn-save-settings").addEventListener("click", async () => {
    const selProf = $("set-profile").value;
    const upsVal = parseFloat($("set-ups").value) || 12.0;
    await savePartialConfig((c) => {
      c.active_profile = selProf;
      const p = c.profiles.find((x) => x.name === selProf);
      if (p) p.params.units_per_screen = upsVal;
      c.angle_min = parseFloat($("set-ang-min").value) || 10;
      c.angle_max = parseFloat($("set-ang-max").value) || 85;
      c.global_hotkeys = segValue("seg-set-hk", "on") === "on";
      c.auto_mini_hud = segValue("seg-set-hud", "on") === "on";
      c.record_matches = segValue("seg-set-record", "on") === "on";
      c.capture_mode = $("set-capture-mode").value;
      c.farm_device_serial = $("set-adb-serial").value;
    });
    closeAllModals();
    recalcManual();
    showToast("设置已保存");
  });

  // Modal 2: Account Vault bindings
  $("btn-va-save").addEventListener("click", async () => {
    const sid = $("va-srv").value;
    const uname = $("va-user").value.trim();
    const pwd = $("va-pass").value;
    if (!sid || !uname) {
      showToast("请先选择私服并填写游戏账号");
      return;
    }
    const existing = state.accounts.find((a) => a.server_id === sid && a.username === uname);
    if (!existing && !pwd) {
      showToast("新增账号请填写登录密码");
      return;
    }
    try {
      state.accounts = await invoke("upsert_account", {
        req: {
          server_id: sid,
          username: uname,
          password: pwd === "" ? null : pwd,
          remark: $("va-remark").value.trim(),
          enabled: segValue("seg-va-enabled", "on") === "on",
          daily_target_override: parseInt($("va-quota").value, 10) || 0,
        },
      });
      $("va-pass").value = "";
      renderAccountsTable();
      fillPvpAccountSelect($("pvp-acc").value);
      fillAfkAccountSelect($("afk-acc").value);
      fillUtilAccountSelect($("util-acc")?.value);
      showToast("账号已通过 Windows DPAPI 加密保存");
    } catch (err) {
      showToast(String(err), 3500);
    }
  });

  $("btn-va-reset").addEventListener("click", async () => {
    const acc = state.accounts.find((a) => a.account_id === state.selectedAccountId);
    if (!acc) {
      showToast("请先在上方表格选中一个账号");
      return;
    }
    state.accounts = await invoke("reset_account_today", {
      serverId: acc.server_id,
      username: acc.username,
    });
    renderAccountsTable();
    fillPvpAccountSelect($("pvp-acc").value);
    fillAfkAccountSelect($("afk-acc").value);
    fillUtilAccountSelect($("util-acc")?.value);
    showToast(`已清零 ${acc.username} 今日已刷记录`);
  });

  $("btn-va-del").addEventListener("click", async () => {
    if (!state.selectedAccountId) {
      showToast("请先在上方表格选中要删除的账号");
      return;
    }
    state.accounts = await invoke("delete_account", { accountId: state.selectedAccountId });
    state.selectedAccountId = "";
    renderAccountsTable();
    fillPvpAccountSelect("");
    fillAfkAccountSelect("");
    fillUtilAccountSelect("");
    showToast("已删除选中账号");
  });

  // Modal 3: Server Registry bindings
  $("sv-picker").addEventListener("change", loadSelectedServerIntoForm);
  $("btn-sv-new").addEventListener("click", () => {
    $("sv-id").readOnly = false;
    $("sv-id").value = `custom_tnt_${state.servers.length + 1}`;
    $("sv-name").value = "";
    $("sv-pkg").value = "";
    $("sv-comp").value = "";
    $("sv-quota").value = 15;
    $("sv-drop").value = "每日 15 镜片";
    setChip("chip-sv-chalice", true);
    setChip("chip-sv-handheld", true);
    setChip("chip-sv-monocle", true);
    setChip("chip-sv-azure", false);
    state.selectedServerCustomRules = [];
    renderCustomEquipChips();
    $("btn-sv-del").disabled = true;
  });

  $("btn-sv-import-png").addEventListener("click", () => $("file-sv-equip-png").click());
  $("file-sv-equip-png").addEventListener("change", (ev) => {
    const f = ev.target.files?.[0];
    ev.target.value = "";
    if (!f) return;
    const sid = $("sv-id").value.trim() || "custom";
    const reader = new FileReader();
    reader.onload = async () => {
      try {
        const rule = await invoke("import_server_equip_template", {
          serverId: sid,
          filename: f.name,
          pngBase64: String(reader.result || ""),
        });
        const idx = state.selectedServerCustomRules.findIndex((r) => r.key === rule.key);
        if (idx >= 0) state.selectedServerCustomRules[idx] = rule;
        else state.selectedServerCustomRules.push(rule);
        renderCustomEquipChips();
        showToast(`已导入装备图标模板「${rule.label}」，请点击【保存私服配置】生效`);
      } catch (err) {
        showToast(String(err), 3800);
      }
    };
    reader.readAsDataURL(f);
  });

  $("btn-sv-fill-unreg").addEventListener("click", () => {
    const pkg = $("sv-unreg-sel").value;
    if (!pkg) return;
    $("btn-sv-new").click();
    $("sv-pkg").value = pkg;
    const shortName = pkg.split(".").pop() || "new";
    $("sv-id").value = `srv_${shortName}`;
    $("sv-name").value = `新私服 (${shortName})`;
  });

  $("btn-sv-save").addEventListener("click", async () => {
    const sid = $("sv-id").value.trim();
    const name = $("sv-name").value.trim();
    const pkg = $("sv-pkg").value.trim();
    if (!sid || !name || !pkg) {
      showToast("私服标识ID、名称与 APK 包名均不能为空");
      return;
    }
    const rules = [];
    if (isChip("chip-sv-chalice")) {
      rules.push({
        key: "forbidden_blood_chalice",
        label: "禁忌血杯（扣血宝物）",
        slot_category: "talisman",
        enabled: true,
        template_relpath: "assets/templates/common/chalice_icon_raw.png",
      });
    }
    if (isChip("chip-sv-handheld")) {
      rules.push({
        key: "handheld_weapon",
        label: "手持类武器（神枪手前置）",
        slot_category: "weapon",
        enabled: true,
        template_relpath: "",
      });
    }
    if (isChip("chip-sv-monocle")) {
      rules.push({
        key: "monocle_lens",
        label: "镜片（对局掉落装）",
        slot_category: "equipment",
        enabled: true,
        template_relpath: "",
      });
    }
    if (isChip("chip-sv-azure")) {
      rules.push({
        key: "azure_star",
        label: "蔚蓝之星（专属掉落装）",
        slot_category: "equipment",
        enabled: true,
        template_relpath: "",
      });
    }
    rules.push(...state.selectedServerCustomRules);

    const existing = state.servers.find((s) => s.server_id === sid);
    try {
      state.servers = await invoke("upsert_server", {
        manifest: {
          server_id: sid,
          name,
          package_name: pkg,
          launcher_component: $("sv-comp").value.trim(),
          daily_match_quota: parseInt($("sv-quota").value, 10) || 15,
          drop_summary: $("sv-drop").value.trim(),
          physics_profile: existing ? existing.physics_profile : (state.config?.active_profile || ""),
          required_equipments: rules,
          builtin: existing ? !!existing.builtin : false,
        },
      });
      populateServerModalPicker(sid);
      fillAllServerSelects();
      showToast("私服配置已保存");
    } catch (err) {
      showToast(String(err), 3500);
    }
  });

  $("btn-sv-del").addEventListener("click", async () => {
    const sid = $("sv-id").value.trim();
    try {
      state.servers = await invoke("delete_server", { serverId: sid });
      populateServerModalPicker("");
      fillAllServerSelects();
      showToast("已删除自定义私服");
    } catch (err) {
      showToast(String(err), 3500);
    }
  });

  // Modal 4: Batch Queue bindings
  $("btn-afk-batch").addEventListener("click", () => openBatchModal("afk"));
  $("btn-util-batch")?.addEventListener("click", () => openBatchModal("util"));
  $("btn-batch-all-one").addEventListener("click", () => {
    const emuId = state.batchModalCaller === "util" ? "util-emu" : "afk-emu";
    const emuIdx = parseInt($(emuId).value, 10) || 0;
    state.batchJobs = state.accounts
      .filter((a) => a.enabled)
      .map((a) => ({ emulator_index: emuIdx, server_id: a.server_id, account_id: a.account_id }));
    renderBatchTable();
  });
  $("btn-batch-spread").addEventListener("click", () => {
    const indices = state.emulators.length > 0 ? state.emulators.map((e) => e.index) : [0, 1];
    const enabled = state.accounts.filter((a) => a.enabled);
    state.batchJobs = enabled.map((a, i) => ({
      emulator_index: indices[i % indices.length],
      server_id: a.server_id,
      account_id: a.account_id,
    }));
    renderBatchTable();
  });
  $("btn-batch-clear").addEventListener("click", () => {
    state.batchJobs = [];
    renderBatchTable();
  });
  $("btn-batch-add").addEventListener("click", () => {
    const aid = $("batch-acc").value;
    const acc = state.accounts.find((a) => a.account_id === aid);
    if (!acc) {
      showToast("请先在账号密码库中添加账号");
      return;
    }
    state.batchJobs.push({
      emulator_index: parseInt($("batch-inst").value, 10) || 0,
      server_id: acc.server_id,
      account_id: acc.account_id,
    });
    renderBatchTable();
  });
  $("btn-batch-run").addEventListener("click", async () => {
    if (state.batchJobs.length === 0) {
      showToast("队列为空，请先导入或添加至少一个账号任务");
      return;
    }
    const concurrent = segValue("seg-batch-multi", "seq") === "concurrent";
    closeAllModals();
    if (state.batchModalCaller === "util") {
      state.utilConcurrentMulti = concurrent;
      state.utilRunScope = "queue";
      syncUtilScopeUi();
      showToast(`已保存 ${state.batchJobs.length} 个队列任务，点击【开始抽幸运星】或【开始开宝物礼包】即可启动`);
    } else {
      await startAfkWithJobs(state.batchJobs, concurrent);
    }
  });

  // Tab 2 & Tab 3 shared env & scan bindings
  $("btn-pvp-refresh-emu").addEventListener("click", refreshEmulators);
  $("btn-afk-refresh-emu").addEventListener("click", refreshEmulators);
  $("pvp-emu").addEventListener("change", () => fillServerSelectFor("pvp-emu", "pvp-srv", $("pvp-srv").value));
  $("afk-emu").addEventListener("change", () => fillServerSelectFor("afk-emu", "afk-srv", $("afk-srv").value));
  $("pvp-srv").addEventListener("change", () => fillPvpAccountSelect(""));
  $("afk-srv").addEventListener("change", () => {
    fillAfkAccountSelect("");
    updateAfkRuleHint();
    syncAfkMatchLimitUi();
  });
  $("afk-acc").addEventListener("change", syncAfkMatchLimitUi);

  $("btn-pvp-manage-srv").addEventListener("click", () => openServersModal($("pvp-srv").value));
  $("btn-afk-manage-srv").addEventListener("click", () => openServersModal($("afk-srv").value));
  $("btn-pvp-manage-acc").addEventListener("click", () => openAccountsModal($("pvp-srv").value));
  $("btn-afk-manage-acc").addEventListener("click", () => openAccountsModal($("afk-srv").value));

  async function scanPackages(emuSelId) {
    const idx = parseInt($(emuSelId).value, 10) || 0;
    try {
      const res = await invoke("scan_emulator_packages", { emulatorIndex: idx });
      state.installedByInstance[res.instance_key] = res.matched_servers || [];
      state.unregisteredPackages = res.unregistered_packages || [];
      fillAllServerSelects();
      showToast(`扫描完成：识别到已注册服 ${res.matched_servers.length} 个，未注册包 ${res.unregistered_packages.length} 个`, 3800);
    } catch (err) {
      showToast(String(err), 3500);
    }
  }
  $("btn-pvp-scan").addEventListener("click", () => scanPackages("pvp-emu"));
  $("btn-afk-scan").addEventListener("click", () => scanPackages("afk-emu"));

  // PvP controls
  $("pvp-max-matches").addEventListener("input", syncPvpMaxUnit);
  async function togglePvpAi() {
    if (state.pvpRunning) {
      await invoke("stop_battle_ai");
      return;
    }
    const ultMode = segValue("seg-pvp-ult-mode", "break_first");
    try {
      await invoke("start_battle_ai", {
        req: {
          emulator_index: parseInt($("pvp-emu").value, 10) || 0,
          server_id: $("pvp-srv").value,
          account_id: $("pvp-acc").value,
          max_matches: parseInt($("pvp-max-matches").value, 10) || 0,
          auto_start_room: segValue("seg-pvp-autostart", "auto") === "auto",
          auto_boot: isChip("chip-pvp-boot"),
          auto_login: isChip("chip-pvp-login"),
          auto_room: isChip("chip-pvp-room"),
          watchdog: isChip("chip-pvp-watchdog"),
          post_action: $("pvp-post-action").value,
          tactic: $("pvp-tactic").value,
          allow_slope_walk: isChip("chip-pvp-slope-walk"),
          allow_flight_escape: isChip("chip-pvp-flight"),
          use_props: isChip("chip-pvp-props"),
          use_ult: ultMode !== "off",
          ult_pierces_terrain: ultMode === "pierce",
          weapon_crater_mode: $("pvp-crater-mode")?.value || "auto",
          quick_flip: isChip("chip-pvp-flip"),
          auto_popups: isChip("chip-pvp-popups"),
        },
      });
      renderPvpStats(true, null, null);
    } catch (err) {
      showToast(String(err), 3800);
    }
  }
  $("btn-pvp-toggle").addEventListener("click", togglePvpAi);
  $("btn-pvp-clear-log").addEventListener("click", async () => {
    await invoke("clear_battle_ai_logs");
    clearConsole("pvp-log");
  });

  // AFK controls
  $("afk-turn-action").addEventListener("change", syncAfkStrategyInputs);
  $("afk-post-action").addEventListener("change", syncAfkMatchLimitUi);
  $("afk-max-matches").addEventListener("input", syncAfkMatchLimitUi);

  async function startAfkWithJobs(jobs, concurrentMulti) {
    try {
      await invoke("start_afk_orchestrator", {
        req: {
          jobs,
          auto_boot_emulator: isChip("chip-afk-boot"),
          auto_launch_and_login: isChip("chip-afk-login"),
          auto_daily_signin: isChip("chip-afk-signin"),
          verify_and_equip_loadout: isChip("chip-afk-loadout"),
          auto_enter_hall_create_room: isChip("chip-afk-room"),
          watchdog_auto_heal: isChip("chip-afk-watchdog"),
          respect_daily_quota: segValue("seg-afk-quota-mode", "quota") === "quota",
          post_finish_action: $("afk-post-action").value,
          concurrent_multi_instance: !!concurrentMulti,
          use_sniper_skill: segValue("seg-afk-sniper", "on") === "on",
          afk_turn_action: $("afk-turn-action").value,
          self_buff_taps: parseInt($("afk-buff-taps").value, 10) || 2,
          self_move_hold_ms: parseInt($("afk-move-ms").value, 10) || 0,
          self_fire_hold_ms: parseInt($("afk-hold-ms").value, 10) || 65,
          manual_max_matches: parseInt($("afk-max-matches").value, 10) || 0,
          auto_dismiss_popups: isChip("chip-afk-popups"),
          quick_flip_card: isChip("chip-afk-flip"),
        },
      });
      renderAfkStats(true, null, null);
    } catch (err) {
      showToast(String(err), 3800);
    }
  }

  async function toggleAfk() {
    if (state.afkRunning) {
      await invoke("stop_afk_orchestrator");
      return;
    }
    const jobs = state.batchJobs.length > 0
      ? state.batchJobs
      : [{
          emulator_index: parseInt($("afk-emu").value, 10) || 0,
          server_id: $("afk-srv").value,
          account_id: $("afk-acc").value,
        }];
    await startAfkWithJobs(jobs, !!state.config?.auto_concurrent_multi);
  }
  $("btn-afk-toggle").addEventListener("click", toggleAfk);
  $("btn-afk-clear-log").addEventListener("click", async () => {
    await invoke("clear_afk_logs");
    clearConsole("afk-log");
  });

  // Tab 4: City Utility segmented controls & two independent action buttons
  document.querySelectorAll("#seg-util-scope .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (state.utilRunning) return;
      state.utilRunScope = b.dataset.val === "queue" ? "queue" : "current";
      syncUtilScopeUi();
    });
  });
  document.querySelectorAll("#seg-util-multi .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (state.utilRunning) return;
      state.utilConcurrentMulti = b.dataset.val === "concurrent";
      syncSegmentedControl("seg-util-multi", state.utilConcurrentMulti ? "concurrent" : "seq");
    });
  });
  document.querySelectorAll("#seg-util-lucky-close .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (state.utilRunning) return;
      state.utilLuckyClose = b.dataset.val === "close";
      syncSegmentedControl("seg-util-lucky-close", state.utilLuckyClose ? "close" : "stay");
    });
  });
  document.querySelectorAll("#seg-util-pack-target .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (state.utilRunning) return;
      state.utilPackTarget = b.dataset.val || "both";
      syncSegmentedControl("seg-util-pack-target", state.utilPackTarget);
    });
  });
  document.querySelectorAll("#seg-util-pack-close .seg-btn").forEach((b) => {
    b.addEventListener("click", () => {
      if (state.utilRunning) return;
      state.utilPackClose = b.dataset.val === "close";
      syncSegmentedControl("seg-util-pack-close", state.utilPackClose ? "close" : "stay");
    });
  });

  $("util-lucky-max")?.addEventListener("input", syncUtilUnits);
  $("util-pack-max")?.addEventListener("input", syncUtilUnits);
  $("btn-util-refresh-emu")?.addEventListener("click", refreshEmulators);
  $("util-emu")?.addEventListener("change", () => fillServerSelectFor("util-emu", "util-srv", $("util-srv").value));
  $("util-srv")?.addEventListener("change", () => fillUtilAccountSelect(""));
  $("btn-util-scan")?.addEventListener("click", () => scanPackages("util-emu"));
  $("btn-util-manage-srv")?.addEventListener("click", () => openServersModal($("util-srv").value));
  $("btn-util-manage-acc")?.addEventListener("click", () => openAccountsModal($("util-srv").value));
  $("btn-util-queue-acc")?.addEventListener("click", () => openAccountsModal($("util-srv").value));

  async function toggleCityUtility(task) {
    if (state.utilRunning) {
      if (state.utilActiveTask === task) {
        await invoke("stop_city_utility");
      } else {
        showToast("另一个实用工具正在运行中，请先停止它");
      }
      return;
    }
    const isQueue = state.utilRunScope === "queue";
    const jobs = isQueue
      ? state.batchJobs
      : [{
          emulator_index: parseInt($("util-emu").value, 10) || 0,
          server_id: $("util-srv").value || "qseven",
          account_id: $("util-acc").value || "",
        }];
    if (isQueue && jobs.length === 0) {
      showToast("多账号队列为空，请先点击【配置多账号 / 多开轮刷队列】导入账号", 3600);
      openBatchModal("util");
      return;
    }
    try {
      await invoke("start_city_utility", {
        req: {
          task,
          run_scope: isQueue ? "queue" : "current",
          jobs,
          concurrent_multi_instance: !!state.utilConcurrentMulti,
          post_finish_action: $("util-post-action").value || "none",
          lucky_max_draws: Math.max(0, parseInt($("util-lucky-max").value, 10) || 0),
          lucky_reserve_stars: Math.max(0, parseInt($("util-lucky-reserve").value, 10) || 0),
          lucky_close_on_finish: !!state.utilLuckyClose,
          pack_target: state.utilPackTarget || "both",
          pack_max_opens: Math.max(0, parseInt($("util-pack-max").value, 10) || 0),
          pack_reserve_packs: Math.max(0, parseInt($("util-pack-reserve").value, 10) || 0),
          pack_close_on_finish: !!state.utilPackClose,
        },
      });
      state.utilActiveTask = task;
      renderUtilStats(true, { utility_task: task, state_label: "启动中..." }, null);
    } catch (err) {
      showToast(String(err), 3800);
    }
  }

  $("btn-util-lucky")?.addEventListener("click", () => toggleCityUtility("lucky_star"));
  $("btn-util-pack")?.addEventListener("click", () => toggleCityUtility("treasure_pack"));
  $("btn-util-clear-log")?.addEventListener("click", async () => {
    await invoke("clear_city_utility_logs");
    clearConsole("util-log");
  });

  function applyOnnxStatus(st) {
    if (!st) return;
    const onnxEl = $("lbl-onnx");
    const onnxTxt = $("lbl-onnx-text");
    if (!onnxEl) return;
    if (st.available) {
      if (onnxTxt) onnxTxt.textContent = "ONNX 地形引擎就绪";
      onnxEl.classList.add("ok");
      onnxEl.title = `${st.provider}\n${st.model_path || ""}`;
    } else if (st.initializing) {
      if (onnxTxt) onnxTxt.textContent = "ONNX 引擎预热中...";
      onnxEl.classList.remove("ok");
      onnxEl.title = st.provider || "后台异步加载地形语义分割模型";
    } else {
      if (onnxTxt) onnxTxt.textContent = "ONNX 未启用";
      onnxEl.classList.remove("ok");
      onnxEl.title = st.error || "未发现 onnxruntime.dll 或模型";
    }
  }

  // ==================== Tauri Event Subscriptions & Periodic Preview Poll ====================
  listen("onnx-status", (ev) => applyOnnxStatus(ev.payload));
  listen("live-update", (ev) => applyLivePayload(ev.payload));
  listen("hud-visibility", (ev) => syncHudButton(ev.payload));
  listen("pvp-log", (ev) => appendConsoleLine("pvp-log", ev.payload));
  listen("pvp-stats", (ev) => renderPvpStats(true, ev.payload, null));
  listen("pvp-stopped", async (ev) => {
    try {
      const st = await invoke("get_battle_ai_status", {
        sincePreviewSeq: state.pvpPreviewSeq,
        includeLogs: false,
      });
      if (st.preview_seq != null) state.pvpPreviewSeq = st.preview_seq;
      renderPvpStats(false, st.stats, st.preview_url);
    } catch (_) {
      renderPvpStats(false, null, null);
    }
    showToast(`对战 AI 已停止: ${ev.payload}`);
  });
  listen("afk-log", (ev) => appendConsoleLine("afk-log", ev.payload));
  listen("afk-stats", (ev) => renderAfkStats(true, ev.payload, null));
  listen("afk-stopped", async (ev) => {
    try {
      const st = await invoke("get_afk_status", {
        sincePreviewSeq: state.afkPreviewSeq,
        includeLogs: false,
      });
      if (st.preview_seq != null) state.afkPreviewSeq = st.preview_seq;
      renderAfkStats(false, st.stats, st.preview_url);
    } catch (_) {
      renderAfkStats(false, null, null);
    }
    showToast(`挂机已停止: ${ev.payload}`);
  });
  listen("util-log", (ev) => appendConsoleLine("util-log", ev.payload));
  listen("util-stats", (ev) => renderUtilStats(true, ev.payload, null));
  listen("util-stopped", async (ev) => {
    try {
      const st = await invoke("get_city_utility_status", {
        sincePreviewSeq: state.utilPreviewSeq,
        includeLogs: false,
      });
      if (st.preview_seq != null) state.utilPreviewSeq = st.preview_seq;
      renderUtilStats(false, st.stats, st.preview_url);
    } catch (_) {
      renderUtilStats(false, null, null);
    }
    showToast(`实用工具已结束: ${ev.payload}`);
  });
  listen("ledger-updated", async () => {
    state.accounts = await invoke("list_accounts", { serverId: null });
    renderAccountsTable();
    fillPvpAccountSelect($("pvp-acc").value);
    fillAfkAccountSelect($("afk-acc").value);
    fillUtilAccountSelect($("util-acc")?.value);
    renderBatchTable();
  });
  listen("region-updated", (ev) => {
    const r = ev.payload;
    if (state.config) {
      state.config.game_region = r;
      state.config.capture_mode = "manual";
    }
    $("sel-capture-mode").value = "manual";
    updateSettingsScaleInfo();
    showToast(`已锁定手动采集区域: ${r[2]}×${r[3]} @ (${r[0]}, ${r[1]})`);
  });
  listen("hotkey-triggered", (ev) => {
    if (ev.payload === "F4") {
      if (state.activeTab === "pvp") togglePvpAi();
      else if (state.activeTab === "afk") toggleAfk();
    }
  });

  let pollInFlight = false;
  setInterval(async () => {
    if (pollInFlight) return;
    if (!state.pvpRunning && !state.afkRunning && !state.utilRunning) return;
    pollInFlight = true;
    try {
      if (state.pvpRunning) {
        const st = await invoke("get_battle_ai_status", {
          sincePreviewSeq: state.pvpPreviewSeq,
          includeLogs: false,
        });
        if (st.preview_seq != null) state.pvpPreviewSeq = st.preview_seq;
        renderPvpStats(st.running, st.stats, st.preview_url);
      }
      if (state.afkRunning) {
        const st = await invoke("get_afk_status", {
          sincePreviewSeq: state.afkPreviewSeq,
          includeLogs: false,
        });
        if (st.preview_seq != null) state.afkPreviewSeq = st.preview_seq;
        renderAfkStats(st.running, st.stats, st.preview_url);
      }
      if (state.utilRunning) {
        const st = await invoke("get_city_utility_status", {
          sincePreviewSeq: state.utilPreviewSeq,
          includeLogs: false,
        });
        if (st.preview_seq != null) state.utilPreviewSeq = st.preview_seq;
        renderUtilStats(st.running, st.stats, st.preview_url);
      }
    } catch (_) {
    } finally {
      pollInFlight = false;
    }
  }, 600);

  let resizeRafId = 0;
  window.addEventListener("resize", () => {
    if (resizeRafId) return;
    resizeRafId = requestAnimationFrame(() => {
      resizeRafId = 0;
      drawTrajectoryCanvas();
    });
  });

  // ==================== Bootstrap ====================
  async function init() {
    const boot = await invoke("get_bootstrap_state");
    $("lbl-version").textContent = `v${boot.app_version}`;
    $("settings-modal-title").textContent = `基础与采集设置 · v${boot.app_version}`;
    state.installedByInstance = boot.installed_servers_by_instance || {};
    applyOnnxStatus(boot.onnx_status);

    syncConfigToUi(boot.config);
    syncHudButton(boot.hud_visible);

    state.servers = await invoke("list_servers");
    state.accounts = await invoke("list_accounts", { serverId: null });
    fillAllServerSelects();
    renderAccountsTable();

    invoke("list_emulator_instances").then((list) => {
      state.emulators = list;
      fillEmulatorSelects();
    }).catch(() => {});

    applyLivePayload(boot.live_snapshot);
    updateCanvasHint();
    setCustomAngle(65.0, false);
    await recalcManual();
  }

  init().catch((e) => {
    console.error("Bootstrap error:", e);
    showToast(`初始化异常: ${e}`, 5000);
  });
})();
