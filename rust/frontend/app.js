(() => {
  const { invoke } = window.__TAURI__.core;
  const { listen } = window.__TAURI__.event;

  const $ = (id) => document.getElementById(id);

  const state = {
    config: null,
    servers: [],
    accounts: [],
    emulators: [],
    afkJobs: [],
    calSamples: [],
    selectedTierIdx: 0,
    liveRunning: false,
    pvpRunning: false,
    afkRunning: false,
    hudVisible: false,
    activeTab: "assist",
    lastTiers: [],
    lastCustomPoints: [],
    lastDx: 10.0,
    lastDy: 0.0,
    lastWind: 0.0,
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

  // ==================== Trajectory HiDPI Canvas ====================
  function drawTrajectoryCanvas() {
    const canvas = $("traj-canvas");
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 20 || rect.height < 20) return;
    const dpr = window.devicePixelRatio || 1;
    canvas.width = Math.round(rect.width * dpr);
    canvas.height = Math.round(rect.height * dpr);

    const ctx = canvas.getContext("2d");
    ctx.scale(dpr, dpr);
    const W = rect.width;
    const H = rect.height;

    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, W, H);

    const dx = Math.max(0.5, state.lastDx);
    const dy = state.lastDy;
    const tiers = state.lastTiers || [];

    // Compute world bounding box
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
    const padL = 42, padR = 26, padT = 26, padB = 28;
    const plotW = Math.max(40, W - padL - padR);
    const plotH = Math.max(40, H - padT - padB);
    const toX = (x) => padL + (x / Math.max(0.5, maxX)) * plotW;
    const toY = (y) => padT + ((maxY - y) / Math.max(0.5, maxY - minY)) * plotH;

    // Subtle coordinate grid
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
      ctx.font = "11px 'Segoe UI', 'Noto Sans SC', 'DengXian', 'Microsoft YaHei', sans-serif";
      ctx.fillText(gx.toFixed(0), sx - 4, H - 10);
    }

    // Zero-elevation baseline
    const y0 = toY(0);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(W - padR, y0);
    ctx.stroke();
    ctx.setLineDash([]);

    // Draw trajectory curves
    const colors = ["#38bdf8", "#34d399", "#fbbf24"];
    tiers.forEach((t, i) => {
      const pts = t.points || [];
      if (pts.length < 2) return;
      const isSel = i === state.selectedTierIdx;
      ctx.strokeStyle = colors[i % colors.length];
      ctx.globalAlpha = isSel ? 1.0 : 0.42;
      ctx.lineWidth = isSel ? 2.8 : 1.6;
      if (t.blocked) ctx.setLineDash([6, 4]);
      else ctx.setLineDash([]);

      ctx.beginPath();
      pts.forEach(([px, py], idx) => {
        const sx = toX(px);
        const sy = toY(py);
        if (idx === 0) ctx.moveTo(sx, sy);
        else ctx.lineTo(sx, sy);
      });
      ctx.stroke();

      // Label near apex for selected curve
      if (isSel) {
        let apexPt = pts[0];
        for (const pt of pts) {
          if (pt[1] > apexPt[1]) apexPt = pt;
        }
        ctx.setLineDash([]);
        ctx.globalAlpha = 1.0;
        ctx.fillStyle = colors[i % colors.length];
        ctx.font = "600 12px 'Segoe UI', 'Noto Sans SC', 'DengXian', 'Microsoft YaHei', sans-serif";
        ctx.fillText(
          `${t.tier_name} ${Math.round(t.angle_deg)}° / ${t.force.toFixed(1)}力 (${t.badge_text})`,
          Math.min(W - 190, Math.max(padL + 6, toX(apexPt[0]) - 60)),
          Math.max(18, toY(apexPt[1]) - 8)
        );
      }
    });
    ctx.globalAlpha = 1.0;
    ctx.setLineDash([]);

    // Custom angle curve (magenta dotted)
    if (state.lastCustomPoints && state.lastCustomPoints.length >= 2) {
      ctx.strokeStyle = "#e879f9";
      ctx.lineWidth = 2.0;
      ctx.setLineDash([3, 3]);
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

    // Launcher & Target dots
    const sx0 = toX(0), sy0 = toY(0);
    const sxt = toX(dx), syt = toY(dy);
    ctx.fillStyle = "#3b82f6";
    ctx.beginPath();
    ctx.arc(sx0, sy0, 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(sxt, syt, 6, 0, Math.PI * 2);
    ctx.fill();

    // Wind badge top-right
    const w = state.lastWind || 0;
    const wTxt = Math.abs(w) < 0.05 ? "无风 0.0" : (w > 0 ? `顺风 → +${w.toFixed(1)}` : `逆风 ← ${w.toFixed(1)}`);
    ctx.fillStyle = "rgba(30, 41, 59, 0.88)";
    ctx.beginPath();
    ctx.roundRect(W - 126, 8, 116, 24, 6);
    ctx.fill();
    ctx.fillStyle = Math.abs(w) < 0.05 ? "#94a3b8" : (w > 0 ? "#4ade80" : "#fb923c");
    ctx.font = "600 11.5px 'Segoe UI', 'Noto Sans SC', 'DengXian', 'Microsoft YaHei', sans-serif";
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
        pwrEl.innerHTML = `--<span class="tier-unit">力</span>`;
        metaEl.innerHTML = "<span>滞空 --</span><span>顶点 --</span><span>风偏 --</span>";
        return;
      }
      nameEl.textContent = t.tier_name;
      badgeEl.className = `tier-badge ${t.badge_kind || "clear"}`;
      badgeEl.textContent = t.badge_text || "✓通";
      angEl.textContent = `${Math.round(t.angle_deg)}°`;
      pwrEl.innerHTML = `${t.force.toFixed(1)}<span class="tier-unit">力</span>`;
      metaEl.innerHTML = `<span>滞空 ${t.flight_time.toFixed(2)}s</span><span>顶点 ${t.apex_y.toFixed(1)}</span><span>±0.5风 ${t.wind_drift_per_05 >= 0 ? "+" : ""}${t.wind_drift_per_05.toFixed(2)}</span>`;
    });
    drawTrajectoryCanvas();
  }

  function renderStrategyTable(strategies) {
    const tbody = $("tbody-strategies");
    if (!strategies || strategies.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);">当前参数无可解弹道</td></tr>`;
      return;
    }
    tbody.innerHTML = strategies.map((s) => `
      <tr>
        <td>${s.label}</td>
        <td><strong>${s.angle_deg.toFixed(1)}°</strong></td>
        <td style="color:var(--primary);font-weight:700;">${s.force.toFixed(1)}</td>
        <td>${s.flight_time.toFixed(2)}s</td>
        <td>${s.wind_drift_per_05 >= 0 ? "+" : ""}${s.wind_drift_per_05.toFixed(2)}</td>
        <td>${s.tag || ""}</td>
      </tr>`).join("");
  }

  // ==================== Manual Ballistic Calculation ====================
  let manualTimer = null;
  async function recalcManual() {
    if (state.liveRunning) return;
    const dx = parseFloat($("num-dx").value) || 10.0;
    const dy = parseFloat($("num-dy").value) || 0.0;
    const wind = parseFloat($("num-wind").value) || 0.0;
    const customRaw = $("num-custom-ang").value.trim();
    const customAngle = customRaw === "" ? null : parseFloat(customRaw);
    state.lastDx = dx;
    state.lastDy = dy;
    state.lastWind = wind;

    try {
      const resp = await invoke("compute_manual_ballistics", {
        req: { dx, dy, wind_eff: wind, custom_angle: Number.isFinite(customAngle) ? customAngle : null },
      });
      state.lastCustomPoints = resp.custom_points || [];
      renderTierCards(resp.tiers);
      renderStrategyTable(resp.strategies);
      $("tele-scene").textContent = "手动验算";
      $("tele-dx").textContent = dx.toFixed(2);
      $("tele-dy").textContent = (dy >= 0 ? "+" : "") + dy.toFixed(2);
      $("tele-wind").textContent = (wind >= 0 ? "+" : "") + wind.toFixed(1);
    } catch (e) {
      console.error(e);
    }
  }

  function scheduleManual() {
    clearTimeout(manualTimer);
    manualTimer = setTimeout(recalcManual, 40);
  }

  // ==================== Live Assist Event Handling ====================
  function applyLivePayload(p) {
    if (!p) return;
    state.liveRunning = !!p.running;
    const btn = $("btn-live-toggle");
    if (state.liveRunning) {
      btn.textContent = "■ 停止实时识别 (F2)";
      btn.className = "btn btn-danger";
    } else {
      btn.textContent = "▶ 开启实时识别 (F2)";
      btn.className = "btn btn-primary";
    }

    const stPill = $("lbl-live-status");
    stPill.textContent = p.capture_status || (p.running ? "运行中" : "未启动");
    stPill.className = "status-pill" + (p.running ? " live" : "");
    $("lbl-frame-ms").textContent = p.frame_ms ? `${p.frame_ms.toFixed(1)} ms` : "-- ms";

    if (!p.running) {
      $("live-minimap-row").style.display = "none";
      $("tele-warn").style.display = "none";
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

    if (p.minimap_preview_url) {
      $("live-minimap-row").style.display = "flex";
      $("img-live-mm").src = p.minimap_preview_url;
    }

    if (p.dx != null && p.dy != null) {
      state.lastDx = p.dx;
      state.lastDy = p.dy;
      state.lastWind = p.wind_eff || 0;
      state.lastCustomPoints = [];
      renderTierCards(p.tiers || []);
      renderStrategyTable(p.strategies || []);
    }
  }

  // ==================== Populating Selects (Emulators / Servers / Accounts) ====================
  function fillProfileSelects() {
    if (!state.config) return;
    const opts = state.config.profiles
      .map((p) => `<option value="${p.name}">${p.name}</option>`)
      .join("");
    $("sel-quick-profile").innerHTML = opts;
    $("sel-quick-profile").value = state.config.active_profile;
    $("set-profile").innerHTML = opts;
    $("set-profile").value = state.config.active_profile;
  }

  function fillEmulatorSelects() {
    const html = state.emulators.length > 0
      ? state.emulators.map((e) => `<option value="${e.index}">${e.display_label}</option>`).join("")
      : `<option value="0">[0] 默认实例 / 在线 ADB 设备</option>`;
    $("pvp-emu").innerHTML = html;
    $("afk-emu").innerHTML = html;
    if (state.config) {
      $("pvp-emu").value = String(state.config.pvp_emulator_index || 0);
      $("afk-emu").value = String(state.config.auto_emulator_index || 0);
    }
  }

  function fillServerSelects() {
    const html = state.servers
      .map((s) => `<option value="${s.server_id}">${s.name} (日配额 ${s.daily_match_quota})</option>`)
      .join("");
    $("pvp-srv").innerHTML = html;
    $("afk-srv").innerHTML = html;
    $("va-srv").innerHTML = html;
    if (state.config) {
      if (state.servers.some((s) => s.server_id === state.config.pvp_server_id)) {
        $("pvp-srv").value = state.config.pvp_server_id;
      }
      if (state.servers.some((s) => s.server_id === state.config.auto_server_id)) {
        $("afk-srv").value = state.config.auto_server_id;
      }
    }
    fillAccountSelect("pvp-srv", "pvp-acc", state.config?.pvp_account_id);
    fillAccountSelect("afk-srv", "afk-acc", state.config?.auto_account_id);
    renderServersTable();
    updateAfkQuotaNote();
  }

  function fillAccountSelect(srvSelId, accSelId, preferredId) {
    const sid = $(srvSelId).value;
    const filtered = state.accounts.filter((a) => a.server_id === sid && a.enabled);
    let html = `<option value="">（不自动登录 / 保持游戏当前账号）</option>`;
    html += filtered
      .map((a) => `<option value="${a.account_id}">${a.display_label} [今日 ${a.completed_today}局]</option>`)
      .join("");
    $(accSelId).innerHTML = html;
    if (preferredId && filtered.some((a) => a.account_id === preferredId)) {
      $(accSelId).value = preferredId;
    }
  }

  function updateAfkQuotaNote() {
    const sid = $("afk-srv").value;
    const aid = $("afk-acc").value;
    const srv = state.servers.find((s) => s.server_id === sid);
    const acc = state.accounts.find((a) => a.account_id === aid);
    if (!srv) {
      $("afk-quota-note").textContent = "未选择游戏服。";
      return;
    }
    const quota = acc && acc.daily_target_override > 0 ? acc.daily_target_override : srv.daily_match_quota;
    const done = acc ? acc.completed_today : 0;
    const signTxt = acc ? (acc.signin_stage_today >= 2 ? "签到已完成(2/2)" : `签到阶段 ${acc.signin_stage_today}/2`) : "未绑定账号";
    $("afk-quota-note").textContent = `${srv.name} · ${srv.drop_summary || "每日任务"} · 今日进度 ${done}/${quota} 局 · ${signTxt}`;
  }

  function renderQueueChips() {
    const wrap = $("afk-queue-chips");
    if (state.afkJobs.length === 0) {
      wrap.innerHTML = "";
      return;
    }
    wrap.innerHTML = state.afkJobs.map((j, idx) => {
      const srv = state.servers.find((s) => s.server_id === j.server_id);
      const acc = state.accounts.find((a) => a.account_id === j.account_id);
      const label = `[#${j.emulator_index}] ${srv ? srv.name : j.server_id} · ${acc ? acc.username : "当前号"}`;
      return `<span class="queue-chip">${label} <button data-rm-job="${idx}">×</button></span>`;
    }).join("");
    wrap.querySelectorAll("button[data-rm-job]").forEach((btn) => {
      btn.addEventListener("click", () => {
        state.afkJobs.splice(parseInt(btn.dataset.rmJob, 10), 1);
        renderQueueChips();
      });
    });
  }

  function renderAccountsTable() {
    const tbody = $("tbody-accounts");
    if (state.accounts.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);">尚未保存账号</td></tr>`;
      return;
    }
    tbody.innerHTML = state.accounts.map((a) => `
      <tr>
        <td>${a.server_id}</td>
        <td><strong>${a.username}</strong> ${a.has_password ? "🔒" : ""}</td>
        <td>${a.remark || "-"}</td>
        <td>${a.completed_today} 局${a.daily_target_override > 0 ? ` / ${a.daily_target_override}` : ""}</td>
        <td>${a.signin_stage_today}/2</td>
        <td>
          <button class="btn btn-sm" data-reset-acc="${a.server_id}|${a.username}">重置今日</button>
          <button class="btn btn-sm btn-danger" data-del-acc="${a.account_id}">删</button>
        </td>
      </tr>`).join("");

    tbody.querySelectorAll("button[data-reset-acc]").forEach((b) => {
      b.addEventListener("click", async () => {
        const [sid, user] = b.dataset.resetAcc.split("|");
        state.accounts = await invoke("reset_account_today", { serverId: sid, username: user });
        renderAccountsTable();
        fillAccountSelect("pvp-srv", "pvp-acc", $("pvp-acc").value);
        fillAccountSelect("afk-srv", "afk-acc", $("afk-acc").value);
        updateAfkQuotaNote();
        showToast(`已重置 ${user} 今日进度`);
      });
    });
    tbody.querySelectorAll("button[data-del-acc]").forEach((b) => {
      b.addEventListener("click", async () => {
        state.accounts = await invoke("delete_account", { accountId: b.dataset.delAcc });
        renderAccountsTable();
        fillAccountSelect("pvp-srv", "pvp-acc", "");
        fillAccountSelect("afk-srv", "afk-acc", "");
        showToast("已删除账号");
      });
    });
  }

  function renderServersTable() {
    const tbody = $("tbody-servers");
    tbody.innerHTML = state.servers.map((s) => `
      <tr>
        <td>${s.server_id}</td>
        <td>${s.name}</td>
        <td>${s.package_name}</td>
        <td>${s.daily_match_quota}</td>
        <td>${s.builtin ? '<span style="color:var(--text-dim);">内置</span>' : `<button class="btn btn-sm btn-danger" data-del-srv="${s.server_id}">删</button>`}</td>
      </tr>`).join("");
    tbody.querySelectorAll("button[data-del-srv]").forEach((b) => {
      b.addEventListener("click", async () => {
        try {
          state.servers = await invoke("delete_server", { serverId: b.dataset.delSrv });
          fillServerSelects();
          showToast("已删除自定义私服");
        } catch (err) {
          showToast(String(err));
        }
      });
    });
  }

  // ==================== PvP & AFK Monitor Rendering ====================
  function renderPvpStats(running, st, previewUrl) {
    state.pvpRunning = !!running;
    const btn = $("btn-pvp-toggle");
    btn.textContent = running ? "■ 停止对战 AI (F4)" : "⚔ 一键全自动 AI 对战 (F4)";
    btn.className = running ? "btn btn-primary" : "btn btn-danger";

    if (st) {
      $("pvp-state-label").textContent = st.state_label || (running ? "运行中" : "待命");
      $("pvp-state-label").className = "status-pill" + (running ? " live" : (st.state === "ERROR" ? " err" : ""));
      $("pvp-detail").textContent = st.detail || "";
      $("pvp-m-matches").textContent = String(st.matches_completed || 0);
      $("pvp-m-shots").textContent = String(st.ballistic_shots || 0);
      $("pvp-m-hits").textContent = `${st.ballistic_hits || 0}/${st.ballistic_evaluated || 0}`;
      $("pvp-m-flight").textContent = String(st.flight_escapes || 0);
      $("pvp-m-pwr").textContent = st.last_power_mark != null ? `${st.last_power_mark.toFixed(1)}` : "--";
      $("pvp-m-time").textContent = fmtTime(st.elapsed_secs);
    }
    if (previewUrl) {
      $("pvp-preview-box").innerHTML = `<img src="${previewUrl}" alt="对战监控" />`;
    }
  }

  function renderAfkStats(running, st, previewUrl) {
    state.afkRunning = !!running;
    const btn = $("btn-afk-toggle");
    btn.textContent = running ? "■ 停止挂机一条龙 (F4)" : "● 一键全自动挂机 (F4)";
    btn.className = running ? "btn btn-danger" : "btn btn-primary";

    if (st) {
      $("afk-state-label").textContent = st.state_label || (running ? "运行中" : "待命");
      $("afk-state-label").className = "status-pill" + (running ? " live" : (st.state === "ERROR" ? " err" : ""));
      $("afk-detail").textContent = st.detail || "";
      $("afk-m-matches").textContent = String(st.matches_completed || 0);
      $("afk-m-sniper").textContent = String(st.sniper_shots || 0);
      $("afk-m-self").textContent = String(st.self_shots || 0);
      $("afk-m-pass").textContent = String(st.pass_turns || 0);
      $("afk-m-popup").textContent = String(st.popups_dismissed || 0);
      $("afk-m-time").textContent = fmtTime(st.elapsed_secs);
    }
    if (previewUrl) {
      $("afk-preview-box").innerHTML = `<img src="${previewUrl}" alt="挂机监控" />`;
    }
  }

  function appendConsoleLine(elId, line) {
    const el = $(elId);
    el.textContent += (el.textContent ? "\n" : "") + line;
    el.scrollTop = el.scrollHeight;
  }

  // ==================== Config Sync to Controls ====================
  function syncConfigToUi(cfg) {
    state.config = cfg;
    fillProfileSelects();
    $("sel-capture-mode").value = cfg.capture_mode || "auto";
    $("sel-live-team").value = cfg.self_team || "blue";
    $("chk-ontop").checked = !!cfg.always_on_top;

    // Settings modal
    $("set-ang-min").value = Math.round(cfg.angle_min || 10);
    $("set-ang-max").value = Math.round(cfg.angle_max || 85);
    $("set-adb-path").value = cfg.farm_adb_path || "";
    $("set-global-hk").checked = !!cfg.global_hotkeys;
    $("set-auto-hud").checked = !!cfg.auto_mini_hud;
    $("set-record").checked = !!cfg.record_matches;
    $("set-wind-rel").checked = cfg.wind_mode === "relative";

    // PvP controls
    $("pvp-max-matches").value = cfg.pvp_max_matches ?? 1;
    $("pvp-auto-start").checked = !!cfg.pvp_auto_start_room;
    $("pvp-auto-boot").checked = !!cfg.pvp_auto_boot;
    $("pvp-auto-login").checked = !!cfg.pvp_auto_login;
    $("pvp-auto-room").checked = !!cfg.pvp_auto_room;
    $("pvp-watchdog").checked = !!cfg.pvp_watchdog;
    $("pvp-post-action").value = cfg.pvp_post_action || "none";
    $("pvp-tactic").value = cfg.pvp_tactic || "smart_siege";
    $("pvp-slope-walk").checked = !!cfg.pvp_allow_slope_walk;
    $("pvp-flight").checked = !!cfg.pvp_allow_flight_escape;
    $("pvp-props").checked = !!cfg.pvp_use_props;
    $("pvp-ult").checked = !!cfg.pvp_use_ult;
    $("pvp-ult-pierce").checked = !!cfg.pvp_ult_pierces_terrain;
    $("pvp-ms-per-force").value = cfg.pvp_power_ms_per_force ?? 51.25;
    $("pvp-offset-ms").value = cfg.pvp_power_offset_ms ?? 160;
    $("pvp-quick-flip").checked = !!cfg.pvp_quick_flip;
    $("pvp-auto-popups").checked = !!cfg.pvp_auto_popups;

    // AFK controls
    $("afk-concurrent").checked = !!cfg.auto_concurrent_multi;
    $("afk-auto-boot").checked = !!cfg.auto_boot_emulator;
    $("afk-auto-login").checked = !!cfg.auto_launch_login;
    $("afk-daily-signin").checked = !!cfg.auto_daily_signin;
    $("afk-verify-loadout").checked = !!cfg.auto_verify_loadout;
    $("afk-stop-missing").checked = !!cfg.auto_stop_missing_loadout;
    $("afk-enter-room").checked = !!cfg.auto_enter_room;
    $("afk-watchdog").checked = !!cfg.auto_watchdog;
    $("afk-respect-quota").checked = !!cfg.auto_respect_quota;
    $("afk-post-action").value = cfg.auto_post_action || "none";
    $("afk-use-sniper").checked = !!cfg.farm_use_sniper;
    $("afk-turn-action").value = cfg.farm_afk_turn_action || "self_damage";
    $("afk-max-matches").value = cfg.farm_max_matches ?? 0;
    $("afk-buff-taps").value = cfg.farm_self_buff_taps ?? 2;
    $("afk-quick-flip").checked = !!cfg.farm_quick_flip;
    $("afk-auto-popups").checked = !!cfg.farm_auto_popups;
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

  // ==================== Event Bindings ====================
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

  document.querySelectorAll("#tier-cards .tier-card").forEach((card) => {
    card.addEventListener("click", () => {
      state.selectedTierIdx = parseInt(card.dataset.tier, 10) || 0;
      renderTierCards(state.lastTiers);
    });
  });

  // Sync sliders <-> numbers
  [
    ["rng-dx", "num-dx"],
    ["rng-dy", "num-dy"],
    ["rng-wind", "num-wind"],
  ].forEach(([rId, nId]) => {
    $(rId).addEventListener("input", () => {
      $(nId).value = $(rId).value;
      scheduleManual();
    });
    $(nId).addEventListener("input", () => {
      $(rId).value = $(nId).value;
      scheduleManual();
    });
  });
  $("num-custom-ang").addEventListener("input", scheduleManual);
  $("sel-quick-profile").addEventListener("change", async () => {
    const val = $("sel-quick-profile").value;
    await savePartialConfig((c) => { c.active_profile = val; });
    recalcManual();
  });

  // Assist bar
  $("btn-live-toggle").addEventListener("click", async () => {
    const on = await invoke("toggle_live_assist", { enable: null });
    state.liveRunning = on;
    const snap = await invoke("get_live_snapshot");
    applyLivePayload(snap);
  });

  $("sel-capture-mode").addEventListener("change", async () => {
    const cm = $("sel-capture-mode").value;
    await savePartialConfig((c) => { c.capture_mode = cm; });
    showToast(`采集源已切换为: ${$("sel-capture-mode").selectedOptions[0].textContent}`);
  });

  $("btn-pick-region").addEventListener("click", async () => {
    try {
      await invoke("open_region_picker");
    } catch (err) {
      showToast(`框选启动失败: ${err}`);
    }
  });

  $("sel-live-team").addEventListener("change", async () => {
    const t = $("sel-live-team").value;
    await invoke("set_live_team", { team: t });
  });

  $("btn-cycle-enemy").addEventListener("click", async () => {
    const idx = await invoke("cycle_live_enemy");
    showToast(`已切换锁定敌方序号 #${idx + 1}`);
  });

  $("chk-ontop").addEventListener("change", async () => {
    const on = $("chk-ontop").checked;
    await savePartialConfig((c) => { c.always_on_top = on; });
  });

  function syncHudButton(vis) {
    state.hudVisible = !!vis;
    const b = $("btn-hud");
    b.classList.toggle("active", state.hudVisible);
    b.textContent = state.hudVisible ? "关闭浮窗" : "浮窗 HUD";
  }

  // Top utility buttons
  $("btn-hud").addEventListener("click", async () => {
    try {
      const vis = await invoke("toggle_mini_hud", { show: null });
      syncHudButton(vis);
    } catch (err) {
      showToast(`浮窗切换失败: ${err}`, 3500);
    }
  });

  $("btn-feedback").addEventListener("click", async () => {
    showToast("正在生成脱敏反馈压缩包...");
    try {
      const res = await invoke("export_feedback_zip", { reveal: true });
      const kb = (res.size_bytes / 1024).toFixed(1);
      showToast(`已生成脱敏反馈包 (${kb} KB，含 ${res.file_count} 个文件)`, 4200);
    } catch (err) {
      showToast(`导出失败: ${err}`, 4000);
    }
  });

  // Modals open / close
  function openModal(id) { $(id).classList.add("open"); }
  function closeAllModals() {
    document.querySelectorAll(".modal-backdrop").forEach((m) => m.classList.remove("open"));
  }
  $("btn-settings").addEventListener("click", () => openModal("modal-settings"));
  $("btn-vault").addEventListener("click", () => openModal("modal-vault"));
  document.querySelectorAll(".open-vault-trigger").forEach((b) =>
    b.addEventListener("click", () => openModal("modal-vault"))
  );
  document.querySelectorAll(".close-modal").forEach((b) =>
    b.addEventListener("click", closeAllModals)
  );

  // Settings save + ADB probe + Calibration
  $("btn-open-datadir").addEventListener("click", () => invoke("open_data_dir"));
  $("btn-probe-adb").addEventListener("click", async () => {
    const devs = await invoke("list_adb_devices", { adbPath: $("set-adb-path").value || null });
    const sel = $("set-adb-serial");
    sel.innerHTML = `<option value="">自动连接首个在线模拟器</option>` +
      devs.map((d) => `<option value="${d.serial}">${d.display_label}</option>`).join("");
    showToast(`探测到 ${devs.length} 台在线 ADB 设备`);
  });

  $("btn-save-settings").addEventListener("click", async () => {
    await savePartialConfig((c) => {
      c.active_profile = $("set-profile").value;
      c.angle_min = parseFloat($("set-ang-min").value) || 10;
      c.angle_max = parseFloat($("set-ang-max").value) || 85;
      c.farm_adb_path = $("set-adb-path").value.trim();
      c.farm_device_serial = $("set-adb-serial").value;
      c.global_hotkeys = $("set-global-hk").checked;
      c.auto_mini_hud = $("set-auto-hud").checked;
      c.record_matches = $("set-record").checked;
      c.wind_mode = $("set-wind-rel").checked ? "relative" : "screen";
    });
    closeAllModals();
    recalcManual();
    showToast("设置已保存至独立 Rust 配置目录");
  });

  $("btn-eval-300").addEventListener("click", async () => {
    const ev = await invoke("evaluate_active_reference_table");
    $("lbl-eval-300").textContent =
      `300点校验: MAE=${ev.mae_force.toFixed(4)}力 | RMSE=${ev.rmse_force.toFixed(4)} | ≤0.2力命中 ${ev.within_02_count}/${ev.total_count}`;
  });

  function renderCalSamples() {
    if (state.calSamples.length === 0) {
      $("cal-samples-list").textContent = "暂无录入样本";
      return;
    }
    $("cal-samples-list").textContent = state.calSamples
      .map((s, i) => `#${i + 1}: dx=${s.target_dx}, dy=${s.dy}, w=${s.wind_eff}, ${s.angle_deg}°, ${s.force}力 -> 实落 ${s.actual_dx}`)
      .join(" | ");
  }

  $("btn-cal-add").addEventListener("click", () => {
    const parts = $("cal-sample-input").value.split(/[,，\s]+/).map(Number).filter(Number.isFinite);
    if (parts.length < 6) {
      showToast("请输入 6 个数字：目标距,高差,顺风,角度,力度,实落距");
      return;
    }
    state.calSamples.push({
      target_dx: parts[0],
      dy: parts[1],
      wind_eff: parts[2],
      angle_deg: parts[3],
      force: parts[4],
      actual_dx: parts[5],
      note: "",
    });
    $("cal-sample-input").value = "";
    renderCalSamples();
  });
  $("btn-cal-clear").addEventListener("click", () => {
    state.calSamples = [];
    renderCalSamples();
    $("cal-result").textContent = "";
  });

  async function runCal(mode) {
    try {
      const rep = await invoke("run_calibration", {
        samples: state.calSamples,
        mode,
        applyToProfile: null,
      });
      $("cal-result").textContent = `${rep.message} (MAE=${rep.mae_dx.toFixed(3)}距, RMSE=${rep.rmse_dx.toFixed(3)}距)`;
    } catch (err) {
      showToast(String(err), 3500);
    }
  }
  $("btn-cal-wind").addEventListener("click", () => runCal("wind"));
  $("btn-cal-full").addEventListener("click", () => runCal("full"));

  // Vault & Server Registry CRUD
  $("btn-va-save").addEventListener("click", async () => {
    try {
      const pwd = $("va-pass").value;
      state.accounts = await invoke("upsert_account", {
        req: {
          server_id: $("va-srv").value,
          username: $("va-user").value.trim(),
          password: pwd === "" ? null : pwd,
          remark: $("va-remark").value.trim(),
          enabled: true,
          daily_target_override: parseInt($("va-quota").value, 10) || 0,
        },
      });
      $("va-pass").value = "";
      renderAccountsTable();
      fillAccountSelect("pvp-srv", "pvp-acc", $("pvp-acc").value);
      fillAccountSelect("afk-srv", "afk-acc", $("afk-acc").value);
      updateAfkQuotaNote();
      showToast("账号已通过 Windows DPAPI 加密保存");
    } catch (err) {
      showToast(String(err), 3500);
    }
  });

  $("btn-sv-save").addEventListener("click", async () => {
    try {
      const sid = $("sv-id").value.trim();
      const pkg = $("sv-pkg").value.trim();
      state.servers = await invoke("upsert_server", {
        manifest: {
          server_id: sid,
          name: $("sv-name").value.trim() || sid,
          package_name: pkg,
          launcher_component: "",
          daily_match_quota: parseInt($("sv-quota").value, 10) || 15,
          drop_summary: $("sv-drop").value.trim(),
          physics_profile: state.config?.active_profile || "",
          builtin: false,
        },
      });
      fillServerSelects();
      showToast("私服配置已保存");
    } catch (err) {
      showToast(String(err), 3500);
    }
  });

  // PvP AI bindings
  $("btn-pvp-refresh-emu").addEventListener("click", refreshEmulators);
  $("btn-afk-refresh-emu").addEventListener("click", refreshEmulators);
  $("pvp-srv").addEventListener("change", () => fillAccountSelect("pvp-srv", "pvp-acc", ""));
  $("afk-srv").addEventListener("change", () => {
    fillAccountSelect("afk-srv", "afk-acc", "");
    updateAfkQuotaNote();
  });
  $("afk-acc").addEventListener("change", updateAfkQuotaNote);

  async function scanPackages(emuSelId) {
    const idx = parseInt($(emuSelId).value, 10) || 0;
    try {
      const res = await invoke("scan_emulator_packages", { emulatorIndex: idx });
      showToast(`扫描完成：识别到已注册服 ${res.matched_servers.length} 个，未注册包 ${res.unregistered_packages.length} 个`, 3800);
    } catch (err) {
      showToast(String(err), 3500);
    }
  }
  $("btn-pvp-scan").addEventListener("click", () => scanPackages("pvp-emu"));
  $("btn-afk-scan").addEventListener("click", () => scanPackages("afk-emu"));

  async function togglePvpAi() {
    if (state.pvpRunning) {
      await invoke("stop_battle_ai");
      return;
    }
    try {
      await invoke("start_battle_ai", {
        req: {
          emulator_index: parseInt($("pvp-emu").value, 10) || 0,
          server_id: $("pvp-srv").value,
          account_id: $("pvp-acc").value,
          max_matches: parseInt($("pvp-max-matches").value, 10) || 0,
          auto_start_room: $("pvp-auto-start").checked,
          auto_boot: $("pvp-auto-boot").checked,
          auto_login: $("pvp-auto-login").checked,
          auto_room: $("pvp-auto-room").checked,
          watchdog: $("pvp-watchdog").checked,
          post_action: $("pvp-post-action").value,
          tactic: $("pvp-tactic").value,
          allow_slope_walk: $("pvp-slope-walk").checked,
          allow_flight_escape: $("pvp-flight").checked,
          use_props: $("pvp-props").checked,
          use_ult: $("pvp-ult").checked,
          ult_pierces_terrain: $("pvp-ult-pierce").checked,
          power_ms_per_force: parseFloat($("pvp-ms-per-force").value) || 51.25,
          power_offset_ms: parseFloat($("pvp-offset-ms").value) || 160.0,
          quick_flip: $("pvp-quick-flip").checked,
          auto_popups: $("pvp-auto-popups").checked,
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
    $("pvp-log").textContent = "";
  });

  // AFK bindings
  $("btn-afk-add-job").addEventListener("click", () => {
    state.afkJobs.push({
      emulator_index: parseInt($("afk-emu").value, 10) || 0,
      server_id: $("afk-srv").value,
      account_id: $("afk-acc").value,
    });
    renderQueueChips();
  });
  $("btn-afk-clear-jobs").addEventListener("click", () => {
    state.afkJobs = [];
    renderQueueChips();
  });

  async function toggleAfk() {
    if (state.afkRunning) {
      await invoke("stop_afk_orchestrator");
      return;
    }
    const jobs = state.afkJobs.length > 0
      ? state.afkJobs
      : [{
          emulator_index: parseInt($("afk-emu").value, 10) || 0,
          server_id: $("afk-srv").value,
          account_id: $("afk-acc").value,
        }];
    try {
      await invoke("start_afk_orchestrator", {
        req: {
          jobs,
          auto_boot_emulator: $("afk-auto-boot").checked,
          auto_launch_and_login: $("afk-auto-login").checked,
          auto_daily_signin: $("afk-daily-signin").checked,
          verify_and_equip_loadout: $("afk-verify-loadout").checked,
          stop_if_loadout_missing: $("afk-stop-missing").checked,
          auto_enter_hall_create_room: $("afk-enter-room").checked,
          watchdog_auto_heal: $("afk-watchdog").checked,
          respect_daily_quota: $("afk-respect-quota").checked,
          post_finish_action: $("afk-post-action").value,
          concurrent_multi_instance: $("afk-concurrent").checked,
          use_sniper_skill: $("afk-use-sniper").checked,
          afk_turn_action: $("afk-turn-action").value,
          self_buff_taps: parseInt($("afk-buff-taps").value, 10) || 2,
          self_move_hold_ms: state.config?.farm_self_move_ms ?? 240,
          self_fire_hold_ms: state.config?.farm_self_fire_hold_ms ?? 65,
          manual_max_matches: parseInt($("afk-max-matches").value, 10) || 0,
          auto_dismiss_popups: $("afk-auto-popups").checked,
          quick_flip_card: $("afk-quick-flip").checked,
          fallback_team: $("afk-fallback-team").value,
        },
      });
      renderAfkStats(true, null, null);
    } catch (err) {
      showToast(String(err), 3800);
    }
  }
  $("btn-afk-toggle").addEventListener("click", toggleAfk);
  $("btn-afk-clear-log").addEventListener("click", async () => {
    await invoke("clear_afk_logs");
    $("afk-log").textContent = "";
  });

  // ==================== Tauri Event Subscriptions & Periodic Preview Poll ====================
  listen("live-update", (ev) => applyLivePayload(ev.payload));
  listen("hud-visibility", (ev) => syncHudButton(ev.payload));
  listen("pvp-log", (ev) => appendConsoleLine("pvp-log", ev.payload));
  listen("pvp-stats", (ev) => renderPvpStats(true, ev.payload, null));
  listen("pvp-stopped", (ev) => {
    renderPvpStats(false, null, null);
    showToast(`对战 AI 已停止: ${ev.payload}`);
  });
  listen("afk-log", (ev) => appendConsoleLine("afk-log", ev.payload));
  listen("afk-stats", (ev) => renderAfkStats(true, ev.payload, null));
  listen("afk-stopped", (ev) => {
    renderAfkStats(false, null, null);
    showToast(`挂机一条龙已停止: ${ev.payload}`);
  });
  listen("ledger-updated", async () => {
    state.accounts = await invoke("list_accounts", { serverId: null });
    renderAccountsTable();
    fillAccountSelect("afk-srv", "afk-acc", $("afk-acc").value);
    updateAfkQuotaNote();
  });
  listen("region-updated", (ev) => {
    const r = ev.payload;
    $("sel-capture-mode").value = "manual";
    showToast(`已锁定手动采集区域: ${r[2]}×${r[3]} @ (${r[0]}, ${r[1]})`);
  });
  listen("hotkey-triggered", (ev) => {
    if (ev.payload === "F4") {
      if (state.activeTab === "pvp") togglePvpAi();
      else if (state.activeTab === "afk") toggleAfk();
    }
  });

  // Lightweight preview refresh for active automation tabs (600 ms)
  setInterval(async () => {
    if (state.pvpRunning) {
      const st = await invoke("get_battle_ai_status");
      renderPvpStats(st.running, st.stats, st.preview_url);
    }
    if (state.afkRunning) {
      const st = await invoke("get_afk_status");
      renderAfkStats(st.running, st.stats, st.preview_url);
    }
  }, 600);

  window.addEventListener("resize", drawTrajectoryCanvas);

  // ==================== Bootstrap ====================
  async function init() {
    const boot = await invoke("get_bootstrap_state");
    $("lbl-version").textContent = `v${boot.app_version}`;
    $("set-data-dir").textContent = boot.data_dir;

    const onnxEl = $("lbl-onnx");
    if (boot.onnx_status.available) {
      onnxEl.textContent = "ONNX 地形分割已就绪";
      onnxEl.classList.add("ok");
      onnxEl.title = `${boot.onnx_status.provider}\n${boot.onnx_status.model_path || ""}`;
    } else {
      onnxEl.textContent = "ONNX 未启用 (回退启发式)";
      onnxEl.title = boot.onnx_status.error || "未发现 onnxruntime.dll 或模型";
    }

    syncConfigToUi(boot.config);
    syncHudButton(boot.hud_visible);

    state.servers = await invoke("list_servers");
    state.accounts = await invoke("list_accounts", { serverId: null });
    fillServerSelects();
    renderAccountsTable();

    // Load emulators asynchronously so startup stays instant
    invoke("list_emulator_instances").then((list) => {
      state.emulators = list;
      fillEmulatorSelects();
    }).catch(() => {});

    applyLivePayload(boot.live_snapshot);
    await recalcManual();
  }

  init().catch((e) => {
    console.error("Bootstrap error:", e);
    showToast(`初始化异常: ${e}`, 5000);
  });
})();
