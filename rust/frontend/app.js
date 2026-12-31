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

    // Tab 1 manual calculator state
    selectedTierIdx: 0,
    facing: 1, // +1 right, -1 left
    windDir: 0, // -1 left, 0 calm, +1 right
    windMag: 0.0,
    customAngle: 65.0,
    liveDialAngle: null,
    lastTiers: [],
    lastStrategies: [],
    lastCustomPoints: [],
    lastDx: 10.0,
    lastDy: 0.0,
    lastWindEff: 0.0,

    // Running states
    liveRunning: false,
    pvpRunning: false,
    afkRunning: false,
    hudVisible: false,
    activeTab: "assist",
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

  // ==================== Top Bar Always-on-Top & HUD Sync ====================
  function syncOntopButton(on) {
    const b = $("btn-ontop");
    b.classList.toggle("active", !!on);
    b.textContent = on ? "📌 已置顶" : "📌 置顶";
  }

  function syncHudButton(vis) {
    state.hudVisible = !!vis;
    const b = $("btn-hud");
    b.classList.toggle("active", state.hudVisible);
    b.textContent = state.hudVisible ? "关闭浮窗" : "浮窗 HUD";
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

    const padL = 40, padR = 24, padT = 26, padB = 26;
    const plotW = Math.max(40, W - padL - padR);
    const plotH = Math.max(40, H - padT - padB);
    const toX = (x) => padL + (x / Math.max(0.5, maxX)) * plotW;
    const toY = (y) => padT + ((maxY - y) / Math.max(0.5, maxY - minY)) * plotH;

    // Grid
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
      ctx.fillText(gx.toFixed(0), sx - 4, H - 9);
    }

    // Zero elevation line
    const y0 = toY(0);
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(padL, y0);
    ctx.lineTo(W - padR, y0);
    ctx.stroke();
    ctx.setLineDash([]);

    // 3 Tier Curves (高抛 purple-blue, 半抛 emerald, 低抛 sky)
    const colors = ["#c084fc", "#34d399", "#38bdf8"];
    tiers.forEach((t, i) => {
      const pts = t.points || [];
      if (pts.length < 2) return;
      const isSel = i === state.selectedTierIdx;
      ctx.strokeStyle = colors[i % colors.length];
      ctx.globalAlpha = isSel ? 1.0 : 0.38;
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
        ctx.font = "600 12px 'Segoe UI', 'Noto Sans SC', 'DengXian', 'Microsoft YaHei', sans-serif";
        ctx.fillText(
          `${t.tier_name} ${Math.round(t.angle_deg)}° / ${t.force.toFixed(1)}力 (${t.badge_text})`,
          Math.min(W - 196, Math.max(padL + 6, toX(apexPt[0]) - 65)),
          Math.max(18, toY(apexPt[1]) - 8)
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

    // Launcher & Target dots
    ctx.fillStyle = "#3b82f6";
    ctx.beginPath();
    ctx.arc(toX(0), toY(0), 5.5, 0, Math.PI * 2);
    ctx.fill();
    ctx.fillStyle = "#ef4444";
    ctx.beginPath();
    ctx.arc(toX(dx), toY(dy), 6, 0, Math.PI * 2);
    ctx.fill();

    // Wind badge top-right
    const w = state.lastWindEff || 0;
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
    state.lastStrategies = strategies || [];
    const tbody = $("tbody-strategies");
    if (state.lastStrategies.length === 0) {
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);">当前参数无可解弹道</td></tr>`;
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

  // ==================== Live Assist Event Handling ====================
  function applyLivePayload(p) {
    if (!p) return;
    state.liveRunning = !!p.running;
    const btn = $("btn-live-toggle");
    if (state.liveRunning) {
      btn.textContent = "■ 停止实时识别 (F2)";
      btn.className = "btn btn-danger";
    } else {
      btn.textContent = "▶ 开始实时识别 (F2)";
      btn.className = "btn btn-primary";
    }

    const stPill = $("lbl-live-status");
    stPill.textContent = p.capture_status || (p.running ? "运行中" : "未启动 · 可下方手动验算");
    stPill.className = "status-pill" + (p.running ? " live" : "");
    $("lbl-frame-ms").textContent = p.frame_ms ? `${p.frame_ms.toFixed(1)} ms` : "-- ms";

    if (!p.running) {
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
      $("lbl-live-dial-text").textContent =
        `当前角盘 ${Math.round(p.dial_angle_deg)}° → 实算 ${p.live_dial_force.toFixed(1)} 力  ${p.live_dial_blocked ? "⚠ 路径有障碍" : "✓ 路径畅通"}`;
    } else {
      state.liveDialAngle = null;
      dialBar.style.display = "none";
    }

    if (p.minimap_preview_url) {
      $("live-minimap-row").style.display = "flex";
      $("img-live-mm").src = p.minimap_preview_url;
    }

    if (p.dx != null && p.dy != null) {
      state.lastDx = p.dx;
      state.lastDy = p.dy;
      state.lastWindEff = p.wind_eff || 0;
      state.lastCustomPoints = [];
      renderTierCards(p.tiers || []);
      renderStrategyTable(p.strategies || []);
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
    if (state.config) {
      $("pvp-emu").value = String(state.config.pvp_emulator_index ?? 0);
      $("afk-emu").value = String(state.config.auto_emulator_index ?? 0);
    }
    fillServerSelectFor("pvp-emu", "pvp-srv", $("pvp-srv").value || state.config?.pvp_server_id);
    fillServerSelectFor("afk-emu", "afk-srv", $("afk-srv").value || state.config?.auto_server_id);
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

    const vaHtml = state.servers.map((s) => {
      const desc = s.drop_summary || `每日${s.daily_match_quota}局`;
      return `<option value="${escHtml(s.server_id)}">${escHtml(s.name)} (${escHtml(desc)})</option>`;
    }).join("");
    $("va-srv").innerHTML = vaHtml;

    fillPvpAccountSelect($("pvp-acc").value || state.config?.pvp_account_id);
    fillAfkAccountSelect($("afk-acc").value || state.config?.auto_account_id);
    updateAfkRuleHint();
    syncAfkMatchLimitUi();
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
    const useSniper = $("afk-use-sniper").checked;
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
    const respectQuota = $("afk-respect-quota").checked;
    const postAct = $("afk-post-action").value;
    const isContinue = postAct === "continue_farming";
    const lbl = $("afk-matches-lbl");
    const pill = $("afk-quota-pill");
    const inpWrap = $("afk-matches-input-wrap");

    if (respectQuota && !isContinue) {
      lbl.textContent = "配额局数";
      const srv = state.servers.find((s) => s.server_id === $("afk-srv").value);
      const acc = state.accounts.find((a) => a.account_id === $("afk-acc").value);
      const defQ = srv ? srv.daily_match_quota : 15;
      if (acc && srv) {
        const rem = accountRemaining(srv, acc);
        const q = serverQuota(srv, acc);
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

  // Lock controls while automation worker is active (exact Python parity)
  function setPvpControlsLocked(locked) {
    const ids = [
      "pvp-max-matches", "pvp-auto-start", "pvp-emu", "btn-pvp-refresh-emu",
      "pvp-srv", "btn-pvp-scan", "btn-pvp-manage-srv", "pvp-acc", "btn-pvp-manage-acc",
      "pvp-auto-boot", "pvp-auto-login", "pvp-auto-room", "pvp-watchdog", "pvp-post-action",
      "pvp-tactic", "pvp-slope-walk", "pvp-flight", "pvp-props", "pvp-ult", "pvp-ult-pierce",
      "pvp-auto-popups", "pvp-quick-flip",
    ];
    ids.forEach((id) => {
      const el = $(id);
      if (el) el.disabled = locked;
    });
  }

  function setAfkControlsLocked(locked) {
    const ids = [
      "btn-afk-batch", "afk-emu", "btn-afk-refresh-emu",
      "afk-srv", "btn-afk-scan", "btn-afk-manage-srv", "afk-acc", "btn-afk-manage-acc",
      "afk-auto-boot", "afk-auto-login", "afk-verify-loadout", "afk-enter-room",
      "afk-watchdog", "afk-respect-quota", "afk-daily-signin", "afk-post-action",
      "afk-use-sniper", "afk-turn-action", "afk-max-matches", "afk-auto-popups", "afk-quick-flip",
    ];
    ids.forEach((id) => {
      const el = $(id);
      if (el) el.disabled = locked;
    });
    syncAfkStrategyInputs();
  }

  // ==================== PvP & AFK Monitor Rendering ====================
  function renderPvpStats(running, st, previewUrl) {
    state.pvpRunning = !!running;
    setPvpControlsLocked(state.pvpRunning);
    const btn = $("btn-pvp-toggle");
    btn.textContent = running ? "■ 急停 AI 对战 (F4)" : "⚔ 一键全自动 AI 对战 (F4)";
    btn.className = running ? "btn btn-primary btn-lg" : "btn btn-danger btn-lg";

    if (st) {
      const lbl = $("pvp-state-label");
      lbl.textContent = `● ${st.state_label || (running ? "运行中" : "待命中")}`;
      lbl.className = "monitor-state" + (st.state === "ERROR" ? " error" : (running ? " pvp-running" : ""));
      if (st.detail) $("pvp-detail").textContent = st.detail;
      $("pvp-m-time").textContent = fmtTime(st.elapsed_secs);

      const hitPart = (st.ballistic_evaluated || 0) > 0
        ? `（命中 ${st.ballistic_hits || 0}/${st.ballistic_evaluated}）`
        : "";
      const flightPart = (st.flight_escapes || 0) > 0
        ? ` · 飞行换位 ${st.flight_escapes}`
        : "";
      const pwrPart = st.last_power_mark != null ? `${st.last_power_mark.toFixed(1)}` : "--";
      $("pvp-counters").textContent =
        `已完成 ${st.matches_completed || 0} 局 · 真弹道强攻 ${st.ballistic_shots || 0} 次${hitPart}${flightPart} · 关弹窗 ${st.popups_dismissed || 0} · 最近实测红标力度 ${pwrPart}`;
    } else if (!running) {
      $("pvp-state-label").textContent = "● 待命中";
      $("pvp-state-label").className = "monitor-state";
    }
    if (previewUrl) {
      $("pvp-preview-box").innerHTML = `<img src="${previewUrl}" alt="对战实时画面" />`;
    }
  }

  function renderAfkStats(running, st, previewUrl) {
    state.afkRunning = !!running;
    setAfkControlsLocked(state.afkRunning);
    const btn = $("btn-afk-toggle");
    btn.textContent = running ? "■ 急停挂机 (F4)" : "● 一键全自动挂机 (F4)";
    btn.className = running ? "btn btn-danger btn-lg" : "btn btn-primary btn-lg";

    if (st) {
      const lbl = $("afk-state-label");
      lbl.textContent = `● ${st.state_label || (running ? "运行中" : "已停止")}`;
      lbl.className = "monitor-state" + (st.state === "ERROR" ? " error" : (running ? " running" : ""));
      if (st.detail) $("afk-detail").textContent = st.detail;
      $("afk-m-time").textContent = fmtTime(st.elapsed_secs);

      const passPart = (st.pass_turns || 0) > 0 ? ` · PASS跳过 ${st.pass_turns}` : "";
      const pwrPart = st.last_power_mark != null ? `${st.last_power_mark.toFixed(1)}` : "--";
      $("afk-counters").textContent =
        `已完成 ${st.matches_completed || 0} 局 · 神枪手 ${st.sniper_shots || 0} · 冷却自伤 ${st.self_shots || 0}${passPart} · 关弹窗 ${st.popups_dismissed || 0} · 自伤力度 ${pwrPart}`;
    } else if (!running) {
      $("afk-state-label").textContent = "● 已停止";
      $("afk-state-label").className = "monitor-state";
    }
    if (previewUrl) {
      $("afk-preview-box").innerHTML = `<img src="${previewUrl}" alt="挂机实时画面" />`;
    }
  }

  function appendConsoleLine(elId, line) {
    const el = $(elId);
    el.textContent += (el.textContent ? "\n" : "") + line;
    el.scrollTop = el.scrollHeight;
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
    $("set-global-hk").checked = !!cfg.global_hotkeys;
    $("set-auto-hud").checked = !!cfg.auto_mini_hud;
    $("set-record").checked = !!cfg.record_matches;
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
      tbody.innerHTML = `<tr><td colspan="6" style="text-align:center;color:var(--text-dim);">尚未保存账号，请在下方表单添加</td></tr>`;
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
        <td>${a.has_password ? "🔒已存密文" : "⚠未设密码"}</td>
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
        $("va-enabled").checked = !!acc.enabled;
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
    $("sv-eq-chalice").checked = eqKeys.has("forbidden_blood_chalice");
    $("sv-eq-handheld").checked = eqKeys.has("handheld_weapon");
    $("sv-eq-monocle").checked = eqKeys.has("monocle_lens");
    $("sv-eq-azure").checked = eqKeys.has("azure_star");
    const std = new Set(["forbidden_blood_chalice", "handheld_weapon", "monocle_lens", "azure_star"]);
    state.selectedServerCustomRules = (srv.required_equipments || []).filter((r) => !std.has(r.key));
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
  }

  function renderBatchTable() {
    const tbody = $("tbody-batch");
    if (state.batchJobs.length === 0) {
      tbody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-dim);">队列为空，可点击上方快捷导入或下方逐条添加</td></tr>`;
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

  function openBatchModal() {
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
    $("batch-concurrent").checked = !!state.config?.auto_concurrent_multi;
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

    // PvP controls
    $("pvp-max-matches").value = cfg.pvp_max_matches ?? 1;
    syncPvpMaxUnit();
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
    $("pvp-quick-flip").checked = !!cfg.pvp_quick_flip;
    $("pvp-auto-popups").checked = !!cfg.pvp_auto_popups;

    // AFK controls
    $("afk-auto-boot").checked = !!cfg.auto_boot_emulator;
    $("afk-auto-login").checked = !!cfg.auto_launch_login;
    $("afk-daily-signin").checked = !!cfg.auto_daily_signin;
    $("afk-verify-loadout").checked = !!cfg.auto_verify_loadout;
    $("afk-enter-room").checked = !!cfg.auto_enter_room;
    $("afk-watchdog").checked = !!cfg.auto_watchdog;
    $("afk-respect-quota").checked = !!cfg.auto_respect_quota;
    $("afk-post-action").value = cfg.auto_post_action || "none";
    $("afk-use-sniper").checked = !!cfg.farm_use_sniper;
    $("afk-turn-action").value = cfg.farm_afk_turn_action || "self_damage";
    $("afk-buff-taps").value = cfg.farm_self_buff_taps ?? 2;
    $("afk-hold-ms").value = cfg.farm_self_fire_hold_ms ?? 65;
    $("afk-move-ms").value = cfg.farm_self_move_ms ?? 240;
    $("afk-max-matches").value = cfg.farm_max_matches ?? 0;
    $("afk-quick-flip").checked = !!cfg.farm_quick_flip;
    $("afk-auto-popups").checked = !!cfg.farm_auto_popups;

    syncAfkStrategyInputs();
    syncAfkMatchLimitUi();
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
      c.global_hotkeys = $("set-global-hk").checked;
      c.auto_mini_hud = $("set-auto-hud").checked;
      c.record_matches = $("set-record").checked;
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
          enabled: $("va-enabled").checked,
          daily_target_override: parseInt($("va-quota").value, 10) || 0,
        },
      });
      $("va-pass").value = "";
      renderAccountsTable();
      fillPvpAccountSelect($("pvp-acc").value);
      fillAfkAccountSelect($("afk-acc").value);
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
    $("sv-eq-chalice").checked = true;
    $("sv-eq-handheld").checked = true;
    $("sv-eq-monocle").checked = true;
    $("sv-eq-azure").checked = false;
    state.selectedServerCustomRules = [];
    $("btn-sv-del").disabled = true;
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
    if ($("sv-eq-chalice").checked) {
      rules.push({
        key: "forbidden_blood_chalice",
        label: "禁忌血杯（扣血宝物）",
        slot_category: "talisman",
        enabled: true,
        template_relpath: "assets/templates/common/chalice_icon_raw.png",
      });
    }
    if ($("sv-eq-handheld").checked) {
      rules.push({
        key: "handheld_weapon",
        label: "手持类武器（神枪手前置）",
        slot_category: "weapon",
        enabled: true,
        template_relpath: "",
      });
    }
    if ($("sv-eq-monocle").checked) {
      rules.push({
        key: "monocle_lens",
        label: "镜片（对局掉落装）",
        slot_category: "equipment",
        enabled: true,
        template_relpath: "",
      });
    }
    if ($("sv-eq-azure").checked) {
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
  $("btn-afk-batch").addEventListener("click", openBatchModal);
  $("btn-batch-all-one").addEventListener("click", () => {
    const emuIdx = parseInt($("afk-emu").value, 10) || 0;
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
      showToast("队列为空，请先导入或添加至少一个挂机账号任务");
      return;
    }
    const concurrent = $("batch-concurrent").checked;
    closeAllModals();
    await startAfkWithJobs(state.batchJobs, concurrent);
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

  // AFK controls
  $("afk-use-sniper").addEventListener("change", syncAfkStrategyInputs);
  $("afk-turn-action").addEventListener("change", syncAfkStrategyInputs);
  $("afk-respect-quota").addEventListener("change", syncAfkMatchLimitUi);
  $("afk-post-action").addEventListener("change", syncAfkMatchLimitUi);
  $("afk-max-matches").addEventListener("input", syncAfkMatchLimitUi);

  async function startAfkWithJobs(jobs, concurrentMulti) {
    try {
      await invoke("start_afk_orchestrator", {
        req: {
          jobs,
          auto_boot_emulator: $("afk-auto-boot").checked,
          auto_launch_and_login: $("afk-auto-login").checked,
          auto_daily_signin: $("afk-daily-signin").checked,
          verify_and_equip_loadout: $("afk-verify-loadout").checked,
          auto_enter_hall_create_room: $("afk-enter-room").checked,
          watchdog_auto_heal: $("afk-watchdog").checked,
          respect_daily_quota: $("afk-respect-quota").checked,
          post_finish_action: $("afk-post-action").value,
          concurrent_multi_instance: !!concurrentMulti,
          use_sniper_skill: $("afk-use-sniper").checked,
          afk_turn_action: $("afk-turn-action").value,
          self_buff_taps: parseInt($("afk-buff-taps").value, 10) || 2,
          self_move_hold_ms: parseInt($("afk-move-ms").value, 10) || 0,
          self_fire_hold_ms: parseInt($("afk-hold-ms").value, 10) || 65,
          manual_max_matches: parseInt($("afk-max-matches").value, 10) || 0,
          auto_dismiss_popups: $("afk-auto-popups").checked,
          quick_flip_card: $("afk-quick-flip").checked,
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
    showToast(`挂机已停止: ${ev.payload}`);
  });
  listen("ledger-updated", async () => {
    state.accounts = await invoke("list_accounts", { serverId: null });
    renderAccountsTable();
    fillPvpAccountSelect($("pvp-acc").value);
    fillAfkAccountSelect($("afk-acc").value);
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
    $("settings-modal-title").textContent = `⚙ 基础与采集设置 · v${boot.app_version}`;
    state.installedByInstance = boot.installed_servers_by_instance || {};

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
    fillAllServerSelects();
    renderAccountsTable();

    invoke("list_emulator_instances").then((list) => {
      state.emulators = list;
      fillEmulatorSelects();
    }).catch(() => {});

    applyLivePayload(boot.live_snapshot);
    setCustomAngle(65.0, false);
    await recalcManual();
  }

  init().catch((e) => {
    console.error("Bootstrap error:", e);
    showToast(`初始化异常: ${e}`, 5000);
  });
})();
