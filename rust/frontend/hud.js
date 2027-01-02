(() => {
  const { invoke } = window.__TAURI__.core;
  const { listen } = window.__TAURI__.event;

  const teamOrder = ["auto", "blue", "red"];
  let teamIdx = 0;
  let lastTeamKey = "";
  let lastWaitingHtml = "";
  let lastTiersHtml = "";

  const shell = document.getElementById("hud-shell");
  const btnTeam = document.getElementById("hud-team");
  const btnExpand = document.getElementById("hud-expand");
  const btnHide = document.getElementById("hud-hide");
  const btnEnemy = document.getElementById("hud-enemy");
  const lblDist = document.getElementById("hud-dist");
  const lblWind = document.getElementById("hud-wind");
  const lblWaiting = document.getElementById("hud-waiting");
  const tiersWrap = document.getElementById("hud-tiers");
  const lblDial = document.getElementById("hud-dial");

  async function closeHud() {
    try {
      await invoke("toggle_mini_hud", { show: false });
    } catch (_) {
      try {
        await window.__TAURI__.window.getCurrentWindow().hide();
      } catch (__) {}
    }
  }

  function renderTeamBtn(team, autoLocked) {
    const key = `${team}:${autoLocked ? 1 : 0}`;
    if (key === lastTeamKey) return;
    lastTeamKey = key;
    btnTeam.classList.remove("blue", "red", "auto");
    if (team === "blue") {
      btnTeam.classList.add("blue");
      btnTeam.textContent = autoLocked ? "蓝" : "蓝";
      btnTeam.title = autoLocked ? "我方蓝队（本局已锁定，点击可手动切换）" : "我方蓝队（点击切换）";
    } else if (team === "red") {
      btnTeam.classList.add("red");
      btnTeam.textContent = autoLocked ? "红" : "红";
      btnTeam.title = autoLocked ? "我方红队（本局已锁定，点击可手动切换）" : "我方红队（点击切换）";
    } else {
      btnTeam.classList.add("auto");
      btnTeam.textContent = "自";
      btnTeam.title = "自动识别阵营（点击手动切换）";
    }
  }

  function renderPayload(p) {
    if (!p) return;
    renderTeamBtn(p.self_team || "auto", !!p.team_auto_locked);

    const tiers = Array.isArray(p.tiers) ? p.tiers : [];
    const locked = !!p.running && p.dx != null && p.dy != null && tiers.length > 0;

    if (locked && p.enemy_count > 1) {
      btnEnemy.style.display = "block";
      btnEnemy.textContent = `切敌 ${p.enemy_index + 1}/${p.enemy_count}`;
    } else {
      btnEnemy.style.display = "none";
    }

    if (!locked) {
      shell.classList.remove("my-turn", "all-blocked", "charging");
      lblDist.classList.add("waiting");
      lblDist.textContent = p.running ? `◐ ${p.scene_label || "搜窗中"}` : "● 已停止";
      lblWind.className = "hud-wind";
      lblWind.textContent = p.running ? (p.capture_status || "自动跟随中").slice(0, 11) : "按 F2 开启识别";
      lblWaiting.style.display = "flex";
      const waitHtml = p.running ? "等待进入<br />战斗画面..." : "实时识别未开<br />按 F2 启动";
      if (waitHtml !== lastWaitingHtml) {
        lastWaitingHtml = waitHtml;
        lblWaiting.innerHTML = waitHtml;
      }
      tiersWrap.style.display = "none";
      lblDial.style.display = "none";
      return;
    }

    lblWaiting.style.display = "none";
    tiersWrap.style.display = "flex";

    // Distance & elevation (compact for 112px slim HUD)
    const elevTxt = Math.abs(p.dy) < 0.25
      ? "平"
      : (p.dy > 0 ? `高${p.dy.toFixed(1)}` : `低${Math.abs(p.dy).toFixed(1)}`);
    lblDist.classList.remove("waiting");
    lblDist.textContent = `${p.dx.toFixed(1)}距·${elevTxt}`;

    // Direction & Wind
    const wEff = p.wind_eff || 0;
    const wTxt = Math.abs(wEff) < 0.05
      ? "无风"
      : (wEff > 0 ? `顺+${wEff.toFixed(1)}` : `逆${wEff.toFixed(1)}`);
    lblWind.className = "hud-wind";
    if (p.turn_around_warning) {
      lblWind.classList.add("turn-warn");
      const turnTxt = (p.facing || 1) > 0 ? "转右→" : "←转左";
      lblWind.textContent = `${turnTxt}·${wTxt}`;
    } else {
      const dirTxt = (p.facing || 1) >= 0 ? "右→" : "←左";
      if (wEff > 0.05) lblWind.classList.add("tail");
      else if (wEff < -0.05) lblWind.classList.add("head");
      lblWind.textContent = `${dirTxt}·${wTxt}`;
    }

    const allBlocked = tiers.every((t) => t.blocked) || tiers.some((t) => t.is_dig_fallback);
    const charging = !!p.charging_locked;
    shell.classList.toggle("all-blocked", allBlocked);
    shell.classList.toggle("charging", !allBlocked && charging);
    shell.classList.toggle("my-turn", !allBlocked && !charging && !!p.pass_visible);

    const tierCls = ["t-high", "t-half", "t-low"];
    const nextTiersHtml = tiers.slice(0, 3).map((t, idx) => {
      const kind = t.badge_kind || "clear";
      return `<div class="hud-tier ${tierCls[idx] || ""} ${kind}">
        <div class="hud-t-head">
          <span class="hud-t-left"><span class="hud-dot"></span><span class="hud-t-name">${t.tier_name}</span></span>
          <span class="hud-badge ${kind}">${t.badge_text}</span>
        </div>
        <div class="hud-t-vals">
          <span class="hud-ang">${Math.round(t.angle_deg)}°</span>
          <span class="hud-pwr">${t.force.toFixed(1)}</span>
        </div>
      </div>`;
    }).join("");
    if (nextTiersHtml !== lastTiersHtml) {
      lastTiersHtml = nextTiersHtml;
      tiersWrap.innerHTML = nextTiersHtml;
    }

    if (charging) {
      lblDial.style.display = "block";
      lblDial.classList.remove("blocked");
      lblDial.classList.add("charging");
      if (p.dial_angle_deg != null && p.live_dial_force != null) {
        lblDial.textContent = `⚡锁${Math.round(p.dial_angle_deg)}°→${p.live_dial_force.toFixed(1)}`;
      } else {
        lblDial.textContent = "⚡蓄力锁定";
      }
    } else if (p.dial_angle_deg != null && p.live_dial_force != null) {
      lblDial.style.display = "block";
      lblDial.classList.remove("charging");
      lblDial.classList.toggle("blocked", !!p.live_dial_blocked);
      lblDial.textContent = `现${Math.round(p.dial_angle_deg)}°→${p.live_dial_force.toFixed(1)} ${p.live_dial_blocked ? "挡" : "✓"}`;
    } else {
      lblDial.style.display = "none";
    }
  }

  // Prevent drag region from intercepting clicks on interactive buttons
  [btnTeam, btnExpand, btnHide, btnEnemy].forEach((b) => {
    b.addEventListener("mousedown", (e) => e.stopPropagation());
  });

  btnTeam.addEventListener("click", async (e) => {
    e.stopPropagation();
    teamIdx = (teamIdx + 1) % teamOrder.length;
    const next = teamOrder[teamIdx];
    await invoke("set_live_team", { team: next });
    renderTeamBtn(next, false);
  });

  btnExpand.addEventListener("click", async (e) => {
    e.stopPropagation();
    await invoke("show_main_window");
  });

  btnHide.addEventListener("click", (e) => {
    e.stopPropagation();
    closeHud();
  });

  btnEnemy.addEventListener("click", async (e) => {
    e.stopPropagation();
    await invoke("cycle_live_enemy");
  });

  window.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    closeHud();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") closeHud();
  });

  try {
    const currentWin = window.__TAURI__.window.getCurrentWindow();
    let posTimer = null;
    currentWin.onMoved(({ payload }) => {
      clearTimeout(posTimer);
      posTimer = setTimeout(() => {
        invoke("save_hud_position", { x: Math.round(payload.x), y: Math.round(payload.y) });
      }, 350);
    });
  } catch (_) {}

  listen("live-update", (ev) => renderPayload(ev.payload));
  invoke("get_live_snapshot").then(renderPayload).catch(() => {});
})();
