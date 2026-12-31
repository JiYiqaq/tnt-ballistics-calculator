(() => {
  const { invoke } = window.__TAURI__.core;
  const { listen } = window.__TAURI__.event;
  const currentWin = window.__TAURI__.window.getCurrentWindow();

  let teamOrder = ["auto", "blue", "red"];
  let teamIdx = 0;

  const btnTeam = document.getElementById("hud-team");
  const btnExpand = document.getElementById("hud-expand");
  const btnHide = document.getElementById("hud-hide");
  const lblScene = document.getElementById("hud-scene");
  const lblWind = document.getElementById("hud-wind");
  const lblDx = document.getElementById("hud-dx");
  const lblDy = document.getElementById("hud-dy");
  const lblWarn = document.getElementById("hud-warn");
  const tiersWrap = document.getElementById("hud-tiers");

  function renderTeamBtn(team, autoLocked) {
    btnTeam.classList.remove("blue", "red", "auto");
    if (team === "blue") {
      btnTeam.classList.add("blue");
      btnTeam.textContent = autoLocked ? "蓝*" : "蓝";
    } else if (team === "red") {
      btnTeam.classList.add("red");
      btnTeam.textContent = autoLocked ? "红*" : "红";
    } else {
      btnTeam.classList.add("auto");
      btnTeam.textContent = "自";
    }
  }

  function renderPayload(p) {
    if (!p) return;
    renderTeamBtn(p.self_team || "auto", !!p.team_auto_locked);
    lblScene.textContent = p.running ? (p.scene_label || "识别中") : "已停止";
    const wSign = p.wind_eff > 0.05 ? "+" : "";
    lblWind.textContent = `风 ${wSign}${(p.wind_eff || 0).toFixed(1)}`;
    lblDx.textContent = p.dx != null ? `dx ${p.dx.toFixed(1)}` : "dx --";
    lblDy.textContent = p.dy != null ? `dy ${p.dy >= 0 ? "+" : ""}${p.dy.toFixed(1)}` : "dy --";
    lblWarn.style.display = p.turn_around_warning ? "block" : "none";

    const tiers = Array.isArray(p.tiers) ? p.tiers : [];
    const defaults = ["高抛", "半抛", "低抛"];
    tiersWrap.innerHTML = defaults.map((name, idx) => {
      const t = tiers[idx];
      if (!t) {
        return `<div class="hud-tier">
          <div class="hud-t-head"><span>${name}</span><span class="hud-badge clear">--</span></div>
          <div class="hud-t-vals"><span class="hud-ang">--°</span><span class="hud-pwr">--</span></div>
        </div>`;
      }
      const kind = t.badge_kind || "clear";
      return `<div class="hud-tier ${kind}">
        <div class="hud-t-head"><span>${t.tier_name}</span><span class="hud-badge ${kind}">${t.badge_text}</span></div>
        <div class="hud-t-vals"><span class="hud-ang">${Math.round(t.angle_deg)}°</span><span class="hud-pwr">${t.force.toFixed(1)}</span></div>
      </div>`;
    }).join("");
  }

  btnTeam.addEventListener("click", async () => {
    teamIdx = (teamIdx + 1) % teamOrder.length;
    const next = teamOrder[teamIdx];
    await invoke("set_live_team", { team: next });
    renderTeamBtn(next, false);
  });

  btnExpand.addEventListener("click", async () => {
    await invoke("show_main_window");
  });

  btnHide.addEventListener("click", async () => {
    await invoke("toggle_mini_hud", { show: false });
  });

  // Persist HUD window position after user drags it
  let posTimer = null;
  currentWin.onMoved(({ payload }) => {
    clearTimeout(posTimer);
    posTimer = setTimeout(() => {
      invoke("save_hud_position", { x: Math.round(payload.x), y: Math.round(payload.y) });
    }, 350);
  });

  listen("live-update", (ev) => renderPayload(ev.payload));
  invoke("get_live_snapshot").then(renderPayload).catch(() => {});
})();
