(() => {
  const { invoke } = window.__TAURI__.core;
  const canvas = document.getElementById("picker-canvas");
  const ctx = canvas.getContext("2d");

  const MINIMAP_ROI = [0.00, 0.00, 0.28, 0.31];
  const WIND_ROI = [0.43, 0.00, 0.57, 0.14];

  let screenRect = { x: 0, y: 0, width: window.innerWidth, height: window.innerHeight };
  let bgImg = null;
  let dragging = false;
  let p1 = null;
  let p2 = null;

  function resize() {
    canvas.width = window.innerWidth;
    canvas.height = window.innerHeight;
    draw();
  }

  function draw() {
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    if (bgImg) {
      ctx.drawImage(bgImg, 0, 0, w, h);
    }
    ctx.fillStyle = "rgba(8, 15, 30, 0.45)";
    ctx.fillRect(0, 0, w, h);

    if (p1 && p2) {
      const rx = Math.min(p1.x, p2.x);
      const ry = Math.min(p1.y, p2.y);
      const rw = Math.abs(p2.x - p1.x);
      const rh = Math.abs(p2.y - p1.y);

      if (bgImg && rw > 2 && rh > 2) {
        ctx.save();
        ctx.beginPath();
        ctx.rect(rx, ry, rw, rh);
        ctx.clip();
        ctx.drawImage(bgImg, 0, 0, w, h);
        ctx.restore();
      }

      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2.4;
      ctx.setLineDash([]);
      ctx.strokeRect(rx, ry, rw, rh);

      if (rw >= 120 && rh >= 80) {
        const mmX = rx + rw * MINIMAP_ROI[0];
        const mmY = ry + rh * MINIMAP_ROI[1];
        const mmW = rw * (MINIMAP_ROI[2] - MINIMAP_ROI[0]);
        const mmH = rh * (MINIMAP_ROI[3] - MINIMAP_ROI[1]);

        const wiX = rx + rw * WIND_ROI[0];
        const wiY = ry + rh * WIND_ROI[1];
        const wiW = rw * (WIND_ROI[2] - WIND_ROI[0]);
        const wiH = rh * (WIND_ROI[3] - WIND_ROI[1]);

        ctx.setLineDash([6, 4]);
        ctx.lineWidth = 1.8;
        ctx.strokeStyle = "#e879f9";
        ctx.strokeRect(mmX, mmY, mmW, mmH);
        ctx.strokeStyle = "#fbbf24";
        ctx.strokeRect(wiX, wiY, wiW, wiH);
        ctx.setLineDash([]);

        ctx.font = "600 12px 'Segoe UI', 'Noto Sans SC', 'DengXian', 'Microsoft YaHei', sans-serif";
        ctx.fillStyle = "#f0abfc";
        ctx.fillText("小地图识别区", mmX + 6, mmY + 16);
        ctx.fillStyle = "#fde68a";
        ctx.fillText("风标识别区", wiX + 6, wiY + 16);
      }
    }

    // Top guidance banner
    const bw = Math.min(720, w - 40);
    const bx = (w - bw) / 2;
    const by = 18;
    ctx.fillStyle = "rgba(255, 255, 255, 0.94)";
    ctx.strokeStyle = "#2563eb";
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.roundRect(bx, by, bw, 42, 10);
    ctx.fill();
    ctx.stroke();

    ctx.font = "600 13px 'Segoe UI', 'Noto Sans SC', 'DengXian', 'Microsoft YaHei', sans-serif";
    ctx.fillStyle = "#0f172a";
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.fillText(
      "按住左键框选【游戏战斗画面区域】（紫虚线对齐小地图、黄虚线对齐风标） | 右键或 Esc 取消",
      w / 2,
      by + 21
    );
    ctx.textAlign = "left";
    ctx.textBaseline = "alphabetic";
  }

  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape") {
      invoke("cancel_region_picker");
    }
  });

  window.addEventListener("contextmenu", (e) => {
    e.preventDefault();
    invoke("cancel_region_picker");
  });

  canvas.addEventListener("mousedown", (e) => {
    if (e.button === 2) {
      invoke("cancel_region_picker");
      return;
    }
    if (e.button === 0) {
      dragging = true;
      p1 = { x: e.clientX, y: e.clientY };
      p2 = { x: e.clientX, y: e.clientY };
      draw();
    }
  });

  canvas.addEventListener("mousemove", (e) => {
    if (!dragging) return;
    p2 = { x: e.clientX, y: e.clientY };
    draw();
  });

  canvas.addEventListener("mouseup", async (e) => {
    if (e.button !== 0 || !dragging || !p1 || !p2) return;
    dragging = false;
    const rx = Math.min(p1.x, p2.x);
    const ry = Math.min(p1.y, p2.y);
    const rw = Math.abs(p2.x - p1.x);
    const rh = Math.abs(p2.y - p1.y);
    if (rw < 120 || rh < 80) {
      p1 = null;
      p2 = null;
      draw();
      return;
    }
    const sx = screenRect.width / Math.max(1, window.innerWidth);
    const sy = screenRect.height / Math.max(1, window.innerHeight);
    await invoke("commit_game_region", {
      x: Math.round(screenRect.x + rx * sx),
      y: Math.round(screenRect.y + ry * sy),
      width: Math.round(rw * sx),
      height: Math.round(rh * sy),
    });
  });

  window.addEventListener("resize", resize);
  resize();

  invoke("get_picker_capture").then((cap) => {
    if (!cap) return;
    screenRect = cap.screen_rect;
    const img = new Image();
    img.onload = () => {
      bgImg = img;
      draw();
    };
    img.src = cap.image_data_url;
  });
})();
