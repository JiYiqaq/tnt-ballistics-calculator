# TNT 弹道计算器 — 纯 Rust 独立迁移工作区 (`rust/`)

本目录承接 **TNT 弹道计算器（TNT Ballistics Calculator）** 的完整纯 Rust 原生重构方案（6 Crate Workspace + Tauri v2 + Win32 原生悬浮层），已在物理隔离的前提下完成 **Phase 0–6 全量落地、单元测试、Release 构建、便携打包与隔离冒烟验收**。

---

## 一、核心隔离铁律（零侵入现有 Python 主线）

为了确保现有 Python 版（`v2.17.2` 基线）始终独立可用、零回归风险，本目录严格遵守以下四条边界：

1. **源码物理隔离**：全部 Rust 工程、Tauri 前端、黄金测试与文档均位于 `rust/` 目录内；根目录下 `tnt_calc/`、`tests/`、`run.py`、`requirements.txt`、`TNT弹道计算器.spec` 及既有 Python 发布流程**零改动**。
2. **静态资产只读复用**：开发与打包时仅只读引用或单向复制仓库既有的 `assets/`（图标与 22 张 UI 模板）与 `tnt_calc/assets/tnt_minimap_seg.onnx`（3.94 MB 小地图地形分割模型），严禁就地修改上游资产。
3. **运行期数据目录完全隔离**：
   - Python 主线：`%LOCALAPPDATA%\TNTBallisticsCalculator\`
   - 纯 Rust 版：**`%LOCALAPPDATA%\TNTBallisticsCalculatorRust\`**（支持 `TNT_RUST_DATA_DIR` 环境变量覆盖，或在 exe 同级放置 `portable.flag` 启用便携目录；开发态 `cargo run` 默认写入 `rust/.local_data/`）。
   - 两套程序可同时运行实机对比，配置（`profiles.json`）、DPAPI 加密保险库（`automation_vault.json`）、私服状态（`automation_state.json`）、战局记忆（`battle_memory.json`）与日志（`battle_logs/`）互不覆盖。
4. **构建产物不污染 Git**：`rust/target/`、`rust/dist/`、`rust/release/`、`rust/.local_data/` 均已纳入 `.gitignore`。

---

## 二、工作区结构（6 Crates + 零构建链前端）

```text
rust/
├── Cargo.toml                  # 6-crate Cargo Workspace (release: opt-level=3, lto="thin", strip="symbols")
├── README.md                   # 本说明：隔离规范、实测对比与 cmd 构建/运行命令
├── MIGRATION_PLAN.md           # 39 个 Python 模块 → 6 Crate 映射与 Phase 0–6 完工记录
├── golden/                     # 离线黄金对照样例（数值与视觉一致性基线）
├── frontend/                   # 零 npm/Vite 构建链的轻量原生 HTML/CSS/ES 前端
│   ├── index.html / app.css / app.js   # 三模式主控台（🎯 实时辅助 / ⚔ 对战 AI / 🤖 挂机一条龙 + 弹道画布 + 设置标定 + DPAPI 账号库）
│   ├── hud.html / hud.js               # Win32 WS_EX_NOACTIVATE 置顶不抢焦点迷你悬浮窗 (F2)
│   └── picker.html / picker.js         # 全屏虚线对齐区域框选叠加层 (F3)
└── crates/
    ├── tnt-core/               # 物理弹道 ODE、300 点参考表、风力/全参校准、配置契约、私服注册表 (6 tests)
    ├── tnt-platform/           # Win32 窗口跟踪/GDI 抓屏、直连 ADB Smart-Socket、雷电多开管理、DPAPI 加密库、崩溃守护、脱敏反馈包 (5 tests)
    ├── tnt-vision/             # 无分支 HSV、FFT 模板 NCC、风标 OCR、HUD/血条/背包检测、ONNX 地形与顶棚分割 (4 tests)
    ├── tnt-ai/                 # 力度条 OLS 在线标定、角度盘 OCR (>90° 消歧)、道具槽位识别、越障/破障/纸飞机脱困、战局记忆 (5 tests)
    ├── tnt-automation/         # 对局录制与磁盘预算熔断、两阶段每日签到、战前装备核对、神枪手+自伤/真弹道状态机、多开看门狗编排 (3 tests)
    └── tnt-app/                # Tauri v2 桌面主程序、Win32 悬浮窗扩展样式、全局热键 (F2/F3/F4/F6)、全量 IPC 命令 (1 test)
```

---

## 三、实测性能与体积对比（纯 Rust 版 vs Python `v2.17.2`）

实测环境：Windows x64，`rustc 1.101.0` (MSVC 14.44)，WebView2 `147.0.3912.98`，ONNX 推理统一采用 `CPUExecutionProvider`（`onnxruntime.dll` 动态加载）：

| 对比指标 | Python `v2.17.2` 基线 | 纯 Rust 版 (`release`) | 实测提升 / 变化 |
| --- | --- | --- | --- |
| 主程序体积 | `58.04 MB` (`TNT弹道计算器.exe`) | **`13.85 MB`** (`TNT弹道计算器_Rust.exe`) | **缩小 4.2×（-76.1%）** |
| 完整外发 ZIP 体积（含 ONNX + 模板） | `59.66 MB` | **`15.91 MB`** | **缩小 3.75×（-73.3%）** |
| 冷启动至主窗口就绪 | PyInstaller 解压 `_MEI` 约数秒 | **`231 ms`**（零解压原生启动） | 瞬时启动 |
| 空闲工作集内存（含 WebView2 宿主进程） | — | **`68.74 MB`** | 轻量化常驻 |
| 300 点基准表全量求解 (`tnt-core`) | `55.15 ms` | **`1.475 ms`**（`MAE=0.10556` 等价） | **提速 37.4×** |
| 单次 `analyze_rois` 含冷 ONNX 推理 | `77.65 ms` | **`33.28 ms`** | **提速 2.33×** |
| 单次 `analyze_rois` 命中地形缓存 | `~77.65 ms` | **`7.43 ms`** | **提速 10.45×** |
| Rust 工作区测试与静态检查 | — | **24/24 全绿，Clippy 0 告警** | 完整覆盖 |

> **硬件与推理设备披露**：本机虽配备 `NVIDIA GeForce GTX 1650 Ti` (4 GB)，但 `TNTMinimapSegNet` 仅 1.03M 参数（3.94 MB），在 `CPUExecutionProvider` 下 Release 实测冷帧 `33.28 ms`、缓存帧 `7.43 ms` 已远高于 200 ms 采集周期，同时避免捆绑 400+ MB CUDA 运行库并确保任意无独显玩家机开箱即用。

---

## 四、常用构建、测试与运行命令（VS Code `cmd`）

运行全工作区静态检查与 24 项单元/一致性测试：
```cmd
cd /d "g:\tnt\rust" && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

编译 Release 原生桌面端（产物位于 `g:\tnt\rust\target\release\tnt-app.exe`）：
```cmd
cd /d "g:\tnt\rust" && cargo build --release -p tnt-app
```

直接运行本地组装好的独立便携版（零 Python 依赖，数据写入 `%LOCALAPPDATA%\TNTBallisticsCalculatorRust\`）：
```cmd
cd /d "g:\tnt\rust\dist\TNT弹道计算器_Rust" && start "" "TNT弹道计算器_Rust.exe"
```

运行物理弹道与视觉 ONNX Release 性能基准：
```cmd
cd /d "g:\tnt\rust" && cargo run --release -p tnt-core --example bench_physics && cargo test --release -p tnt-vision -- --nocapture
```
