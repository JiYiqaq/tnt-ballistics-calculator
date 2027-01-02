# TNT 弹道计算器 — 纯 Rust 主线工作区 (`rust/`)

本目录为 **TNT 弹道计算器（v3.0.0+）** 的正式纯 Rust 原生主线工程（6 Crate Workspace + Tauri v2 + Win32 原生悬浮层 + 动态 ONNX Runtime 推理）。旧版 Python `v2.17.2` 源码已永久归档于 Git 标签 `legacy-python-v2.17.2`。

---

## 一、工作区结构（6 Crates + 零构建链前端）

```text
rust/
├── Cargo.toml                  # 6-crate Cargo Workspace (release: opt-level=3, lto="thin", strip="symbols")
├── build_release.ps1           # 一键 Release 编译 + 隔离冒烟测试 + 生成 dist/ 与 release/ 干净外发包
├── README.md                   # 本说明：架构目录、依赖路径与 cmd 构建命令
├── MIGRATION_PLAN.md           # 迁移架构设计与历史阶段记录
├── golden/                     # 离线黄金对照样例（锚定 300 点物理表与视觉一致性的回归基线）
├── vendor/                     # 本地 gitignored 运行库目录（存放 Windows x64 onnxruntime.dll）
├── frontend/                   # 零 npm/Vite 构建链的原生 Fluent Light 前端
│   ├── index.html / app.css / app.js   # 三模式主控台（实时辅助 / AI 对战 / 日常挂机）
│   ├── hud.html / hud.js               # Win32 WS_EX_NOACTIVATE 置顶不抢焦点迷你悬浮窗 (F2)
│   └── picker.html / picker.js         # 全屏虚线对齐区域框选叠加层 (F3)
└── crates/
    ├── tnt-core/               # 物理弹道 ODE、300 点参考表、风力/全参校准、配置契约、私服注册表 (6 tests)
    ├── tnt-platform/           # Win32 窗口跟踪/GDI 抓屏、直连 ADB Smart-Socket、雷电多开管理、DPAPI 加密库、崩溃守护、脱敏反馈包 (5 tests)
    ├── tnt-vision/             # 无分支 HSV、FFT 模板 NCC、风标 OCR、HUD/血条/背包检测、ONNX 地形与顶棚分割 (6 tests)
    ├── tnt-ai/                 # 力度条 OLS 在线标定、角度盘 OCR、道具槽位识别、越障/破障/飞行脱困、战局记忆 (11 tests)
    ├── tnt-automation/         # 对局录制与磁盘预算熔断、两阶段每日签到、战前装备核对、神枪手+自伤/真弹道状态机、多开看门狗编排 (5 tests)
    └── tnt-app/                # Tauri v2 桌面主程序、Win32 悬浮窗扩展样式、全局热键 (F2/F3/F4/F6)、全量 IPC 命令 (2 tests)
```

---

## 二、静态资产与数据目录约定

1. **只读静态资产（仓库根目录 `assets/`）**：
   - `assets/tnt_minimap_seg.onnx`：小地图地形与顶棚语义分割模型（3.94 MB）
   - `assets/templates/common/*.png`：22 张界面与背包装备模板
   - `assets/app_icon.ico`：应用图标
2. **ONNX Runtime 动态库（不入库）**：
   - 开发/打包阶段放置于 `rust/vendor/onnxruntime.dll`（或通过 `ORT_DYLIB_PATH` 指定）；
   - 外发便携包自动复制到 `TNT弹道计算器.exe` 同级目录，使用 `CPUExecutionProvider` 开箱即用（冷帧 `~33 ms`、缓存帧 `~7 ms`，避免捆绑 400+ MB CUDA 库）。
3. **运行期用户数据目录**：
   - 正式发布版默认写入 **`%LOCALAPPDATA%\TNTBallisticsCalculatorRust\`**（支持 `TNT_RUST_DATA_DIR` 覆盖，或在 exe 同级放置 `portable.flag` 切换为同目录便携存储）；
   - 开发态 `cargo run` 默认隔离至 `rust/.local_data/`。

---

## 三、常用构建、测试与打包命令（VS Code `cmd`）

运行全工作区 Clippy 静态检查与全部 30 项单元/集成测试：
```cmd
cd /d "g:\tnt\rust" && cargo clippy --workspace --all-targets -- -D warnings && cargo test --workspace
```

一键编译 Release、组装 `dist\TNT弹道计算器\`、执行隔离冒烟校验并生成 `release\TNT弹道计算器_vX.Y.Z.zip`：
```cmd
cd /d "g:\tnt\rust" && powershell -NoProfile -ExecutionPolicy Bypass -File build_release.ps1
```

直接启动本地组装好的正式程序：
```cmd
cd /d "g:\tnt\dist\TNT弹道计算器" && start "" "TNT弹道计算器.exe"
```
