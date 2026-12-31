# TNT 弹道计算器 — 纯 Rust 独立迁移工作区 (`rust/`)

本目录用于承接 **TNT 弹道计算器（TNT Ballistics Calculator）** 的纯 Rust 原生重构方案、Cargo 工作区源码、离线对照测试与独立构建产物。

---

## 一、核心隔离铁律（绝不破坏现有 Python 主线）

为了确保现有 Python 版（以 `v2.17.2` 为迁移基线）始终独立可用、零回归风险，本目录严格遵守以下四条边界：

1. **源码物理隔离**：所有 Rust 工程配置、源代码、专用测试和文档统一收敛在 `rust/` 目录内；**不修改**根目录下的 `tnt_calc/`、`tests/`、`run.py`、`requirements.txt`、`TNT弹道计算器.spec` 与既有 Python 发布流程。
2. **静态资产只读复用**：Rust 版在开发和打包时，仅**只读引用**或**单向复制**仓库既有的 `assets/`（图标与模板图）与 `tnt_calc/assets/tnt_minimap_seg.onnx`（3.94 MB 小地图地形分割模型），严禁就地改写上游资产。
3. **运行期数据目录完全隔离**：
   - 现有 Python 版使用 `%LOCALAPPDATA%\TNTBallisticsCalculator\`（源码运行使用仓库根目录）。
   - 纯 Rust 版强制使用独立目录 **`%LOCALAPPDATA%\TNTBallisticsCalculatorRust\`**（开发态使用 `rust/.local_data/`），确保两套程序并行打开实机对照时，不会互相覆盖配置（`profiles.json`）、加密保险库（`automation_vault.json`）、挂机状态（`automation_state.json`）、在线学习记忆（`battle_memory.json`）或对局日志（`battle_logs/`）。
4. **独立构建与版本演进**：Rust 编译输出全部进入 `rust/target/`、外发产物进入 `rust/dist/` 与 `rust/release/`（均已纳入 `.gitignore`），不会与 Python 版的 `build/`、`dist/`、`release/` 混淆。

---

## 二、目录规划

当前先冻结架构、隔离基线与验收契约；待本机 Rust + MSVC 工具链就绪后，按阶段落地真实可编译的 Cargo Workspace：

```text
rust/
├── .gitignore              # 目录级防污染规则（与根 .gitignore 双重兜底）
├── README.md               # 本说明：隔离规范、环境准备与常用命令
├── MIGRATION_PLAN.md       # 全量 39 个 Python 模块 → Rust 分层映射与分阶段路线图
├── Cargo.toml              # [Phase 1 创建] Cargo Workspace 根清单
├── crates/                 # [Phase 1–5 渐进创建]
│   ├── tnt-core/           # 物理弹道、参考表、校准模型、配置契约与区服注册表
│   ├── tnt-platform/       # Win32 窗口跟踪、直连 ADB socket、模拟器管理、DPAPI 保险库
│   ├── tnt-vision/         # 零拷贝解码、无分支 HSV、模板/HUD/装备检测、ONNX 分割 (ort)
│   ├── tnt-ai/             # 弹道 AI 规划、地形挖掘/逃逸策略、在线战局学习
│   ├── tnt-automation/     # 自动挂机状态机、对局录制、每日奖励、多开编排与磁盘熔断
│   └── tnt-app/            # 桌面 GUI（主界面、弹道画布、区域框选、透明穿透悬浮 HUD）
└── golden/                 # [Phase 1 创建] 离线黄金对照样例（用于与 Python 主线逐项验收）
```

---

## 三、本机环境检查结果与准备步骤（Windows `cmd`）

基线探测时间：2026-12-31（Windows x64）：

| 组件 | 当前状态 | 说明 |
| --- | --- | --- |
| `rustc` / `cargo` (`rustup`) | **未安装** | 需安装 `x86_64-pc-windows-msvc` 默认工具链 |
| Visual Studio C++ Build Tools (MSVC) | **未安装** | 链接 `windows` crate 与 `ort` (ONNX Runtime) 必需 |
| `winget` | 已就绪 | 可用于一键安装上述两项 |
| `WebView2 Runtime` | 已就绪 (`147.0.3912.98`) | 若 GUI 采用 Tauri v2，开箱即用 |
| `Node.js` / `npm` | 已就绪 | 若 GUI 采用 Tauri v2 前端，可直接构建 |
| GPU | `NVIDIA GeForce GTX 1650 Ti` (4 GB) + `AMD Radeon` | `ort` 默认以高兼容 CPU 推理为基线，支持后续扩展 DirectML/CUDA 加速 |

### 在 VS Code `cmd` 终端安装 Rust 工具链

1. **安装 Visual Studio 2022 C++ 生成工具（含 Windows 10/11 SDK 与 MSVC 链接器）**：
   ```cmd
   winget install -e --id Microsoft.VisualStudio.2022.BuildTools --override "--passive --wait --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"
   ```
2. **安装 `rustup`（含 `rustc`、`cargo`、`clippy`、`rustfmt`）**：
   ```cmd
   winget install -e --id Rustlang.Rustup
   ```
3. **重开一个 `cmd` 终端，验证工具链就绪**：
   ```cmd
   rustc --version && cargo --version && rustup show active-toolchain
   ```

> 验证通过后，即可直接启动 `MIGRATION_PLAN.md` 中的 **Phase 1（`tnt-core` 物理弹道核心 + 黄金数值对齐测试）**。
