# TNT 弹道计算器 — 纯 Rust 迁移架构与分阶段路线图

- **对照基线版本**：Python 主线 `v2.17.2`（39 个业务模块共 34,942 行；22 个测试文件共 14,097 行；ONNX 地形分割模型 `tnt_calc/assets/tnt_minimap_seg.onnx`，3.94 MB / 69 张地图）。
- **迁移目标**：在 `rust/` 目录下独立构建一套**零 Python 运行时依赖、低内存、快速启动、线程安全、与 Python 主线功能及数值等价**的纯 Rust Windows 桌面客户端，且全程**对现有 Python 版本零侵入**。

---

## 一、全量模块分层架构与映射清单（39 → 6 Crates）

为消除当前单文件体量过大（如 `vision.py` 5,025 行、`main_window.py` 4,149 行、`ballistic_ai.py` 3,618 行）的问题，Rust 版采用**严格单向依赖**的 Cargo Workspace 分层结构：

```text
tnt-app (GUI / 悬浮 HUD / 热键)
  └── tnt-automation (状态机 / 录制 / 每日任务 / 多开调度)
        ├── tnt-ai (弹道 AI / 地形规划 / 在线学习)
        │     ├── tnt-vision (视觉管线 / 模板 / OCR / ONNX)
        │     └── tnt-core (物理 / 校准 / 配置契约)
        └── tnt-platform (Win32 / ADB / 模拟器 / DPAPI 保险库)
              └── tnt-core
```

### 1. `crates/tnt-core`（纯数学与数据契约，零 OS 依赖）

| 现有 Python 模块 | 行数 | Rust 目标模块 | 核心职责与注意点 |
| --- | ---: | --- | --- |
| `tnt_calc/physics.py` | 829 | `physics.rs` | 弹道积分、风力/高低差反解、25x 向量化求解思路转为零分配原生求解、最大射程回退、武器参数 |
| `tnt_calc/reference_table.py` | 61 | `reference_table.rs` | 静态查表数据（编译期 `const` / 静态切片） |
| `tnt_calc/calibration.py` | 315 | `calibration.rs` | 屏距/力度/风力系数校准、线性/最小二乘拟合 |
| `tnt_calc/profiles.py` | 540 | `profiles.rs` | 配置结构与 JSON 序列化（`serde`），独立目录 `%LOCALAPPDATA%\TNTBallisticsCalculatorRust\` |
| `tnt_calc/server_registry.py` | 429 | `server_registry.rs` | 区服/分辨率/渠道预设注册表 |
| `tnt_calc/version.py` + `__init__.py` | 10 | `version.rs` | Rust 独立版本号与构建元信息 |

### 2. `crates/tnt-platform`（Windows 系统层、ADB 与安全存储）

| 现有 Python 模块 | 行数 | Rust 目标模块 | 核心职责与注意点 |
| --- | ---: | --- | --- |
| `tnt_calc/window_tracker.py` | 731 | `window_tracker.rs` | 基于官方 `windows` crate 实现窗口枚举、DPI 感知客户区映射、前台检测、高效截图（PrintWindow / DXGI / BitBlt） |
| `tnt_calc/adb_driver.py` | 1,034 | `adb_driver.rs` | 直连 ADB TCP socket、零拷贝帧读取、输入滑动/长按（含 5600ms 高力蓄力精度控制）、超时熔断 |
| `tnt_calc/emulator_manager.py` | 313 | `emulator_manager.rs` | 模拟器实例发现、端口映射与多开句柄管理 |
| `tnt_calc/account_vault.py` | 374 | `account_vault.rs` | 调用 Win32 DPAPI (`CryptProtectData` / `CryptUnprotectData`)，独立文件 `automation_vault.json` |
| `tnt_calc/input_observer.py` | 322 | `input_observer.rs` | 低开销键鼠状态观察与人工接管（F4 发射前中止等） |
| `tnt_calc/crash_guard.py` | 109 | `crash_guard.rs` | Panic hook、结构化崩溃日志与启动状态检查 |
| `tnt_calc/feedback_bundle.py` | 415 | `feedback_bundle.rs` | 一键脱敏日志与诊断截图 ZIP 打包（`zip` crate） |

### 3. `crates/tnt-vision`（计算机视觉、OCR 与 ONNX 地形分割）

> 将原 5,025 行 `vision.py` 按领域拆分为多个高内聚子模块，并使用 **配置化 ROI/阈值** 避免调参频繁全量重编。

| 现有 Python 模块 | 行数 | Rust 目标模块 | 核心职责与注意点 |
| --- | ---: | --- | --- |
| `tnt_calc/vision.py` | 5,025 | `hsv.rs`, `wind.rs`, `dial_ocr.rs`, `power_bar.rs`, `hp_bar.rs`, `positions.rs`, `terrain.rs` | 无分支 HSV 转换、1080p 角度盘 OCR 及 `>90°` 消歧、海洋/红底力度条、世界内血条去重、高图点位筛选、自点保护 |
| `tnt_calc/hud_detectors.py` | 1,090 | `hud_detectors.rs` | 顶部双队血量遥测、回合状态、道具栏识别（含 46%+ 增伤与 3–5 拾取槽位隔离） |
| `tnt_calc/loadout_inspector.py` | 1,131 | `loadout_inspector.rs` | 背包/武器/宝珠装备状态检测 |
| `tnt_calc/minimap_seg.py` | 318 | `minimap_seg.rs` | 使用 `ort` crate 加载只读 `tnt_minimap_seg.onnx`，保持多开 ONNX 线程并发门控与概率门控 mask 融合 |
| `tnt_calc/vision_templates.py` | 148 | `templates.rs` | 模板图片加载、缓存与多尺度 NCC/SAD 匹配（可结合 `rayon` / SIMD） |

### 4. `crates/tnt-ai`（弹道策略 AI 与在线学习）

| 现有 Python 模块 | 行数 | Rust 目标模块 | 核心职责与注意点 |
| --- | ---: | --- | --- |
| `tnt_calc/ballistic_ai.py` | 3,618 | `planner.rs`, `obstacles.rs`, `flight.rs`, `dig.rs`, `targeting.rs` | 穿廊/天花板规避、最易击穿挖掘引擎、斜坡行走防掉坑、高抛/反手回退、抗重复飞行逃逸、必杀与 22-before-ult 策略 |
| `tnt_calc/battle_learning.py` | 1,016 | `battle_learning.rs` | 在线 HP 收益学习、不可破坏障碍记忆、独立持久化 `battle_memory.json` |

### 5. `crates/tnt-automation`（自动化状态机、录制与多开编排）

| 现有 Python 模块 | 行数 | Rust 目标模块 | 核心职责与注意点 |
| --- | ---: | --- | --- |
| `tnt_calc/auto_farm.py` | 2,454 | `auto_farm.rs` | 强类型 `enum` 自动刷图/挂机状态机、卡死自愈与防误操作 |
| `tnt_calc/task_orchestrator.py` | 1,493 | `orchestrator.rs` | 多实例任务调度、团队锁定自愈、零启动自动对战编排、崩后恢复继续页检测 |
| `tnt_calc/match_recorder.py` | 2,700 | `match_recorder.rs` | 对局状态机录制、四重物理磁盘安全熔断与 1 GB 日志预算封顶 |
| `tnt_calc/auto_match_recorder.py` | 485 | `auto_match_recorder.rs` | 自动化场景联动录制与会话轮转 |
| `tnt_calc/daily_rewards.py` | 345 | `daily_rewards.rs` | 每日签到与奖励领取流 |

### 6. `crates/tnt-app`（桌面界面与透明悬浮层）

对应 `tnt_calc/ui/` 全部 13 个文件（9,637 行）：`main_window.py`、`auto_farm_dialog.py`、`battle_ai_panel.py`、`automation_dialogs.py`、`canvas.py`、`live_hud.py`、`styles.py`、`live_preview.py`、`settings_dialog.py`、`region_picker.py`、`ui_mailbox.py`、`hotkeys.py`。

#### GUI 技术选型对比（在 Phase 5 启动前最终拍板，前 4 阶段与 GUI 完全解耦）

| 候选方案 | 优势 | 风险与注意点 | 适用建议 |
| --- | --- | --- | --- |
| **Tauri v2 + Win32 原生悬浮层（首选）** | 复用 Windows 系统 WebView2（本机已预装 147），中文输入法/高 DPI/复杂表单/弹道 Canvas 极其成熟；Rust 后端与 Web 前端通过强类型命令通信 | 引入轻量 TypeScript/HTML 前端；`live_hud`（透明鼠标穿透置顶跟随）与 `region_picker` 需配合 `windows` crate 精细设置扩展窗口样式 | **最推荐**：开发速度、中文 UI 观感与维护成本综合最优 |
| **Slint（备选纯 Rust 方案）** | 真正零 Web/前端栈，声明式 `.slint` 语法清晰，支持 GPL-3.0 开源协议，原生编译体积极小 | 复杂数据表格、自定义透明点击穿透叠加层生态略逊于 Qt/Web | 如果明确要求“一行 JS/HTML 都不写”，选此项 |
| **egui** | 极轻、立即模式画图快 | 复杂中文表单、输入法光标与传统桌面对话框体验较差 | 不推荐作为主界面 |

---

## 二、黄金对照验收机制（保证不丢失 v2.6–v2.17 实战细节）

现有 Python 主线拥有 **14,097 行测试** 与大量实机规则细节。为防止重写时引入隐蔽偏差，所有核心 crate 都采用 **只读黄金测试集（Golden Parity Testing）** 验收：

1. **只读导出参考样本**：从现有 Python 逻辑与测试样例导出标准 JSON / PNG 夹具（输入帧/参数 → Python 基线输出），存放在 `rust/golden/`（大体积本地截图样本放 `rust/golden_cache/`，不入 Git）。
2. **数值与结构双重断言**：
   - `tnt-core` 物理求解：角度/力度误差 `<= 1e-4`（浮点核心 `<= 1e-6`），边界回退行为 100% 一致；
   - `tnt-vision` 识别管线：对同一组离线对局帧，风力/角度/血条/道具槽位/ONNX 分割 mask IoU 与 Python 基线严格对齐；
   - `tnt-ai` 策略决策：对同一组战局快照，选点、力度、挖掘/飞行/逃逸决策分支完全一致。
3. **性能基准对标（`criterion`）**：每个核心 crate 落地后对比 Python 主线延迟、内存与 CPU 占用，确认实打实的原生收益。

---

## 三、分阶段实施路线图

| 阶段 | 范围 | 交付产物 | 完成标准（Gate） |
| --- | --- | --- | --- |
| **Phase 0（已完成）** | 隔离基线与蓝图冻结 | `rust/README.md`、`rust/MIGRATION_PLAN.md`、`.gitignore` 双重隔离 | 根目录 Python 主线零修改、全部既有 pytest 通过 |
| **Phase 1（已完成）** | 安装 `rustup` + MSVC；建立 `rust/Cargo.toml` 与 `tnt-core` | 物理弹道、300 点参考表、校准、隔离配置契约、区服表 + `golden/core_golden.json` + 性能基准 | `cargo test -p tnt-core` 6/6 全绿、`clippy -D warnings` 0 警告；300 点表求解提速 **37.4x**（`55.15 ms -> 1.475 ms`），精度一致 |
| **Phase 2（已完成）** | `tnt-platform` | Win32 窗口跟踪/GDI 复用抓屏、直连 ADB Smart-Socket + raw/PNG 解码 + 后台抓帧、模拟器管理、DPAPI 保险库、输入监听、崩溃守护、隐私安全反馈包导出 | `cargo test -p tnt-platform` 5/5 全绿（含实机 Windows DPAPI 往返、隐私安全 ZIP 导出）、`clippy -D warnings` 0 警告 |
| **Phase 3（已完成）** | `tnt-vision` | 拆分后的视觉管线 + FFT 模板 NCC + HUD/背包/风标检测 + `ort` 动态加载 `tnt_minimap_seg.onnx` 与地形缓存 | `cargo test -p tnt-vision` 4/4 全绿、`clippy -D warnings` 0 警告；Release 单帧冷 ONNX `33.28 ms`（提速 **2.33x**）、缓存帧 `7.43 ms`（提速 **10.45x**） |
| **Phase 4（已完成）** | `tnt-ai` + `tnt-automation` | 力度条 OLS 标定、角度盘 OCR、道具槽位识别、越障/破障/纸飞机脱困、战局记忆、录制与磁盘熔断、两阶段签到、背包核对、神枪手+自伤/真弹道状态机、多开看门狗编排 | `tnt-ai` 5/5 + `tnt-automation` 3/3 全绿、`clippy -D warnings` 0 警告 |
| **Phase 5（已完成）** | `tnt-app`（Tauri v2 + Win32 原生悬浮层） | 三模式主控台（`🎯 实时辅助` / `⚔ 对战 AI` / `🤖 挂机一条龙`）、HiDPI 弹道画布、Win32 `WS_EX_NOACTIVATE` 迷你浮窗 (`F2`)、全屏区域框选 (`F3`)、全局热键 (`F2/F3/F4/F6`)、设置标定与 DPAPI 账号库弹窗 | 全工作区 6 crates **24/24 测试全绿**、`clippy --workspace --all-targets -- -D warnings` **0 警告** |
| **Phase 6（已完成）** | 打包 `rust/dist/` 独立便携包与隔离冒烟审计 | `rust/dist/TNT弹道计算器_Rust/`（13.85 MB 主程序 + `onnxruntime.dll` + ONNX + 22 模板 + 说明）与 `rust/release/TNT弹道计算器_Rust_v2.17.2.zip`（15.91 MB） | 隔离目录冷启 `231 ms` 出窗、零 panic、Python 数据目录与全部既有 `pytest` 100% 零回归 |

---

## 四、硬件与推理执行策略说明

- 本机配备 `NVIDIA GeForce GTX 1650 Ti`（4 GB VRAM），但在分发给未知硬件玩家时，**`tnt-vision` 的 ONNX 分割引擎（`ort`）默认以高兼容性 CPU Execution Provider + 自适应线程门控为基线**（因为 `tnt_minimap_seg.onnx` 仅 1.03M 参数 / 3.94 MB，CPU 单帧开销已极低，且避免捆绑数百 MB CUDA 运行时导致体积暴涨）。
- 后续如有高帧率多开实测需求，可在 `tnt-vision` 中以可选特性（Cargo feature）扩展 **Windows DirectML Execution Provider**，兼顾 NVIDIA / AMD / Intel 显卡加速且无需携带庞大 CUDA DLL，启用前会明确核验并汇报实际运行设备与收益。
