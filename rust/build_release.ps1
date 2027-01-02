<#
.SYNOPSIS
    Build, smoke-test, and package the pure-Rust TNT Ballistics Calculator release distribution.
.DESCRIPTION
    1. Builds `tnt-app` in Cargo `--release` mode.
    2. Stages `dist/TNT弹道计算器/` with `TNT弹道计算器.exe`, `onnxruntime.dll`, `assets/`, and `使用说明.txt`.
    3. Runs an isolated launch smoke test (`TNT_RUST_DATA_DIR` in temp) verifying process survival and `crash.log`.
    4. Creates a clean distribution archive `release/TNT弹道计算器_vX.Y.Z.zip` and prints its SHA-256.
#>
[CmdletBinding()]
param(
    [switch]$SkipBuild,
    [switch]$SkipSmokeTest
)

$ErrorActionPreference = 'Stop'
$repoRoot = (Resolve-Path (Join-Path $PSScriptRoot "..")).Path
$rustRoot = $PSScriptRoot

# Ensure cargo is on PATH
$cargoBin = Join-Path $env:USERPROFILE ".cargo\bin"
if ((Test-Path $cargoBin) -and ($env:PATH -notlike "*$cargoBin*")) {
    $env:PATH = "$cargoBin;$env:PATH"
}

# Read workspace version from rust/Cargo.toml
$cargoToml = Get-Content (Join-Path $rustRoot "Cargo.toml") -Raw -Encoding UTF8
if ($cargoToml -notmatch '(?m)^version\s*=\s*"([^"]+)"') {
    throw "Failed to parse version from rust/Cargo.toml"
}
$appVersion = $Matches[1]
Write-Host "=== TNT Ballistics Calculator Pure-Rust Release Builder (v$appVersion) ==="

# Resolve onnxruntime.dll (env override -> rust/vendor -> repo root)
$ortCandidates = @()
if ($env:ORT_DYLIB_PATH) { $ortCandidates += $env:ORT_DYLIB_PATH }
$ortCandidates += @(
    (Join-Path $rustRoot "vendor\onnxruntime.dll"),
    (Join-Path $repoRoot "vendor\onnxruntime.dll"),
    (Join-Path $repoRoot "onnxruntime.dll")
)
$ortDll = $ortCandidates | Where-Object { $_ -and (Test-Path $_ -PathType Leaf) } | Select-Object -First 1
if (-not $ortDll) {
    throw "Missing onnxruntime.dll. Place Windows x64 onnxruntime.dll in rust\vendor\onnxruntime.dll or set ORT_DYLIB_PATH."
}

$onnxModel = Join-Path $repoRoot "assets\tnt_minimap_seg.onnx"
$worldOnnxModel = Join-Path $repoRoot "assets\tnt_world_terrain.onnx"
$tplDir = Join-Path $repoRoot "assets\templates\common"
if (-not (Test-Path $onnxModel -PathType Leaf)) { throw "Missing ONNX model: $onnxModel" }
if (-not (Test-Path $worldOnnxModel -PathType Leaf)) { throw "Missing World Terrain ONNX model: $worldOnnxModel" }
if (-not (Test-Path $tplDir -PathType Container)) { throw "Missing UI templates dir: $tplDir" }

# 1. Build Release binary
if (-not $SkipBuild) {
    Push-Location $rustRoot
    try {
        cargo build --release -p tnt-app
        if ($LASTEXITCODE -ne 0) { throw "cargo build failed with exit code $LASTEXITCODE" }
    } finally {
        Pop-Location
    }
}

$builtExe = Join-Path $rustRoot "target\release\tnt-app.exe"
if (-not (Test-Path $builtExe -PathType Leaf)) { throw "Built binary not found: $builtExe" }

# 2. Generate clean UTF-8 (no BOM) user manual
$manualText = @"
====================================================================
  TNT 弹道计算器 v$appVersion（纯 Rust 原生绿色版）
====================================================================

一、目录内容说明（零 Python 依赖，解压整个文件夹即用）
- TNT弹道计算器.exe                原生 Tauri v2 + Win32 桌面主程序
- onnxruntime.dll                 ONNX Runtime 推理动态库 (CPUExecutionProvider)
- assets/tnt_minimap_seg.onnx     小地图地形与顶棚语义分割模型 (82图 / 3.94 MB)
- assets/tnt_world_terrain.onnx   主画面 7 通道跨视角广域地形与飞行起飞避障模型 (71图 / 3.95 MB)
- assets/templates/common/*.png   界面、背包装备与主城实用工具识别模板 (36 张)
- 使用说明.txt                    本说明文件

运行环境要求：
- Windows 10 / 11 (x64)，依赖系统自带 Microsoft Edge WebView2 Runtime（Win11 默认预装）。
- 无需安装 Python、无需配置虚拟环境；请完整解压整个目录后再双击 TNT弹道计算器.exe 运行。
- 首次运行若弹出 Windows SmartScreen 提示，点击【更多信息 → 仍要运行】即可。

二、本地数据与绿色便携模式
- 默认将配置文件、Windows DPAPI 加密账号库、私服注册表、战局记忆与对局日志保存在：
      %LOCALAPPDATA%\TNTBallisticsCalculatorRust\
- 如需绿色便携（所有数据写入程序同目录），在 TNT弹道计算器.exe 同级新建空白文件 portable.flag 即可。

三、四大核心工作区与全局快捷键
1. 实时辅助
   - 支持【自动寻窗】、【ADB 原生帧缓冲（只读无干扰）】与【手动框选 (F3)】三种采集源。
   - 实时识别小地图、风速风向、高低差、角度盘扇区与地形/顶棚遮挡，给出高抛/半抛/低抛方案与弹道曲线。
   - 迷你悬浮窗采用 Win32 WS_EX_NOACTIVATE 样式，置顶显示且永不抢占游戏键盘焦点。
2. AI 对战
   - 面向 PvP 胜率的全生命周期真弹道 AI：自动冷启动雷电模拟器 → 登录 → 建 1v1 房 → 智能越障/破障/悬空薄底坑杀与增伤决策/武器弹坑在线学习/防被坑走位与飞行撤离厚地基/满怒大招 → 看门狗自愈。
   - 全程绝不打开背包，100% 保留你当前穿戴的主力装备。
3. 日常挂机
   - 支持多账号轮刷与多实例并发：自动冷启动 → 登录 → 签到本双签 → 战前背包核对与轻装换装 → 建 1v1 房 → 神枪手锁敌 / 增伤自杀 / 2+3 挖坑 / PASS → 达标切号或收工。
4. 实用工具（非对战主城自动化）
   - 两个独立一键操作按钮（零勾选框）：【开始抽幸运星】与【开始开宝物礼包】，支持当前模拟器直跑与多账号/多开队列轮跑。
   - 幸运星：实时白字 OCR 读取剩余幸运星星，极速连点【再试一次】，兼容点券返利/特殊奖励窗并自动留档截图，支持上限/保留底线/自动关窗，绝不触碰【购买】。
   - 宝物礼包：支持【全部开启 / 仅随机礼包 / 仅精品礼包】一键切换，背包「其他」图标 + 标题 +【使用】三重校验，弹窗内极速【开启 → 确定】连开并实时读取余量，绝不触碰【购买】。

全局快捷键：
- F2：一键开启/停止实时识别（自动联动迷你悬浮窗）
- F3：全屏框选游戏战斗区域（带小地图/风标虚线对齐参考）
- F4：启动 / 急停当前 AI 对战、日常挂机或实用工具
- F6：实时辅助模式下切换锁定敌方目标

四、隐私与安全说明
- 账号密码落盘前均经本机 Windows DPAPI (CryptProtectData) 加密，磁盘不存明文。
- 点击左侧栏【导出反馈】可生成脱敏诊断压缩包，强制排除所有账号密码与个人用户名路径。
"@

$utf8NoBom = New-Object System.Text.UTF8Encoding($false)
$distAppDir = Join-Path $repoRoot "dist\TNT弹道计算器"
if (Test-Path $distAppDir) {
    Get-ChildItem -LiteralPath $distAppDir -Force | Remove-Item -Recurse -Force
} else {
    New-Item -ItemType Directory -Path $distAppDir -Force | Out-Null
}
New-Item -ItemType Directory -Path (Join-Path $distAppDir "assets\templates\common") -Force | Out-Null

$exeDst = Join-Path $distAppDir "TNT弹道计算器.exe"
Copy-Item $builtExe $exeDst -Force
Copy-Item $ortDll (Join-Path $distAppDir "onnxruntime.dll") -Force
Copy-Item $onnxModel (Join-Path $distAppDir "assets\tnt_minimap_seg.onnx") -Force
Copy-Item $worldOnnxModel (Join-Path $distAppDir "assets\tnt_world_terrain.onnx") -Force
Copy-Item (Join-Path $tplDir "*.png") (Join-Path $distAppDir "assets\templates\common") -Force
[System.IO.File]::WriteAllText((Join-Path $distAppDir "使用说明.txt"), $manualText, $utf8NoBom)

# Keep release/使用说明.txt synced
$releaseDir = Join-Path $repoRoot "release"
New-Item -ItemType Directory -Path $releaseDir -Force | Out-Null
[System.IO.File]::WriteAllText((Join-Path $releaseDir "使用说明.txt"), $manualText, $utf8NoBom)

# 3. Isolated launch smoke test
if (-not $SkipSmokeTest) {
    $smokeDir = Join-Path $env:TEMP ("tnt_smoke_v" + $appVersion + "_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
    New-Item -ItemType Directory -Path $smokeDir -Force | Out-Null
    $prevDataDir = $env:TNT_RUST_DATA_DIR
    $env:TNT_RUST_DATA_DIR = $smokeDir
    try {
        $proc = Start-Process -FilePath $exeDst -WorkingDirectory $distAppDir -PassThru
        Start-Sleep -Seconds 3
        $alive = -not $proc.HasExited
        Write-Host "SMOKE_ALIVE=$alive PID=$($proc.Id)"
        if ($alive) {
            Stop-Process -Id $proc.Id -Force -ErrorAction SilentlyContinue
            Start-Sleep -Milliseconds 500
        }
        $crashLog = Join-Path $smokeDir "battle_logs\crash.log"
        if (-not (Test-Path $crashLog)) {
            throw "Smoke test failed: crash.log was not created in $smokeDir"
        }
        $logContent = Get-Content $crashLog -Raw -Encoding UTF8
        Write-Host "=== SMOKE CRASH.LOG ==="
        Write-Host $logContent.Trim()
        if (-not $alive) {
            throw "Smoke test failed: process exited prematurely"
        }
        if ($logContent -notmatch [regex]::Escape("App=v$appVersion")) {
            throw "Smoke test failed: crash.log did not record App=v$appVersion"
        }
    } finally {
        if ($null -eq $prevDataDir) {
            Remove-Item Env:TNT_RUST_DATA_DIR -ErrorAction SilentlyContinue
        } else {
            $env:TNT_RUST_DATA_DIR = $prevDataDir
        }
        Remove-Item $smokeDir -Recurse -Force -ErrorAction SilentlyContinue
    }
}

# 4. Pack clean release ZIP
$stageRoot = Join-Path $env:TEMP ("tnt_zip_v" + $appVersion + "_" + [guid]::NewGuid().ToString("N").Substring(0, 8))
$stageApp = Join-Path $stageRoot "TNT弹道计算器"
New-Item -ItemType Directory -Path $stageApp -Force | Out-Null
Copy-Item $exeDst $stageApp -Force
Copy-Item (Join-Path $distAppDir "onnxruntime.dll") $stageApp -Force
Copy-Item (Join-Path $distAppDir "使用说明.txt") $stageApp -Force
Copy-Item (Join-Path $distAppDir "assets") $stageApp -Recurse -Force

$zipPath = Join-Path $releaseDir "TNT弹道计算器_v$appVersion.zip"
if (Test-Path $zipPath) { Remove-Item $zipPath -Force }
Add-Type -AssemblyName System.IO.Compression.FileSystem
[System.IO.Compression.ZipFile]::CreateFromDirectory($stageRoot, $zipPath, [System.IO.Compression.CompressionLevel]::Optimal, $false)
Remove-Item $stageRoot -Recurse -Force

$exeSize = [math]::Round((Get-Item $exeDst).Length / 1MB, 2)
$zipSize = [math]::Round((Get-Item $zipPath).Length / 1MB, 2)
$hash = (Get-FileHash $zipPath -Algorithm SHA256).Hash
Write-Host "DIST_EXE=$exeDst ($exeSize MB)"
Write-Host "RELEASE_ZIP=$zipPath ($zipSize MB)"
Write-Host "ZIP_SHA256=$hash"
