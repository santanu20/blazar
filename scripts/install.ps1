# blazar bootstrap installer - Windows (PowerShell 5.1+ / pwsh).
#
#   irm <raw-url-of-this-file> | iex
#
# Verifies the asset sha256 from the GitHub release API (the same source of
# truth as `blazar engine update`) before installing anything. No admin:
# installs to LOCALAPPDATA\Programs\blazar.
#
# Parameters / env overrides:
#   -Version            pin a release tag (e.g. v0.1.0)   [env: BLAZAR_VERSION]
#   -Repo               GitHub owner/name                 [env: BLAZAR_REPO]
#   -InstallDir         binary destination
#   -WithService        ALSO register a start-at-logon scheduled task
#                       ("blazar") running `blazar serve` (console
#                       binaries cannot be NT services without a shim;
#                       a scheduled task is the dependency-free lane)
#   -Build              compile from source instead of downloading a
#                       release asset. Run it from a checkout, or pass
#                       -Repo to clone. Installs rustup via winget when
#                       cargo is missing (needs VS Build Tools C++ for
#                       linking; error message points there on failure).
#   -Uninstall          remove binary + PATH entry + task
#   ARM64 Windows hosts pick the aarch64 asset automatically and fall
#   back to the x86_64 one (emulated on Win11 ARM64) with a warning
#   when a release has no native build.
#   [env] BLAZAR_INSTALL_BASE_URL  replace the GitHub API base (mirrors, tests)
#   [env] BLAZAR_AUTO_DRIVER        '0' skips the GPU driver preflight advisory
#   [env] BLAZAR_VC_RUNTIME_PROBE   folder to look in for the Visual C++ runtime
#                                    (tests; default: the system folder)
#   [env] GITHUB_TOKEN               optional API token
#
#   flags need a saved script: irm <url> -OutFile install.ps1; .\install.ps1 -Build

[CmdletBinding()]
param(
    [string]$Version = $env:BLAZAR_VERSION,
    [string]$Repo = $env:BLAZAR_REPO,
    [string]$InstallDir,
    [string]$ApiBase = $env:BLAZAR_INSTALL_BASE_URL,
    [switch]$WithService,
    [switch]$Build,
    [switch]$Uninstall
)

$ErrorActionPreference = 'Stop'
Set-StrictMode -Version Latest
# Windows PowerShell 5.1 on older .NET can default to TLS 1.0/1.1; GitHub requires 1.2+.
[Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12

function Fail([string]$Message) { Write-Host "ERROR: $Message" -ForegroundColor Red; exit 1 }

function Get-UserPathRaw {
    # The user PATH is REG_EXPAND_SZ: read it unexpanded so `%USERPROFILE%`
    # entries stay variables (the .NET GetEnvironmentVariable API expands them).
    # The 4-argument static GetValue is .NET 5+ only; the key overload also
    # runs under Windows PowerShell 5.1 (.NET Framework).
    $key = [Microsoft.Win32.Registry]::CurrentUser.OpenSubKey('Environment')
    try {
        return $key.GetValue('Path', '', [Microsoft.Win32.RegistryValueOptions]::DoNotExpandEnvironmentNames)
    } finally {
        $key.Close()
    }
}

function Set-UserPathRaw([string]$Value) {
    [Microsoft.Win32.Registry]::SetValue('HKEY_CURRENT_USER\Environment', 'Path', $Value,
        [Microsoft.Win32.RegistryValueKind]::ExpandString)
}

$TaskName = 'blazar'

function Stop-BlazarGraceful([string]$ExePath) {
    # F155: drain in-flight requests first (`blazar stop` HTTP), then
    # force-kill only survivors - install.sh:170 parity.
    try {
        if ($ExePath -and (Test-Path $ExePath)) {
            & $ExePath stop *> $null
            Start-Sleep -Milliseconds 800
        }
    } catch { }
    # Only the daemon installed at $ExePath: `blazar pull`/`run` in other
    # terminals and other users' daemons are not ours to stop. The command
    # line comes from CIM because Process.CommandLine is absent in Windows
    # PowerShell 5.1 (StrictMode would throw on the property).
    $daemons = @(Get-CimInstance Win32_Process -Filter "Name='blazar.exe'" -ErrorAction SilentlyContinue | Where-Object {
        $_.ExecutablePath -eq $ExePath -and $_.CommandLine -match '\bserve\b'
    })
    foreach ($daemon in $daemons) {
        Stop-Process -Id $daemon.ProcessId -Force -ErrorAction SilentlyContinue
    }
}

if ($Uninstall) {
    if (-not $InstallDir) { $InstallDir = Join-Path $env:LOCALAPPDATA 'Programs\blazar' }
    $task = Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
    if ($task) {
        Unregister-ScheduledTask -TaskName $TaskName -Confirm:$false
        Write-Host ">>> removed scheduled task $TaskName"
    }
    # F155: graceful drain before the hard kill.
    Stop-BlazarGraceful (Join-Path $InstallDir 'blazar.exe')
    if (Test-Path (Join-Path $InstallDir 'blazar.exe')) {
        # Remove only what this installer owns: a custom -InstallDir may hold
        # other tools, so the directory itself goes only once it is empty.
        Remove-Item (Join-Path $InstallDir 'blazar.exe') -Force
        if (-not (Get-ChildItem $InstallDir -Force -ErrorAction SilentlyContinue)) {
            Remove-Item $InstallDir -Force
            Write-Host ">>> removed $InstallDir"
        } else {
            Write-Host ">>> removed blazar.exe (kept ${InstallDir}: it holds other files)"
        }
    }
    # F155b: exact-entry PATH removal (split on ';', drop the precise
    # install dir, rejoin) - substring matching over-matches sibling
    # directories and the leading-';'-only replace left stale entries.
    $userPath = Get-UserPathRaw
    if ($userPath) {
        $entries = @($userPath.Split(';') | Where-Object { $_ -ne '' -and $_ -ne $InstallDir })
        if ($entries.Count -ne @($userPath.Split(';') | Where-Object { $_ -ne '' }).Count) {
            Set-UserPathRaw ($entries -join ';')
            Write-Host '>>> removed PATH entry'
        }
    }
    Write-Host '>>> uninstall complete (models + config under LOCALAPPDATA are user data; delete manually if wanted)'
    exit 0
}

function Register-BlazarTask([string]$ExePath) {
    # Start at logon (user scope, no admin). The task restarts the
    # daemon only on CRASH (non-zero exit); `blazar stop` exits 0 and
    # is never undone. F156: restart settings explicit, not defaulted.
    $action = New-ScheduledTaskAction -Execute $ExePath -Argument 'serve'
    # Task Scheduler wants a SID or DOMAIN\user in the logon trigger; a bare
    # user name is rejected as a malformed value.
    $userId = "$env:USERDOMAIN\$env:USERNAME"
    try {
        $sid = (New-Object Security.Principal.NTAccount($env:USERNAME)).Translate(
            [Security.Principal.SecurityIdentifier])
        $userId = $sid.Value
    } catch [Security.Principal.IdentityNotMappedException] {
        # Unmapped account: DOMAIN\user still names the logon session.
    }
    $trigger = New-ScheduledTaskTrigger -AtLogOn -User $userId
    # Task Scheduler rejects a restart interval shorter than one minute as a
    # malformed value, so one minute is the fastest restart this task gets.
    $settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries `
        -DontStopIfGoingOnBatteries -StartWhenAvailable -ExecutionTimeLimit ([TimeSpan]::Zero) `
        -RestartCount 3 -RestartInterval ([TimeSpan]::FromMinutes(1))
    Register-ScheduledTask -TaskName $script:TaskName -Action $action -Trigger $trigger `
        -Settings $settings -Force | Out-Null
    Start-ScheduledTask -TaskName $script:TaskName
    Write-Host ">>> registered + started scheduled task '$script:TaskName' ($ExePath serve)"
}

if (-not $Build -and -not $Repo -and -not $ApiBase) {
    $Repo = 'santanu20/blazar'
    Write-Host ">>> -Repo unset - using the published repo $Repo"
}
if (-not $ApiBase) { $ApiBase = "https://api.github.com/repos/$Repo" }

# PROCESSOR_ARCHITEW6432 exists only in a 32-bit process on 64-bit Windows;
# under StrictMode an unset $env: entry throws, so read both through the API.
$processArch = [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITECTURE')
$nativeArch = [Environment]::GetEnvironmentVariable('PROCESSOR_ARCHITEW6432')
$isArm64Host = $processArch -eq 'ARM64' -or $nativeArch -eq 'ARM64'
$Target = if ($isArm64Host) { 'aarch64-pc-windows-msvc' } else { 'x86_64-pc-windows-msvc' }

$headers = @{ 'User-Agent' = 'blazar-install' }
$token = [Environment]::GetEnvironmentVariable('GITHUB_TOKEN')
if ($token) { $headers['Authorization'] = "Bearer $token" }

if (-not $Build) {
    $releasePath = if ($Version) { "releases/tags/$Version" } else { 'releases/latest' }
    Write-Host ">>> Fetching release metadata from $ApiBase/$releasePath"
    try {
        $release = Invoke-RestMethod -Uri "$ApiBase/$releasePath" -Headers $headers
    } catch {
        # F155b: surface the API's own message (rate-limit etc.), not a
        # raw exception blob.
        $detail = if ($_.ErrorDetails.Message) { $_.ErrorDetails.Message } else { $_.Exception.Message }
        if ($detail -match 'rate limit') {
            Fail "GitHub API rate limit exceeded - set GITHUB_TOKEN and retry, or wait for the window to reset."
        }
        Fail "could not fetch release metadata: $detail"
    }

    $assetName = "blazar-$($release.tag_name)-$Target.zip"
    $asset = $release.assets | Where-Object { $_.name -eq $assetName } | Select-Object -First 1
    if (-not $asset -and $isArm64Host) {
        Write-Host ">>> WARN: release $($release.tag_name) has no native ARM64 asset - falling back to x86_64 (runs emulated on Windows 11 ARM64)"
        $Target = 'x86_64-pc-windows-msvc'
        $assetName = "blazar-$($release.tag_name)-$Target.zip"
        $asset = $release.assets | Where-Object { $_.name -eq $assetName } | Select-Object -First 1
    }
    if (-not $asset) {
        $available = ($release.assets | ForEach-Object { $_.name }) -join ' '
        Fail "asset $assetName not found in release $($release.tag_name). Available: $available"
    }
    if (-not $asset.digest -or $asset.digest -notlike 'sha256:*') {
        Fail "release metadata has no sha256 digest for $assetName yet - GitHub computes it shortly after upload; retry in a minute. Refusing unverified install."
    }
    $expected = $asset.digest -replace '^sha256:', ''
}

if (-not $InstallDir) { $InstallDir = Join-Path $env:LOCALAPPDATA 'Programs\blazar' }

$tmp = Join-Path ([IO.Path]::GetTempPath()) ("blazar-install-" + [GUID]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Force -Path $tmp | Out-Null
try {
    if ($Build) {
        if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
            Write-Host '>>> cargo not found - installing rustup via winget (Rustlang.Rustup)...'
            if (Get-Command winget -ErrorAction SilentlyContinue) {
                winget install --id Rustlang.Rustup -e --silent --accept-source-agreements --accept-package-agreements
                $env:Path = "$env:USERPROFILE/.cargo/bin$([IO.Path]::PathSeparator)$env:Path"
            }
            if (-not (Get-Command cargo -ErrorAction SilentlyContinue)) {
                Fail '-Build needs Rust (MSVC): winget install Rustlang.Rustup (+ VS Build Tools C++ workload for linking), open a NEW terminal, retry.'
            }
        }
        $srcRoot = $null
        if ($PSScriptRoot -and (Test-Path (Join-Path $PSScriptRoot '../Cargo.toml'))) {
            $srcRoot = (Resolve-Path (Join-Path $PSScriptRoot '..')).Path
            Write-Host ">>> building from checkout $srcRoot"
        } else {
            if (-not (Get-Command git -ErrorAction SilentlyContinue)) {
                Fail '-Build outside a checkout clones via git, but git is missing. Install it: winget install Git.Git'
            }
            if (-not $Repo) {
                Fail '-Build outside a checkout needs -Repo owner/name (or set $env:BLAZAR_REPO) to clone the sources.'
            }
            $srcRoot = Join-Path $tmp 'src'
            $cloneUrl = "https://github.com/$Repo.git"
            Write-Host ">>> cloning $cloneUrl$(if ($Version) { " (tag $Version)" })..."
            if ($Version) { & git clone --depth 1 --branch $Version $cloneUrl $srcRoot }
            else { & git clone --depth 1 $cloneUrl $srcRoot }
            if ($LASTEXITCODE -ne 0) { Fail "git clone failed: $cloneUrl" }
        }
        Write-Host '>>> compiling (cargo build --release --locked -p blazar; first build takes a few minutes)...'
        & cargo build --release --locked -p blazar --manifest-path (Join-Path $srcRoot 'Cargo.toml')
        if ($LASTEXITCODE -ne 0) {
            Fail 'cargo build failed (output above). If it mentions link.exe: winget install Microsoft.VisualStudio.2022.BuildTools --override "--add Microsoft.VisualStudio.Workload.VCTools --includeRecommended"'
        }
        $exe = Join-Path $srcRoot 'target/release/blazar.exe'
        if (-not (Test-Path $exe)) { Fail 'cargo build reported success but target\release\blazar.exe was not produced' }
    } else {
        Write-Host ">>> Downloading $assetName ($($release.tag_name))..."
        $zip = Join-Path $tmp $assetName
        Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zip -Headers $headers

        $got = (Get-FileHash -Path $zip -Algorithm SHA256).Hash.ToLowerInvariant()
        if ($got -ne $expected) {
            Fail "sha256 mismatch for ${assetName}: expected $expected, got $got - download corrupted or tampered; not installing"
        }
        Write-Host '>>> sha256 verified'

        $extract = Join-Path $tmp 'extract'
        Expand-Archive -Path $zip -DestinationPath $extract
        $exe = Join-Path $extract 'blazar.exe'
        if (-not (Test-Path $exe)) { Fail 'archive did not contain a blazar.exe at its root' }
    }

    New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null
    # Stop a running daemon so the exe file is not locked (F155: HTTP
    # drain first, force only for survivors).
    $taskExisted = [bool](Get-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue)
    Stop-BlazarGraceful (Join-Path $InstallDir 'blazar.exe')
    Copy-Item $exe (Join-Path $InstallDir 'blazar.exe') -Force

    # F155b: exact-entry PATH add - `-notlike "*dir*"` over-matched
    # sibling directories (Programs\blazar vs Programs\blazar-old).
    $userPath = Get-UserPathRaw
    if (-not $userPath) { $userPath = '' }
    $entries = @($userPath.Split(';') | Where-Object { $_ -ne '' })
    if ($entries -notcontains $InstallDir) {
        Set-UserPathRaw (($entries + $InstallDir) -join ';')
        Write-Host ">>> NOTE: added $InstallDir to your user PATH - open a new terminal for it to take effect"
    }

    $installedExe = Join-Path $InstallDir 'blazar.exe'
    $ver = & $installedExe --version
    Write-Host ">>> Installed blazar $ver to $installedExe"
    Write-Host ">>> Next: blazar pull <model> (find: blazar search qwen3) | blazar run <model> | blazar doctor"
    # GPU preflight (advise-only; Windows drivers come from the vendor's
    # own installer - this script never installs kernel drivers). The
    # engine bootstrap below picks its asset by driver presence, so a
    # driverless NVIDIA box would silently serve on CPU: detect and say
    # so instead. Opt out: BLAZAR_AUTO_DRIVER=0.
    # Optional knobs are read through the API: under StrictMode an unset
    # $env: entry throws.
    $engineInstall = [Environment]::GetEnvironmentVariable('BLAZAR_INSTALL_ENGINE')
    $autoDriver = [Environment]::GetEnvironmentVariable('BLAZAR_AUTO_DRIVER')
    $firstModel = [Environment]::GetEnvironmentVariable('BLAZAR_INSTALL_MODEL')
    if ($engineInstall -ne '0' -and $autoDriver -ne '0') {
        try { $gpus = @(Get-CimInstance Win32_VideoController -ErrorAction Stop) } catch { $gpus = @() }
        if ($gpus.Count -gt 0) {
            $nvidia = $gpus | Where-Object { $_.Name -match 'NVIDIA' }
            if ($nvidia -and -not (Get-Command nvidia-smi -ErrorAction SilentlyContinue)) {
                Write-Host '>>> WARN: NVIDIA GPU detected but no NVIDIA driver (nvidia-smi missing) - the engine will serve on CPU/Vulkan.'
                Write-Host '>>>       install the driver from https://www.nvidia.com/drivers (GeForce or Studio branch), reboot,'
                Write-Host '>>>       then: blazar engine update  (auto-picks the newest CUDA build the driver supports; runtimes bundled)'
            } elseif ($nvidia) {
                Write-Host '>>> GPU preflight: NVIDIA driver present - CUDA engine lane eligible (blazar engine update picks the newest driver-compatible CUDA build)'
            }
        }
    }

    # Visual C++ runtime preflight (advise-only). The llama.cpp lanes for
    # Windows link the Microsoft Visual C++ 2015-2022 Redistributable,
    # which Windows does not ship: a lane that lacks it dies at start
    # (exit code 0xc0000135). Detect and say so before the engine
    # bootstrap below spends its download. The probe looks in the system
    # folder; BLAZAR_VC_RUNTIME_PROBE points it elsewhere (tests).
    $vcProbe = [Environment]::GetEnvironmentVariable('BLAZAR_VC_RUNTIME_PROBE')
    if (-not $vcProbe) { $vcProbe = Join-Path $env:SystemRoot 'System32' }
    $vcWanted = @('vcruntime140.dll', 'msvcp140.dll')
    if (-not $isArm64Host) { $vcWanted += 'vcruntime140_1.dll' }
    $vcMissing = @($vcWanted | Where-Object { -not (Test-Path (Join-Path $vcProbe $_)) })
    if ($vcMissing.Count -eq 0) {
        Write-Host '>>> Visual C++ runtime present - the Windows lanes can start'
    } else {
        $vcWhere = if ($isArm64Host) { 'the Microsoft Visual C++ 2015-2022 Redistributable for ARM64' } else { 'the Microsoft Visual C++ 2015-2022 Redistributable (https://aka.ms/vc_redist.x64.exe)' }
        Write-Host ">>> WARN: Visual C++ runtime not found ($($vcMissing -join ', ') absent in $vcProbe) - the llama.cpp lanes for Windows cannot start without it."
        Write-Host ">>>       install $vcWhere, then: blazar engine update"
    }

    # One-click readiness: persist config migrations (legacy api_keys ->
    # [[keys]]). Best-effort: never fail the install on it.
    try {
        & $installedExe migrate *> $null
        if ($LASTEXITCODE -eq 0) { Write-Host '>>> config migrated/verified (canonical form)' }
        else { Write-Host '>>> config migration skipped (run: blazar migrate)' }
    } catch { Write-Host '>>> config migration skipped (run: blazar migrate)' }
    # One-click readiness: bootstrap the llama.cpp engine so the box is
    # infer-ready (opt out: BLAZAR_INSTALL_ENGINE=0). Idempotent: an
    # already-active engine skips the download. Optional first model via
    # BLAZAR_INSTALL_MODEL (opt-in).
    $engineOk = $false
    try { $engineOk = -not [string]::IsNullOrEmpty((& $installedExe engine list --json 2>$null | Select-String '"active":\s*true')) } catch { }
    if ($engineInstall -ne '0' -and -not $engineOk) {
        Write-Host ">>> bootstrapping llama.cpp engine (blazar engine update - largest download of this install)..."
        try {
            & $installedExe engine update --no-gate
            if ($LASTEXITCODE -eq 0) { Write-Host '>>> engine bootstrap complete' }
            else { Write-Host ">>> WARN: engine bootstrap failed - inference NOT ready. Run: blazar engine update" }
        } catch { Write-Host ">>> WARN: engine bootstrap failed - inference NOT ready. Run: blazar engine update" }
    } else {
        Write-Host '>>> engine already active (or bootstrap disabled) - skipping engine download'
    }
    if ($firstModel) {
        Write-Host ">>> pulling first model: $firstModel..."
        try {
            & $installedExe pull $firstModel
            if ($LASTEXITCODE -eq 0) { Write-Host ">>> model ready: $firstModel" }
            else { Write-Host ">>> WARN: model pull failed - run: blazar pull $firstModel" }
        } catch { Write-Host ">>> WARN: model pull failed - run: blazar pull $firstModel" }
    }
    # The bootstrap lane is llamacpp-only (zero-touch default: any GGUF,
    # fastest cold start). The other engines are one command away - say
    # so, every install, so the choice is discoverable without docs
    # (mirrors install.sh's engines menu).
    Write-Host '>>> other engines, one command each:'
    Write-Host '      blazar engine install --kind sglang      SGLang: safetensors lane, best quality + batching (Linux + NVIDIA, ~6 GiB)'
    Write-Host '      blazar engine install --kind vllm        vLLM: safetensors lane, throughput-first PagedAttention (Linux + NVIDIA, ~6-8 GiB)'
    Write-Host '      blazar engine install --kind mistralrs   mistral.rs: GGUF + safetensors (~0.8 GiB)'
    Write-Host '      blazar engine install --kind sdcpp       sd.cpp: diffusion + video checkpoints - Qwen-Image/FLUX/Z-Image/Chroma/SDXL/SD1.5/Wan 2.1 T2V (any GPU via Vulkan, ~0.04-0.3 GiB)'
    Write-Host '      blazar engine install --kind whisper     whisper: audio transcription + translation (CPU, ~10 MiB; ggml models)'
    Write-Host '      blazar engine install --kind mlx         mlx: mlx-community quant dirs (CUDA linux + Apple Silicon, ~3 GiB)'
    Write-Host '      blazar engine install --kind piper       piper: offline text-to-speech (CPU, ~5 MiB; rhasspy/piper voices)'
    Write-Host '      blazar engine install --kind kokoro      kokoro: neural text-to-speech (CPU, ~0.4 GiB; kokoro-onnx v1 voices)'
    Write-Host '      blazar engine install --kind openaihost  LiteRT-LM: mobile/edge/NPU .litertlm bundles (any platform, ~0.4 GiB venv)'
    Write-Host '      blazar engine list                       what is installed; blazar engine use <tag> switches the serving engine'
    if ($WithService) { Register-BlazarTask $installedExe }
    elseif ($taskExisted) {
        # F155b: binary was replaced under an existing task - bring the
        # daemon back up on the new build (Register path re-starts it).
        Start-ScheduledTask -TaskName $TaskName -ErrorAction SilentlyContinue
        Write-Host ">>> restarted scheduled task '$TaskName' on the upgraded binary"
    }
    Write-Host '>>> system ready - check health: blazar doctor'
    Write-Host '>>> engines: llamacpp serves by default; the menu above installs the other 9 lanes'
    Write-Host '>>> All inference is upstream llama.cpp, mistral.rs, SGLang, vLLM, sd.cpp, whisper.cpp, piper, Kokoro, MLX and LiteRT-LM - the engine authors did the hard parts.'
} finally {
    Remove-Item $tmp -Recurse -Force -ErrorAction SilentlyContinue
}
