<#
.SYNOPSIS
    Windows 11 Setup & Blackwell (sm_120) Builder for Lenovo Legion 5 Pro Qwen4-35B-A3B Engine (v0.1.0).
.DESCRIPTION
    1. Installs or compiles llama.cpp with Qwen4-35B-A3B support and native RTX 5070 (sm_120) CUDA kernels.
    2. Configures Windows Hybrid Graphics GPU preference so llama-server.exe always uses the RTX 5070.
    3. Downloads Unsloth's Qwen4-35B-A3B GGUF splits (default: UD-IQ4_XS, 20.5 GB weights + 11.5 GB SSD Engram).
.EXAMPLE
    .\setup.ps1 -Quant UD-IQ4_XS -BuildFromSource
    .\setup.ps1 -Quant UD-IQ4_XS -DownloadPrebuilt -IncludeVision
#>

param(
    [ValidateSet("UD-IQ4_XS", "UD-Q4_K_XL", "UD-Q3_K_XL")]
    [string]$Quant = "UD-IQ4_XS",
    [switch]$BuildFromSource,
    [switch]$DownloadPrebuilt,
    [switch]$IncludeVision,
    [switch]$UpgradeEngramQ8,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"
$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir = Join-Path $Root "bin"
$ModelsDir = Join-Path $Root "models"
$RepoDir = Join-Path $Root "llama.cpp"

New-Item -ItemType Directory -Force -Path $BinDir, $ModelsDir | Out-Null

Write-Host "=== Lenovo Legion 5 Pro Qwen4-35B-A3B Setup (v0.1.0) ===" -ForegroundColor Cyan
Write-Host "Target Hardware: Ultra 9 275HX | 32 GB DDR5 | RTX 5070 8 GB (sm_120)"
Write-Host "Selected Quant : $Quant"

if (-not $BuildFromSource -and -not $DownloadPrebuilt) {
    $DownloadPrebuilt = $true
}

if ($DownloadPrebuilt) {
    Write-Host "`n[1/3] Fetching latest official ggml-org/llama.cpp Windows CUDA release..." -ForegroundColor Yellow
    $release = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
    $asset = $release.assets | Where-Object { $_.name -match "win-cuda-12.*x64\.zip$" } | Select-Object -First 1
    if (-not $asset) {
        $asset = $release.assets | Where-Object { $_.name -match "win-cuda.*x64\.zip$" } | Select-Object -First 1
    }
    if (-not $asset) {
        throw "Could not find a Windows CUDA x64 release asset. Re-run with -BuildFromSource."
    }
    $zipPath = Join-Path $Root $asset.name
    Write-Host "Downloading $($asset.name) ($($release.tag_name))..."
    Invoke-WebRequest -Uri $asset.browser_download_url -OutFile $zipPath
    Expand-Archive -Path $zipPath -DestinationPath $BinDir -Force
    Remove-Item $zipPath -Force
    $nestedExe = Get-ChildItem -Path $BinDir -Filter "llama-server.exe" -Recurse | Select-Object -First 1
    if ($nestedExe -and ($nestedExe.DirectoryName -ne $BinDir)) {
        Get-ChildItem -Path $nestedExe.DirectoryName | Move-Item -Destination $BinDir -Force
    }
    Write-Host "Installed llama.cpp binaries to $BinDir" -ForegroundColor Green
}

if ($BuildFromSource) {
    Write-Host "`n[1/3] Compiling llama.cpp from master for Blackwell RTX 5070 (sm_120) + Arrow Lake AVX2..." -ForegroundColor Yellow
    if (-not (Get-Command git -ErrorAction SilentlyContinue)) { throw "Git is required." }
    if (-not (Get-Command cmake -ErrorAction SilentlyContinue)) { throw "CMake is required." }
    if (-not (Get-Command nvcc -ErrorAction SilentlyContinue)) { throw "NVIDIA CUDA Toolkit (nvcc) is required." }

    if (-not (Test-Path $RepoDir)) {
        git clone --depth 1 https://github.com/ggml-org/llama.cpp.git $RepoDir
    } else {
        git -C $RepoDir pull --ff-only
    }

    $BuildDir = Join-Path $RepoDir "build"
    cmake -S $RepoDir -B $BuildDir `
        -G "Visual Studio 17 2022" -A x64 `
        -DGGML_CUDA=ON `
        -DCMAKE_CUDA_ARCHITECTURES="120" `
        -DGGML_CUDA_FA_ALL_QUANTS=ON `
        -DGGML_AVX2=ON `
        -DGGML_FMA=ON `
        -DGGML_F16C=ON `
        -DLLAMA_CURL=ON

    cmake --build $BuildDir --config Release -j 16 --target llama-server llama-cli llama-bench
    Copy-Item (Join-Path $BuildDir "bin\Release\*") -Destination $BinDir -Force
    Write-Host "Built and copied native sm_120 binaries to $BinDir" -ForegroundColor Green
}

Write-Host "`n[2/3] Pinning llama-server.exe and llama-bench.exe to High Performance GPU (RTX 5070)..." -ForegroundColor Yellow
$gpuPrefKey = "HKCU:\Software\Microsoft\DirectX\UserGpuPreferences"
if (-not (Test-Path $gpuPrefKey)) {
    New-Item -Path $gpuPrefKey -Force | Out-Null
}
foreach ($exeName in @("llama-server.exe", "llama-bench.exe", "llama-cli.exe")) {
    $exePath = Join-Path $BinDir $exeName
    if (Test-Path $exePath) {
        Set-ItemProperty -Path $gpuPrefKey -Name $exePath -Value "GpuPreference=2;"
    }
}
Write-Host "Hybrid graphics preference updated (GpuPreference=2)." -ForegroundColor Green

if (-not $SkipModelDownload) {
    Write-Host "`n[3/3] Downloading unsloth/Qwen4-35B-A3B-GGUF ($Quant)..." -ForegroundColor Yellow
    if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
        Write-Host "Installing huggingface_hub CLI..."
        python -m pip install -U "huggingface_hub[cli]"
    }

    $includeArgs = @("--include", "$Quant/*")
    if ($IncludeVision) {
        $includeArgs += @("--include", "mmproj-BF16.gguf")
    }
    if ($UpgradeEngramQ8) {
        $includeArgs += @("--include", "engram/*Q8_0*")
    }

    $hfArgs = @("download", "unsloth/Qwen4-35B-A3B-GGUF") + $includeArgs + @("--local-dir", $ModelsDir)
    & hf @hfArgs
    Write-Host "Model download complete in $ModelsDir" -ForegroundColor Green
} else {
    Write-Host "`n[3/3] Skipping model download (-SkipModelDownload)." -ForegroundColor Gray
}

Write-Host "`nSetup complete! Start the inference engine with:" -ForegroundColor Cyan
Write-Host "  python .\qwen4_engine.py status"
Write-Host "  python .\qwen4_engine.py serve --profile balanced"
Write-Host "  python .\qwen4_engine.py chat"
