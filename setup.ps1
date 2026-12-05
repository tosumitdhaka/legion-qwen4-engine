<#
.SYNOPSIS
    Windows 11 Setup & Blackwell (sm_120) Builder for Lenovo Legion 5 Pro Local LLM Engine (v0.2.0).
.DESCRIPTION
    1. Installs or compiles llama.cpp with RTX 5070 (sm_120) CUDA kernels + matching cudart DLLs.
    2. Configures Windows Hybrid Graphics GPU preference so llama-server.exe always uses the RTX 5070.
    3. Downloads Qwen4-35B-A3B (default) or any Hugging Face GGUF repository into models/.
.EXAMPLE
    .\setup.ps1 -Quant UD-IQ4_XS
    .\setup.ps1 -HfRepo unsloth/Qwen3.5-35B-A3B-GGUF -IncludePattern "*UD-IQ4_XS*" -SkipBinaryInstall
    .\setup.ps1 -Quant UD-IQ4_XS -BuildFromSource
#>

param(
    [string]$HfRepo = "unsloth/Qwen4-35B-A3B-GGUF",
    [string]$Quant = "UD-IQ4_XS",
    [string]$IncludePattern = "",
    [ValidateSet("12", "13")]
    [string]$CudaVersion = "12",
    [switch]$BuildFromSource,
    [switch]$DownloadPrebuilt,
    [switch]$SkipBinaryInstall,
    [switch]$IncludeVision,
    [switch]$UpgradeEngramQ8,
    [switch]$SkipModelDownload
)

$ErrorActionPreference = "Stop"
$ProgressPreference = "SilentlyContinue"
[Net.ServicePointManager]::SecurityProtocol = [Net.SecurityProtocolType]::Tls12

$Root = Split-Path -Parent $MyInvocation.MyCommand.Path
$BinDir = Join-Path $Root "bin"
$ModelsDir = Join-Path $Root "models"
$RepoDir = Join-Path $Root "llama.cpp"

New-Item -ItemType Directory -Force -Path $BinDir, $ModelsDir | Out-Null

Write-Host "=== Lenovo Legion 5 Pro Local LLM Engine Setup (v0.2.0) ===" -ForegroundColor Cyan
Write-Host "Target Hardware: Ultra 9 275HX | 32 GB DDR5 | RTX 5070 8 GB (sm_120)"
Write-Host "Model Repo     : $HfRepo ($Quant)"

if (-not $SkipBinaryInstall) {
    if (-not $BuildFromSource -and -not $DownloadPrebuilt) {
        $DownloadPrebuilt = $true
    }

    function Resolve-LlamaBinaryRelease {
        $headers = @{ "User-Agent" = "legion-qwen4-engine-setup" }
        $latest = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest" -Headers $headers

        $nightlyAsset = $latest.assets | Where-Object { $_.name -eq "nightly-tag.txt" } | Select-Object -First 1
        if ($nightlyAsset) {
            $nightlyTag = (Invoke-RestMethod -Uri $nightlyAsset.browser_download_url -Headers $headers).ToString().Trim()
            Write-Host "Latest stable release $($latest.tag_name) -> binary build $nightlyTag"
            return Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases/tags/$nightlyTag" -Headers $headers
        }

        if ($latest.assets | Where-Object { $_.name -match "^llama-.*-bin-win-cuda-.*-x64\.zip$" }) {
            return $latest
        }

        $releases = Invoke-RestMethod -Uri "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=10" -Headers $headers
        foreach ($rel in $releases) {
            if ($rel.assets | Where-Object { $_.name -match "^llama-.*-bin-win-cuda-.*-x64\.zip$" }) {
                return $rel
            }
        }
        throw "Could not locate a ggml-org/llama.cpp release with Windows CUDA x64 binaries. Re-run with -BuildFromSource."
    }

    if ($DownloadPrebuilt) {
        Write-Host "`n[1/3] Fetching latest official ggml-org/llama.cpp Windows CUDA $CudaVersion release..." -ForegroundColor Yellow
        $release = Resolve-LlamaBinaryRelease

        $binPattern = "^llama-.*-bin-win-cuda-$CudaVersion\..*-x64\.zip$"
        $cudartPattern = "^cudart-llama-bin-win-cuda-$CudaVersion\..*-x64\.zip$"

        $binAsset = $release.assets | Where-Object { $_.name -match $binPattern } | Select-Object -First 1
        $cudartAsset = $release.assets | Where-Object { $_.name -match $cudartPattern } | Select-Object -First 1

        if (-not $binAsset) {
            $binAsset = $release.assets | Where-Object { $_.name -match "^llama-.*-bin-win-cuda-.*-x64\.zip$" } | Select-Object -First 1
        }
        if (-not $binAsset) {
            throw "Could not find a Windows CUDA x64 binary asset in $($release.tag_name). Re-run with -BuildFromSource."
        }

        $binZip = Join-Path $Root $binAsset.name
        Write-Host "Downloading $($binAsset.name) ($($release.tag_name))..."
        Invoke-WebRequest -Uri $binAsset.browser_download_url -OutFile $binZip
        Expand-Archive -Path $binZip -DestinationPath $BinDir -Force
        Remove-Item $binZip -Force

        if ($cudartAsset) {
            $cudartZip = Join-Path $Root $cudartAsset.name
            Write-Host "Downloading matching CUDA DLLs: $($cudartAsset.name)..."
            Invoke-WebRequest -Uri $cudartAsset.browser_download_url -OutFile $cudartZip
            Expand-Archive -Path $cudartZip -DestinationPath $BinDir -Force
            Remove-Item $cudartZip -Force
        }

        $nestedExe = Get-ChildItem -Path $BinDir -Filter "llama-server.exe" -Recurse | Select-Object -First 1
        if ($nestedExe -and ($nestedExe.DirectoryName -ne $BinDir)) {
            Get-ChildItem -Path $nestedExe.DirectoryName | Move-Item -Destination $BinDir -Force
        }
        Write-Host "Installed llama.cpp ($($release.tag_name)) + CUDA DLLs to $BinDir" -ForegroundColor Green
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
} else {
    Write-Host "`n[1-2/3] Skipping binary install (-SkipBinaryInstall)." -ForegroundColor Gray
}

if (-not $SkipModelDownload) {
    Write-Host "`n[3/3] Downloading $HfRepo..." -ForegroundColor Yellow
    if (-not (Get-Command hf -ErrorAction SilentlyContinue)) {
        Write-Host "Installing huggingface_hub CLI..."
        python -m pip install -U "huggingface_hub[cli]"
    }

    $pattern = if ($IncludePattern) { $IncludePattern } else { "$Quant/*" }
    $includeArgs = @("--include", $pattern)
    if ($IncludeVision) {
        $includeArgs += @("--include", "mmproj-BF16.gguf")
    }
    if ($UpgradeEngramQ8) {
        $includeArgs += @("--include", "engram/*Q8_0*")
    }

    $hfArgs = @("download", $HfRepo) + $includeArgs + @("--local-dir", $ModelsDir)
    & hf @hfArgs
    Write-Host "Model download complete in $ModelsDir" -ForegroundColor Green
} else {
    Write-Host "`n[3/3] Skipping model download (-SkipModelDownload)." -ForegroundColor Gray
}

Write-Host "`nSetup complete! Start the inference engine with:" -ForegroundColor Cyan
Write-Host "  python .\qwen4_engine.py status"
Write-Host "  python .\qwen4_engine.py serve --profile balanced"
Write-Host "  python .\qwen4_engine.py chat"
