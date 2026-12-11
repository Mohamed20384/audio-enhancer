# One-time setup for Audio Enhancer (Windows PowerShell).
#   .\setup.ps1          CPU build of PyTorch (default)
#   .\setup.ps1 -Gpu     CUDA 12.8 build of PyTorch (NVIDIA GPU, ~3 GB download)
param([switch]$Gpu)

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot

function Invoke-Step([string]$what, [scriptblock]$cmd) {
    Write-Host "==> $what" -ForegroundColor Cyan
    & $cmd
    if ($LASTEXITCODE -ne 0) { throw "Step failed ($what), exit code $LASTEXITCODE. Fix the error above and run setup.ps1 again." }
}

if (-not (Get-Command ffmpeg -ErrorAction SilentlyContinue)) {
    Write-Host "FFmpeg not found. Install it with:  winget install Gyan.FFmpeg   (then reopen PowerShell)" -ForegroundColor Yellow
    exit 1
}

# Keep pip's cache AND its temp/build folders next to the project. pip unpacks
# wheels in %TEMP% (the system drive); the CUDA torch wheel alone is 3.3 GB.
$env:PIP_CACHE_DIR = Join-Path $PSScriptRoot ".cache\pip"
$tmp = Join-Path $PSScriptRoot ".cache\tmp"
New-Item -ItemType Directory -Force $tmp | Out-Null
$env:TMP = $tmp
$env:TEMP = $tmp

if (-not (Test-Path ".venv\Scripts\python.exe")) {
    Invoke-Step "Create virtual environment (.venv, Python 3.11)" { py -3.11 -m venv .venv }
}
$py = Join-Path $PSScriptRoot ".venv\Scripts\python.exe"
Invoke-Step "Upgrade pip" { & $py -m pip install --upgrade pip }

# The local version label (+cpu / +cu128) matters: without it pip treats an installed
# 2.7.1+cpu as already satisfying "torch==2.7.1" and would never switch builds.
$build = if ($Gpu) { "cu128" } else { "cpu" }
$index = "https://download.pytorch.org/whl/$build"
Invoke-Step "Install PyTorch 2.7.1 ($build)" {
    & $py -m pip install --resume-retries 20 "torch==2.7.1+$build" "torchaudio==2.7.1+$build" "torchvision==0.22.1+$build" --index-url $index
}
Invoke-Step "Install dependencies" { & $py -m pip install -r requirements.txt }
Invoke-Step "Check dependency consistency" { & $py -m pip check }
Invoke-Step "Download models into .\models (about 640 MB)" { & $py -m enhancer.download_models }
Invoke-Step "Report PyTorch device" {
    & $py -c "import torch; print('PyTorch', torch.__version__, '| CUDA available:', torch.cuda.is_available())"
}
Write-Host "Setup complete. Start the app with  .\run_app.ps1" -ForegroundColor Green
