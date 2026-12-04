param(
  [switch]$ForcePpdb,
  [switch]$SkipPpdb,
  [switch]$SkipOllamaInstall,
  [switch]$SkipModelPull,
  [switch]$SkipWarmup,
  [switch]$RequireNvidiaOllama
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root = Resolve-Path (Join-Path $PSScriptRoot "..")
Set-Location $Root
$SpacyModelWheel = "https://github.com/explosion/spacy-models/releases/download/en_core_web_sm-3.8.0/en_core_web_sm-3.8.0-py3-none-any.whl"
$OllamaRuntimeScript = Join-Path $PSScriptRoot "ollama_runtime.ps1"
. $OllamaRuntimeScript

function Fail([string]$Message) {
  throw $Message
}

function Ensure-Command([string]$Name, [string]$InstallHint) {
  if (-not (Get-Command $Name -ErrorAction SilentlyContinue)) {
    Fail "Missing command '$Name'. $InstallHint"
  }
}

function Ensure-Uv {
  if (Get-Command uv -ErrorAction SilentlyContinue) {
    return
  }
  Invoke-RestMethod https://astral.sh/uv/install.ps1 | Invoke-Expression
  $uvPath = Join-Path $env:USERPROFILE ".local\bin"
  if ($env:Path -notlike "*$uvPath*") {
    $env:Path = "$uvPath;$env:Path"
  }
  if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
    Fail "uv installation finished but uv is not in PATH. Add $uvPath to PATH and rerun."
  }
}

function Invoke-Checked([string]$FilePath, [string[]]$Arguments) {
  Write-Host ("+ " + $FilePath + " " + ($Arguments -join " "))
  & $FilePath @Arguments
  if ($LASTEXITCODE -ne 0) {
    Fail "Command failed: $FilePath $($Arguments -join ' ')"
  }
}

function Python-InVenv([string]$VenvPath) {
  return (Join-Path $VenvPath "Scripts\python.exe")
}

function Ensure-Venv([string]$VenvPath) {
  $python = Python-InVenv $VenvPath
  if ($env:UV_VENV_CLEAR -eq "1" -or $env:UV_VENV_CLEAR -eq "true") {
    Invoke-Checked "uv" @("venv", "--clear", "--python", "3.13", $VenvPath)
  } elseif (Test-Path $python) {
    Write-Host "Reusing existing virtual environment at: $VenvPath"
  } elseif (Test-Path $VenvPath) {
    Fail "$VenvPath exists but $python is missing. Remove that directory or rerun with UV_VENV_CLEAR=1."
  } else {
    Invoke-Checked "uv" @("venv", "--python", "3.13", $VenvPath)
  }
  Write-Host "Using pip bundled with virtual environment: $python"
}

function Install-Requirements([string]$Python, [string]$Requirements) {
  if (-not (Test-Path $Requirements)) {
    Fail "Requirements file not found: $Requirements"
  }
  Invoke-Checked "uv" @("pip", "install", "--python", $Python, "-r", $Requirements)
}

function Install-BaselineRequirements([string]$Python, [string]$Requirements) {
  if (-not (Test-Path $Requirements)) {
    Fail "Requirements file not found: $Requirements"
  }
  # The submodules pin Linux CUDA packages. The Windows PyTorch wheel provides its own runtime.
  Get-Content -LiteralPath $Requirements |
    Where-Object { $_ -notmatch '^\s*(?:nvidia-[-\w]+|triton)\s*==' } |
    & uv pip install --python $Python -r -
  if ($LASTEXITCODE -ne 0) {
    Fail "Could not install Windows requirements from $Requirements"
  }
}

function Install-SpacyModel([string]$Python) {
  Invoke-Checked "uv" @("pip", "install", "--python", $Python, $SpacyModelWheel)
}

function Sync-Submodules {
  Ensure-Command "git" "Install Git for Windows and rerun."
  Invoke-Checked "git" @("submodule", "sync", "--recursive")
  Invoke-Checked "git" @("submodule", "update", "--init", "--recursive")
}

function Sync-BinaryRepository {
  $binaryDir = Join-Path $Root "baselines\external\binary-mopso-cd"
  if (Test-Path (Join-Path $binaryDir ".git")) {
    Invoke-Checked "git" @("-C", $binaryDir, "fetch", "origin")
    Invoke-Checked "git" @("-C", $binaryDir, "checkout", "dev")
    Invoke-Checked "git" @("-C", $binaryDir, "pull", "--ff-only", "origin", "dev")
    return
  }
  if (Test-Path $binaryDir) {
    Fail "$binaryDir exists but is not a git repository. Move it or remove it before rerunning."
  }
  Invoke-Checked "git" @("clone", "--branch", "dev", "https://github.com/escmHEX/BMOPSO-CD.git", $binaryDir)
}

function Has-KaggleCredentials {
  if (-not [string]::IsNullOrWhiteSpace($env:KAGGLE_API_TOKEN)) {
    return $true
  }
  $accessToken = Join-Path $env:USERPROFILE ".kaggle\access_token"
  if (Test-Path $accessToken) {
    return $true
  }
  $kaggleJson = Join-Path $env:USERPROFILE ".kaggle\kaggle.json"
  if (Test-Path $kaggleJson) {
    return $true
  }
  return -not [string]::IsNullOrWhiteSpace($env:KAGGLE_USERNAME) -and -not [string]::IsNullOrWhiteSpace($env:KAGGLE_KEY)
}

function Prepare-Ppdb([string]$PortalPython) {
  if ($SkipPpdb) {
    Write-Host "Skipping PPDB download and index generation."
    return
  }
  $ppdbDir = Join-Path $Root "data\external\ppdb"
  $ppdbSource = Join-Path $ppdbDir "ppdb-2.0-s-all"
  $ppdbIndex = Join-Path $Root "data\turbulence\ppdb_index.json"
  if ($ForcePpdb -or -not (Test-Path $ppdbSource)) {
    if (-not (Has-KaggleCredentials)) {
      Fail "Kaggle credentials are missing. Configure KAGGLE_API_TOKEN, %USERPROFILE%\.kaggle\access_token, %USERPROFILE%\.kaggle\kaggle.json, or KAGGLE_USERNAME/KAGGLE_KEY for cudawarrior/ppdb-2-0-s-all."
    }
    New-Item -ItemType Directory -Force -Path $ppdbDir | Out-Null
    Invoke-Checked $PortalPython @("-m", "kaggle", "datasets", "download", "-d", "cudawarrior/ppdb-2-0-s-all", "-p", $ppdbDir, "--unzip")
    if (-not (Test-Path $ppdbSource)) {
      $candidate = Get-ChildItem -Path $ppdbDir -Recurse -File |
        Where-Object { $_.Name -eq "ppdb-2.0-s-all" -or $_.Name -eq "ppdb-2.0-s-all.gz" } |
        Select-Object -First 1
      if (-not $candidate) {
        Fail "Kaggle download completed but ppdb-2.0-s-all was not found under $ppdbDir."
      }
      if ($candidate.Name.EndsWith(".gz")) {
        Invoke-Checked $PortalPython @("-c", "import gzip, shutil, sys; shutil.copyfileobj(gzip.open(sys.argv[1], 'rb'), open(sys.argv[2], 'wb'))", $candidate.FullName, $ppdbSource)
      } else {
        Copy-Item -LiteralPath $candidate.FullName -Destination $ppdbSource -Force
      }
    }
  }
  if ($ForcePpdb -or -not (Test-Path $ppdbIndex)) {
    Invoke-Checked $PortalPython @("scripts\prepare_ppdb_index.py", "--source", $ppdbSource, "--output", $ppdbIndex)
  }
}

function Prepare-BinaryPpdbIndex([string]$BinaryPython) {
  if ($SkipPpdb) {
    Write-Host "Skipping Binary PPDB SQLite index generation."
    return
  }
  $ppdbSource = Join-Path $Root "data\external\ppdb\ppdb-2.0-s-all"
  $ppdbIndex = Join-Path $Root "data\turbulence\ppdb_index.sqlite"
  if (-not (Test-Path $ppdbSource)) {
    Fail "PPDB source is missing at $ppdbSource; rerun without -SkipPpdb after configuring Kaggle credentials."
  }
  if ($ForcePpdb -or -not (Test-Path $ppdbIndex)) {
    Invoke-Checked $BinaryPython @(
      "-c",
      "from pathlib import Path; import sys; from binary_mopso_cd.services.ppdb import build_sqlite_index; build_sqlite_index(Path(sys.argv[1]), Path(sys.argv[2]))",
      $ppdbSource,
      $ppdbIndex
    )
  }
}

Ensure-Command "git" "Install Git for Windows and rerun."
if ($RequireNvidiaOllama) {
  Install-OllamaPinnedVersion -SkipInstall:$SkipOllamaInstall
}
Ensure-OllamaRuntime
Ensure-Uv
Invoke-Checked "uv" @("python", "install", "3.13")
Sync-Submodules
Sync-BinaryRepository

Ensure-Venv ".venv"
$portalPython = Python-InVenv ".venv"
Install-Requirements $portalPython "requirements.backend.txt"
Invoke-Checked "uv" @("pip", "install", "--python", $portalPython, "kaggle")

foreach ($proposal in @("evolmd", "evolmd-mo", "mesap")) {
  Ensure-Venv "baselines\venvs\$proposal"
  $proposalPython = Python-InVenv "baselines\venvs\$proposal"
  Install-BaselineRequirements $proposalPython "baselines\external\$proposal\requirements.txt"
  if ($proposal -eq "evolmd-mo") {
    Install-SpacyModel $proposalPython
  }
}

Ensure-Venv "baselines\venvs\binary-mopso-cd"
$binaryPython = Python-InVenv "baselines\venvs\binary-mopso-cd"
Invoke-Checked "uv" @("pip", "install", "--python", $binaryPython, "-e", "baselines\external\binary-mopso-cd[models]")
Install-SpacyModel $binaryPython

Invoke-Checked $portalPython @("scripts\setup_runtime.py", "--write-comparator-config", "--platform", "win32")
Prepare-Ppdb $portalPython
Prepare-BinaryPpdbIndex $binaryPython

if (-not $SkipWarmup) {
  $warmupArgs = @("scripts\warmup_runtime.py")
  if ($SkipModelPull) {
    $warmupArgs += "--skip-ollama"
  }
  Invoke-Checked $portalPython $warmupArgs
}
if ($RequireNvidiaOllama) {
  Ensure-OllamaGpuRuntime -SkipInstall
}

Write-Host "Setup complete."
Write-Host "Use:"
Write-Host "  .\.venv\Scripts\python.exe server.py"
Write-Host "  .\.venv\Scripts\python.exe scripts\verify_install.py --base-url http://127.0.0.1:4173"
