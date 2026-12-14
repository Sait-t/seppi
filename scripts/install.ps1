# Seppi installer — installs seppi.exe and the `Seppi` PowerShell alias.
# Unzip the release and run:  .\install.ps1
$ErrorActionPreference = 'Stop'

$InstallDir = Join-Path $env:LOCALAPPDATA 'seppi'
$ExeName = 'seppi.exe'
$ExePath = Join-Path $InstallDir $ExeName

# Works from the release zip (install.ps1 next to seppi.exe) or from a source
# checkout (install.ps1 inside scripts\). Prefer a prebuilt exe when present.
$candidates = @(
  (Join-Path $PSScriptRoot $ExeName),
  (Join-Path (Split-Path -Parent $PSScriptRoot) $ExeName)
)
$prebuilt = $candidates | Where-Object { Test-Path $_ } | Select-Object -First 1
$sourceRoot = if ($prebuilt -and $prebuilt -eq (Join-Path $PSScriptRoot $ExeName)) {
  $PSScriptRoot
} else {
  Split-Path -Parent $PSScriptRoot
}

Write-Host '== Installing Seppi ==' -ForegroundColor Cyan

function Get-NodeMajor {
  try { return [int]((node --version) -replace 'v(\d+)\..*', '$1') } catch { return 0 }
}

New-Item -ItemType Directory -Force -Path $InstallDir | Out-Null

if ($prebuilt) {
  Write-Host "Using prebuilt $prebuilt"
  Copy-Item $prebuilt $ExePath -Force
}
else {
  $src = Join-Path $sourceRoot 'seppi.mjs'
  $build = Join-Path $sourceRoot 'build-exe.mjs'
  if (-not (Test-Path $src) -or -not (Test-Path $build)) {
    Write-Error 'No prebuilt seppi.exe and no sources found. Download the full release package (seppi-installer.zip).'
  }
  if ((Get-NodeMajor) -lt 20) {
    Write-Host 'Node.js >= 20 not found — installing via winget (OpenJS.NodeJS.LTS)…'
    winget install -e --id OpenJS.NodeJS.LTS --accept-source-agreements --accept-package-agreements
    $env:Path = [Environment]::GetEnvironmentVariable('Path', 'Machine') + ';' + [Environment]::GetEnvironmentVariable('Path', 'User')
    if ((Get-NodeMajor) -lt 20) { Write-Error 'Node.js install failed or PATH not refreshed. Re-run the installer.' }
  }
  Push-Location $sourceRoot
  try {
    if (-not (Test-Path (Join-Path $sourceRoot 'node_modules\postject'))) {
      Write-Host 'Installing build dependencies (postject, esbuild)…'
      npm install --no-audit --no-fund 2>&1 | Out-Null
    }
    Write-Host "Building $ExePath from source (Node $(node --version))…"
    node (Join-Path $sourceRoot 'build-exe.mjs') --out $ExePath
  }
  finally { Pop-Location }
}

# Add to user PATH if missing.
$userPath = [Environment]::GetEnvironmentVariable('Path', 'User')
if (($userPath -split ';') -notcontains $InstallDir) {
  [Environment]::SetEnvironmentVariable('Path', "$userPath;$InstallDir", 'User')
  Write-Host "Added $InstallDir to your user PATH."
}
$env:Path = "$env:Path;$InstallDir"

# Create the `Seppi` PowerShell alias in the profile.
$marker = '# >>> seppi >>>'
$aliasBlock = "`n$marker`nSet-Alias -Name Seppi -Value '$ExePath'`n# <<< seppi <<<"
$profiles = @((Join-Path $HOME 'Documents\WindowsPowerShell\Microsoft.PowerShell_profile.ps1'))
if (Get-Command pwsh -ErrorAction SilentlyContinue) {
  $profiles += Join-Path $HOME 'Documents\PowerShell\Microsoft.PowerShell_profile.ps1'
}
foreach ($profile in $profiles) {
  $dir = Split-Path -Parent $profile
  New-Item -ItemType Directory -Force -Path $dir | Out-Null
  $existing = ''
  if (Test-Path $profile) { $existing = Get-Content $profile -Raw }
  if ($existing -notlike "*$marker*") {
    Add-Content -Path $profile -Value $aliasBlock
    Write-Host "Added the 'Seppi' alias to $profile"
  }
}

Write-Host ''
Write-Host 'Seppi installed!' -ForegroundColor Green
Write-Host "  Location : $ExePath"
Write-Host '  Usage    : open a NEW terminal and type  Seppi'
Write-Host "             (in this terminal: $ExePath works right away)"
Read-Host 'Press Enter to close'