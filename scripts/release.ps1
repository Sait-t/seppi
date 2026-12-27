# Builds seppi.exe from seppi.mjs (Node SEA), the zip installer package,
# and attaches everything to the GitHub release for the current tag.
# Usage (from repo root):  node scripts\release.mjs [tag]
$ErrorActionPreference = 'Stop'
$Tag = $args[0]
if (-not $Tag) {
  try { $Tag = (git describe --tags --abbrev=0).Trim() } catch { Write-Error 'No tag given and no git tag found.'; exit 1 }
}
$Root = Split-Path -Parent $PSScriptRoot
$Zip = Join-Path $env:TEMP "seppi-$Tag.zip"
$Staging = Join-Path $env:TEMP "seppi-$Tag"

Write-Host 'Staging package…'
if (Test-Path $Staging) { Remove-Item $Staging -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Staging | Out-Null
Copy-Item (Join-Path $Root 'seppi.mjs') $Staging
Copy-Item (Join-Path $Root 'package.json') $Staging
Copy-Item (Join-Path $Root 'README.md') $Staging
Copy-Item (Join-Path $Root 'build-exe.mjs') $Staging
Copy-Item (Join-Path $Root 'scripts') $Staging -Recurse
Copy-Item (Join-Path $Staging 'scripts\install.ps1') $Staging  # keep as-is
# install.sh must keep LF endings so it stays runnable on Linux.
$sh = Join-Path $Staging 'scripts\install.sh'
if (Test-Path $sh) {
  $text = [IO.File]::ReadAllText($sh) -replace "`r`n", "`n"
  [IO.File]::WriteAllText($sh, $text)
}
# install.ps1 expects sources next to it; run from scripts/ or repo root.
Copy-Item (Join-Path $Root 'LICENSE') $Staging -ErrorAction SilentlyContinue

Write-Host "Building exe…"
node (Join-Path $Root 'build-exe.mjs') --out (Join-Path $Staging 'seppi.exe')
if ($LASTEXITCODE -ne 0) { exit 1 }

if (Test-Path $Zip) { Remove-Item $Zip -Force }
Write-Host 'Zipping…'
Compress-Archive -Path (Join-Path $Staging '*') -DestinationPath $Zip

Write-Host "Creating/updating GitHub release $Tag…"
# Probe without letting a missing release kill the script: under EAP=Stop a
# native command's stderr ("release not found") becomes a terminating error.
$prevEap = $ErrorActionPreference
$ErrorActionPreference = 'Continue'
gh release view $Tag --repo Sait-t/seppi 2>$null | Out-Null
$releaseExists = $LASTEXITCODE -eq 0
$ErrorActionPreference = $prevEap
if (-not $releaseExists) {
  gh release create $Tag --repo Sait-t/seppi --title "Seppi $Tag" --notes "Interactive Seppia server launcher. Run install.ps1 after unzipping."
}
gh release upload $Tag $Zip --repo Sait-t/seppi --clobber
Write-Host "Done: https://github.com/Sait-t/seppi/releases/tag/$Tag"