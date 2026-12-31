$ErrorActionPreference = "Stop"

$repoRoot = Split-Path -Parent $MyInvocation.MyCommand.Path
$srcDir = Join-Path $repoRoot "hdri_split"

# Auto-detect latest Blender version directory under %APPDATA%\Blender Foundation\Blender
$blenderBase = Join-Path $env:APPDATA "Blender Foundation\Blender"
$blenderVer = ""
if (Test-Path $blenderBase) {
    $vers = Get-ChildItem $blenderBase -Directory | Where-Object { $_.Name -match '^\d+\.\d+$' } | Sort-Object { [version]$_.Name } -Descending
    if ($vers) { $blenderVer = $vers[0].Name }
}
if (-not $blenderVer) { $blenderVer = "5.3" }

$extRoot = Join-Path $blenderBase "$blenderVer\extensions\user_default"
$dstDir = Join-Path $extRoot "hdri_split"

# Resolve blender.exe across standard install locations and PATH
$blenderExe = $null
$candidates = @(
    "C:\Program Files\Blender Foundation\Blender $blenderVer\blender.exe",
    (Join-Path $env:LOCALAPPDATA "Programs\Blender Foundation\Blender $blenderVer\blender.exe")
)
foreach ($c in $candidates) {
    if (Test-Path $c) { $blenderExe = $c; break }
}
if (-not $blenderExe) {
    $cmd = Get-Command blender -ErrorAction SilentlyContinue
    if ($cmd) { $blenderExe = $cmd.Source }
}

if (-not (Test-Path $srcDir)) {
    throw "Source extension folder not found: $srcDir"
}

New-Item -ItemType Directory -Force -Path $extRoot | Out-Null
if (Test-Path $dstDir) {
    Remove-Item -Recurse -Force $dstDir
}
Copy-Item -Recurse -Force $srcDir $dstDir
# Remove any local __pycache__
Get-ChildItem -Path $dstDir -Recurse -Directory -Filter "__pycache__" | Remove-Item -Recurse -Force -ErrorAction SilentlyContinue

Write-Host "Installed hdri_split -> $dstDir"

if ($blenderExe) {
    $expr = "import bpy, addon_utils; mod = 'bl_ext.user_default.hdri_split'; addon_utils.modules_refresh(); bpy.ops.preferences.addon_enable(module=mod); bpy.ops.wm.save_userpref(); print('ENABLED:', mod, addon_utils.check(mod))"
    & $blenderExe --background --python-expr $expr
    if ($LASTEXITCODE -ne 0) {
        throw "Failed to enable extension in Blender $blenderVer (exit code $LASTEXITCODE)"
    }
} else {
    Write-Warning "Blender executable not found. Enable 'HDRI Split' manually in Preferences > Extensions."
}
