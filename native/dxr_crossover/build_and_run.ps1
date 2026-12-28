param(
  [switch]$DebugLayer,
  [switch]$BuildOnly
)
$ErrorActionPreference = "Stop"

$benchDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$dxc = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.22000.0\x64\dxc.exe"
$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
$hlsl = Join-Path $benchDir "shaders.hlsl"
$dxilDir = Join-Path $benchDir "dxil"
New-Item -ItemType Directory -Force -Path $dxilDir | Out-Null

Write-Host "[1/3] Compiling HLSL shaders (SM 6.5 / SM 6.6, -O3 -WX)..."
$shaders = @(
  @("csDirectSun",            "cs_6_5", "TEST12"),
  @("csPtGt512",              "cs_6_5", "TEST12"),
  @("csProbeBake",            "cs_6_5", "TEST12"),
  @("csBitUpdateDynMulti",    "cs_6_6", "TEST12"),
  @("csBitUpdateDyn32",       "cs_6_6", "TEST12"),
  @("csBitRelight",           "cs_6_6", "TEST12"),
  @("csDynObjRelight",        "cs_6_6", "TEST12"),
  @("csDxrGi8",               "cs_6_5", "TEST12"),
  @("csDxrGi32",              "cs_6_5", "TEST12"),
  @("csDxrGiSweep",           "cs_6_5", "TEST12"),
  @("csDxrFixedOpenings8",    "cs_6_5", "TEST12"),
  @("csDxrFixedOpenings32",   "cs_6_5", "TEST12"),
  @("csDxrFixedOpeningsSweep","cs_6_5", "TEST12"),
  @("csDxrFull2Bounce8",      "cs_6_5", "TEST12"),
  @("csDxrFull2Bounce32",     "cs_6_5", "TEST12"),
  @("csBitGiU64_8",           "cs_6_6", "TEST12"),
  @("csBitGiU64_32",          "cs_6_6", "TEST12"),
  @("csBitGiU64Sweep",        "cs_6_6", "TEST12"),
  @("csHybridDxr1BitMb8",     "cs_6_6", "TEST12"),
  @("csHybridDxr1BitMb32",    "cs_6_6", "TEST12"),
  @("csDeformChunkTris",      "cs_6_6", "TEST15_VOX"),
  @("csShatterChunkTris",     "cs_6_6", "TEST15_VOX"),
  @("csBitVoxClear",          "cs_6_6", "TEST15_VOX"),
  @("csBitVoxelizeDeformed",  "cs_6_6", "TEST15_VOX"),
  @("csBitVoxPrepLarge",      "cs_6_6", "TEST15_VOX"),
  @("csBitVoxelizeLarge",     "cs_6_6", "TEST15_VOX"),
  @("csBitVoxFinalize",       "cs_6_6", "TEST15_VOX"),
  @("csBitVoxPrepIndirect",   "cs_6_6", "TEST15_VOX"),
  @("csDefVoxRelight",        "cs_6_6", "TEST15_TRACE"),
  @("csBitRelightDef",        "cs_6_6", "TEST15_TRACE"),
  @("csBitGiU64Def_8",        "cs_6_6", "TEST15_TRACE"),
  @("csBitGiU64Def_32",       "cs_6_6", "TEST15_TRACE"),
  @("csBitGiU64DefSweep",     "cs_6_6", "TEST15_TRACE"),
  @("vsShadow",               "vs_6_5", "TEST12"),
  @("psShadow",               "ps_6_5", "TEST12"),
  @("vsVisSponza",            "vs_6_5", "TEST12"),
  @("psVisSponza",            "ps_6_5", "TEST12"),
  @("vsSky",                  "vs_6_5", "TEST12"),
  @("psSky",                  "ps_6_5", "TEST12"),
  @("vsMicroTri",             "vs_6_5", "TEST3"),
  @("psMicroTri",             "ps_6_5", "TEST3"),
  @("psMicroTriUnshaded",     "ps_6_5", "TEST3"),
  @("vsMicroSky",             "vs_6_5", "TEST3"),
  @("psMicroSky",             "ps_6_5", "TEST3"),
  @("csMicroA64Clear",        "cs_6_6", "TEST3"),
  @("csMicroA64Splat",        "cs_6_6", "TEST3"),
  @("csMicroA64PrepIndirect", "cs_6_6", "TEST3"),
  @("csMicroA64SplatLarge",   "cs_6_6", "TEST3"),
  @("csMicroA64Resolve",      "cs_6_6", "TEST3"),
  @("csMicroHybClear",        "cs_6_6", "TEST3"),
  @("csMicroHybProjectSplat", "cs_6_6", "TEST3"),
  @("csMicroTileClear",       "cs_6_6", "TEST3"),
  @("csMicroTileProject",     "cs_6_6", "TEST3"),
  @("csMicroPrepBinIndirect", "cs_6_6", "TEST3"),
  @("csMicroTileScanBlock",   "cs_6_6", "TEST3"),
  @("csMicroTileScanTop",     "cs_6_6", "TEST3"),
  @("csMicroTileScanAdd",     "cs_6_6", "TEST3"),
  @("csMicroTileBin",         "cs_6_6", "TEST3"),
  @("csMicroTileResolve",     "cs_6_6", "TEST3")
)

foreach ($s in $shaders) {
  $entry = $s[0]; $target = $s[1]; $def = $s[2]
  & $dxc -T $target -E $entry -D $def -O3 -WX $hlsl -Fo (Join-Path $dxilDir "$entry.dxil")
  if ($LASTEXITCODE -ne 0) { throw "DXC failed on $entry" }
}
Write-Host "  All $($shaders.Count) HLSL shaders compiled cleanly (0 warnings, 0 errors)."

Write-Host "[2/3] Compiling main.cpp (MSVC cl.exe /O2 /EHsc /std:c++17 /W3 /WX)..."
$exePath = Join-Path $benchDir "dxr_crossover.exe"
$objPath = Join-Path $benchDir "main.obj"
$srcPath = Join-Path $benchDir "main.cpp"
$cmdLine = "call `"$vcvars`" >nul && cl.exe /nologo /O2 /EHsc /std:c++17 /W3 /WX /Fo`"$objPath`" /Fe`"$exePath`" `"$srcPath`" /link d3d12.lib dxgi.lib dxguid.lib ole32.lib windowscodecs.lib"
cmd /c $cmdLine
if ($LASTEXITCODE -ne 0) { throw "MSVC compilation failed" }
Write-Host "  Built $exePath cleanly (0 warnings, 0 errors)."

if ($BuildOnly) { exit 0 }

Write-Host "[3/3] Running dxr_crossover.exe on RTX 5080..."
if ($DebugLayer) {
  & $exePath --debug
} else {
  & $exePath
}
if ($LASTEXITCODE -ne 0) { throw "dxr_crossover.exe exited with code $LASTEXITCODE" }
