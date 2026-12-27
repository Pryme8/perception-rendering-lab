param(
  [switch]$DebugLayer
)
$ErrorActionPreference = "Stop"

$benchDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$dxc = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.22000.0\x64\dxc.exe"
$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
$hlsl = Join-Path $benchDir "shaders.hlsl"
$dxilDir = Join-Path $benchDir "dxil"
New-Item -ItemType Directory -Force -Path $dxilDir | Out-Null

Write-Host "[1/3] Compiling 30 HLSL shaders (SM 6.5 / SM 6.6, -O3 -WX)..."
$shaders = @(
  @("csDirectSun",            "cs_6_5", "BENCH1"),
  @("csPtGt512",              "cs_6_5", "BENCH1"),
  @("csProbeBake",            "cs_6_5", "BENCH1"),
  @("csBitRelight",           "cs_6_5", "BENCH1"),
  @("csBitUpdateDyn",         "cs_6_6", "BENCH1"),
  @("csDxrGi8",               "cs_6_5", "BENCH1"),
  @("csDxrGi32",              "cs_6_5", "BENCH1"),
  @("csDxrGi32Breached",      "cs_6_5", "BENCH1"),
  @("csBitGiU32_8",           "cs_6_5", "BENCH1"),
  @("csBitGiU32_32",          "cs_6_5", "BENCH1"),
  @("csBitGiU64_8",           "cs_6_6", "BENCH1"),
  @("csBitGiU64_32",          "cs_6_6", "BENCH1"),
  @("vsShadow",               "vs_6_5", "BENCH2"),
  @("psShadow",               "ps_6_5", "BENCH2"),
  @("vsHwTri",                "vs_6_5", "BENCH2"),
  @("psHwTri",                "ps_6_5", "BENCH2"),
  @("vsSky",                  "vs_6_5", "BENCH2"),
  @("psSky",                  "ps_6_5", "BENCH2"),
  @("csAtomic64Clear",        "cs_6_6", "BENCH2"),
  @("csAtomic64Splat",        "cs_6_6", "BENCH2"),
  @("csAtomic64PrepIndirect", "cs_6_6", "BENCH2"),
  @("csAtomic64SplatLarge",   "cs_6_6", "BENCH2"),
  @("csAtomic64Resolve",      "cs_6_6", "BENCH2"),
  @("csTileClear",            "cs_6_6", "BENCH2"),
  @("csTileProject",          "cs_6_6", "BENCH2"),
  @("csTileScanBlock",        "cs_6_6", "BENCH2"),
  @("csTileScanTop",          "cs_6_6", "BENCH2"),
  @("csTileScanAdd",          "cs_6_6", "BENCH2"),
  @("csTileBin",              "cs_6_6", "BENCH2"),
  @("csTileResolve",          "cs_6_6", "BENCH2")
)

foreach ($s in $shaders) {
  $entry = $s[0]; $target = $s[1]; $def = $s[2]
  & $dxc -T $target -E $entry -D $def -O3 -WX $hlsl -Fo (Join-Path $dxilDir "$entry.dxil")
  if ($LASTEXITCODE -ne 0) { throw "DXC failed on $entry" }
}
Write-Host "  All $($shaders.Count) HLSL shaders compiled cleanly (0 warnings, 0 errors)."

Write-Host "[2/3] Compiling main.cpp (MSVC cl.exe /O2 /EHsc /std:c++17 /W3 /WX)..."
$exePath = Join-Path $benchDir "dxr_bench.exe"
$objPath = Join-Path $benchDir "main.obj"
$srcPath = Join-Path $benchDir "main.cpp"
$cmdLine = "call `"$vcvars`" >nul && cl.exe /nologo /O2 /EHsc /std:c++17 /W3 /WX /Fo`"$objPath`" /Fe`"$exePath`" `"$srcPath`" /link d3d12.lib dxgi.lib dxguid.lib ole32.lib windowscodecs.lib"
cmd /c $cmdLine
if ($LASTEXITCODE -ne 0) { throw "MSVC compilation failed" }
Write-Host "  Built $exePath cleanly (0 warnings, 0 errors)."

Write-Host "[3/3] Running dxr_bench.exe on RTX 5080..."
if ($DebugLayer) {
  & $exePath --debug
} else {
  & $exePath
}
if ($LASTEXITCODE -ne 0) { throw "dxr_bench.exe exited with code $LASTEXITCODE" }
