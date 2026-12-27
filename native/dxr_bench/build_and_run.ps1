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

Write-Host "[1/3] Compiling 49 HLSL shaders (SM 6.5 / SM 6.6 + FP16, -O3 -WX)..."
$shaders = @(
  @("csDirectSun",            "cs_6_5", "BENCH1", $false),
  @("csPtGt512",              "cs_6_5", "BENCH1", $false),
  @("csProbeBake",            "cs_6_5", "BENCH1", $false),
  @("csBitRelight",           "cs_6_5", "BENCH1", $false),
  @("csBitUpdateDyn",         "cs_6_6", "BENCH1", $false),
  @("csDxrGi8",               "cs_6_5", "BENCH1", $false),
  @("csDxrGi32",              "cs_6_5", "BENCH1", $false),
  @("csDxrGi32Breached",      "cs_6_5", "BENCH1", $false),
  @("csBitGiU32_8",           "cs_6_5", "BENCH1", $false),
  @("csBitGiU32_32",          "cs_6_5", "BENCH1", $false),
  @("csBitGiU64_8",           "cs_6_6", "BENCH1", $false),
  @("csBitGiU64_32",          "cs_6_6", "BENCH1", $false),
  @("vsShadow",               "vs_6_5", "BENCH2", $false),
  @("psShadow",               "ps_6_5", "BENCH2", $false),
  @("vsHwTri",                "vs_6_5", "BENCH2", $false),
  @("psHwTri",                "ps_6_5", "BENCH2", $false),
  @("vsSky",                  "vs_6_5", "BENCH2", $false),
  @("psSky",                  "ps_6_5", "BENCH2", $false),
  @("csAtomic64Clear",        "cs_6_6", "BENCH2", $false),
  @("csAtomic64Splat",        "cs_6_6", "BENCH2", $false),
  @("csAtomic64PrepIndirect", "cs_6_6", "BENCH2", $false),
  @("csAtomic64SplatLarge",   "cs_6_6", "BENCH2", $false),
  @("csAtomic64Resolve",      "cs_6_6", "BENCH2", $false),
  @("csTileClear",            "cs_6_6", "BENCH2", $false),
  @("csTileProject",          "cs_6_6", "BENCH2", $false),
  @("csTileScanBlock",        "cs_6_6", "BENCH2", $false),
  @("csTileScanTop",          "cs_6_6", "BENCH2", $false),
  @("csTileScanAdd",          "cs_6_6", "BENCH2", $false),
  @("csTileBin",              "cs_6_6", "BENCH2", $false),
  @("csTileResolve",          "cs_6_6", "BENCH2", $false),
  @("vsTriShadow3",           "vs_6_5", "BENCH3", $false),
  @("psTriShadow3",           "ps_6_5", "BENCH3", $false),
  @("vsHwTriDirect",          "vs_6_5", "BENCH3", $false),
  @("psHwTriDirect",          "ps_6_5", "BENCH3", $false),
  @("psHwTriDirectOpaque",    "ps_6_5", "BENCH3", $false),
  @("vsSkyDirect",            "vs_6_5", "BENCH3", $false),
  @("psSkyDirect",            "ps_6_5", "BENCH3", $false),
  @("vsPktShadow3",           "vs_6_5", "BENCH3", $false),
  @("psPktShadow3",           "ps_6_5", "BENCH3", $false),
  @("csWaveClear",            "cs_6_6", "BENCH3", $false),
  @("csWaveScanBlock",        "cs_6_6", "BENCH3", $false),
  @("csWaveScanTop",          "cs_6_6", "BENCH3", $false),
  @("csWaveScanAdd",          "cs_6_6", "BENCH3", $false),
  @("csWaveBin",              "cs_6_6", "BENCH3", $false),
  @("csTileProjectDirect",    "cs_6_6", "BENCH3", $false),
  @("csTileBinDirect",        "cs_6_6", "BENCH3", $false),
  @("csTileResolveDirect",    "cs_6_6", "BENCH3", $false),
  @("csWaveProject",          "cs_6_6", "BENCH3", $true),
  @("csWaveResolve",          "cs_6_6", "BENCH3", $true)
)

foreach ($s in $shaders) {
  $entry = $s[0]; $target = $s[1]; $def = $s[2]; $fp16 = $s[3]
  $extra = @()
  if ($fp16) { $extra += @("-enable-16bit-types", "-D", "WAVE_FP16") }
  & $dxc -T $target -E $entry -D $def @extra -O3 -WX $hlsl -Fo (Join-Path $dxilDir "$entry.dxil")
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
$pktBin = Join-Path $benchDir "sponza_default_packets.bin"
$brRef  = Join-Path $benchDir "browser_ref\browser_ref.json"
if (-not (Test-Path $pktBin) -or -not (Test-Path $brRef)) {
  Write-Host "  sponza_default_packets.bin or browser_ref missing; exporting from resonant/sponza.html..."
  & node (Join-Path $benchDir "export_browser_ref.mjs")
  if ($LASTEXITCODE -ne 0) { throw "export_browser_ref.mjs failed" }
}
if ($DebugLayer) {
  & $exePath --debug
} else {
  & $exePath
}
if ($LASTEXITCODE -ne 0) { throw "dxr_bench.exe exited with code $LASTEXITCODE" }
