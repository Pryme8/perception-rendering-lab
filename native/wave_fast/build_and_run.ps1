param(
  [switch]$DebugLayer,
  [switch]$GateOnly
)
$ErrorActionPreference = "Stop"

$dir = Split-Path -Parent $MyInvocation.MyCommand.Path
$dxc = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.22000.0\x64\dxc.exe"
$vcvars = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
$hlsl = Join-Path $dir "shaders.hlsl"
$dxilDir = Join-Path $dir "dxil"
New-Item -ItemType Directory -Force -Path $dxilDir | Out-Null

$shaders = @(
  @("vsTriShadow3",                  "vs_6_5", $false),
  @("psTriShadow3",                  "ps_6_5", $false),
  @("vsHwTriDirect",                 "vs_6_5", $false),
  @("psHwTriDirect",                 "ps_6_5", $false),
  @("psHwTriDirectOpaque",           "ps_6_5", $false),
  @("vsSkyDirect",                   "vs_6_5", $false),
  @("psSkyDirect",                   "ps_6_5", $false),
  @("vsPktShadow3",                  "vs_6_5", $false),
  @("psPktShadow3",                  "ps_6_5", $false),
  @("csWaveClear",                   "cs_6_6", $false),
  @("csWaveScanBlock",               "cs_6_6", $false),
  @("csWaveScanTop",                 "cs_6_6", $false),
  @("csWaveScanAdd",                 "cs_6_6", $false),
  @("csScan1Block",                  "cs_6_6", $false),
  @("csScan1Top",                    "cs_6_6", $false),
  @("csScan1Add",                    "cs_6_6", $false),
  @("csWaveBin",                     "cs_6_6", $false),
  @("csMorton32Bin",                 "cs_6_6", $false),
  @("csWaveProject",                 "cs_6_6", $true),
  @("csWaveResolve",                 "cs_6_6", $true),
  @("csMorton32Project",             "cs_6_6", $true),
  @("csWaveResolveMorton32",         "cs_6_6", $true),
  @("csPreClear",                    "cs_6_6", $true),
  @("csPreSplat",                    "cs_6_6", $true),
  @("csPrePrepIndirect",             "cs_6_6", $true),
  @("csPreSplatLarge",               "cs_6_6", $true),
  @("csTileDepthReduce",             "cs_6_6", $true),
  @("csPlanarClassifyAndTileReduce", "cs_6_6", $true),
  @("csPrepActiveTilesIndirect",     "cs_6_6", $true),
  @("csPreBinCount",                 "cs_6_6", $true),
  @("csPreBinLargeCount",            "cs_6_6", $true),
  @("csPreBinScatter",               "cs_6_6", $true),
  @("csPreBinLargeScatter",          "cs_6_6", $true),
  @("csWaveResolvePrebracket",       "cs_6_6", $true)
)

Write-Host "[1/3] Compiling $($shaders.Count) HLSL shaders (SM 6.5 / SM 6.6 + FP16, -O3 -WX)..."
foreach ($s in $shaders) {
  $entry = $s[0]; $target = $s[1]; $fp16 = $s[2]
  $extra = @()
  if ($fp16) { $extra += @("-enable-16bit-types", "-D", "WAVE_FP16") }
  & $dxc -T $target -E $entry @extra -O3 -WX $hlsl -Fo (Join-Path $dxilDir "$entry.dxil")
  if ($LASTEXITCODE -ne 0) { throw "DXC failed on $entry" }
}
Write-Host "  All $($shaders.Count) HLSL shaders compiled cleanly (0 warnings, 0 errors)."

Write-Host "[2/3] Compiling main.cpp (MSVC cl.exe /O2 /EHsc /std:c++17 /W3 /WX)..."
$exePath = Join-Path $dir "wave_fast.exe"
$objPath = Join-Path $dir "main.obj"
$srcPath = Join-Path $dir "main.cpp"
$cmdLine = "call `"$vcvars`" >nul && cl.exe /nologo /O2 /EHsc /std:c++17 /W3 /WX /Fo`"$objPath`" /Fe`"$exePath`" `"$srcPath`" /link d3d12.lib dxgi.lib dxguid.lib ole32.lib windowscodecs.lib"
cmd /c $cmdLine
if ($LASTEXITCODE -ne 0) { throw "MSVC compilation failed" }
Write-Host "  Built $exePath cleanly (0 warnings, 0 errors)."

Write-Host "[3/3] Running wave_fast.exe..."
$argsList = @()
if ($DebugLayer) { $argsList += "--debug" }
if ($GateOnly)   { $argsList += "--gate-only" }
& $exePath @argsList
if ($LASTEXITCODE -ne 0) { throw "wave_fast.exe exited with code $LASTEXITCODE" }
