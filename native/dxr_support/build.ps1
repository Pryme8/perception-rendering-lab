# Builds dxr_support.exe (choreographed motion) and dxr_moving.exe (physics and a moving camera). PowerShell 7. Needs Visual Studio 2022 and the Windows SDK. Then run: .\dxr_support.exe [4096 16384 65536] [--debug]
$ErrorActionPreference = "Stop"; $d = $PSScriptRoot
$dxc = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.22000.0\x64\dxc.exe"
$vc = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
New-Item -ItemType Directory -Force -Path "$d\dxil" | Out-Null
$s = @(@("csAnimate","csAnimate"), @("csBoxes","csBoxes"), @("csInstances","csInstances"), @("csVerts","csVerts"), @("csRays","csRays"),
  @("csTrace","tSupBox","TRACE"), @("csTrace","tSupInst","TRACE","INST"), @("csTrace","tTriBig","TRACE","TRI"), @("csTrace","tTriInst","TRACE","TRI","INST"),
  @("csVerts","csVertsLod","LOD"), @("csTrace","tTriLod","TRACE","TRI","LOD"),
  @("csVerts","csVertsChunk","LOD","CHUNK"), @("csTrace","tTriChunk","TRACE","TRI","CHUNK"), @("csRays","csRaysFloor","FLOOR"))
$p = @("csBegin","csPrep","csCount","csScanA","csScanB","csScanC","csFill","csClear","csBroad","csInd","csGjk","csEpa","csSolve","csApply","csMove","csCacheClear","csNarrow")
$jobs = @(foreach ($x in $s) { ,@("shaders.hlsl", $x[0], $x[1], $(if ($x.Count -gt 2) { $x[2..($x.Count-1)] } else { @() })) }) + @(foreach ($e in $p) { ,@("physics.hlsl", $e, "p_$e", @()) }) +
  @(,@("physics.hlsl", "csGjk", "p_csGjkSlow", @("SLOW"))) + @(,@("physics.hlsl", "csEpa", "p_csEpaSlow", @("SLOW")))
$jobs | ForEach-Object -ThrottleLimit 8 -Parallel {
  $defs = @(); foreach ($q in $_[3]) { $defs += @("-D", $q) }
  & $using:dxc -T $(if ($_[0] -eq "physics.hlsl") { "cs_6_6" } else { "cs_6_5" }) -E $_[1] @defs -O3 -WX "$using:d\$($_[0])" -Fo "$using:d\dxil\$($_[2]).dxil"; if ($LASTEXITCODE -ne 0) { throw "dxc failed on $($_[2])" } }
foreach ($c in @(@("main","dxr_support"), @("moving","dxr_moving"), @("physbench","dxr_phys"))) { if (Test-Path "$d\$($c[0]).cpp") {
cmd /c "call `"$vc`" >nul 2>nul && cl.exe /nologo /O2 /EHsc /std:c++17 /W3 /Fo`"$d\$($c[0]).obj`" /Fe`"$d\$($c[1]).exe`" `"$d\$($c[0]).cpp`" /link d3d12.lib dxgi.lib dxguid.lib"
if ($LASTEXITCODE -ne 0) { throw "cl failed" } } }
