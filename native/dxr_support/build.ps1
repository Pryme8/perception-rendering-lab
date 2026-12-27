# Builds dxr_support.exe. Needs Visual Studio 2022 and the Windows SDK. Then run: .\dxr_support.exe [4096 16384 65536] [--debug]
$ErrorActionPreference = "Stop"; $d = $PSScriptRoot
$dxc = "C:\Program Files (x86)\Windows Kits\10\bin\10.0.22000.0\x64\dxc.exe"
$vc = "C:\Program Files\Microsoft Visual Studio\2022\Professional\VC\Auxiliary\Build\vcvars64.bat"
New-Item -ItemType Directory -Force -Path "$d\dxil" | Out-Null
$s = @(@("csAnimate","csAnimate"), @("csBoxes","csBoxes"), @("csInstances","csInstances"), @("csVerts","csVerts"), @("csRays","csRays"),
  @("csTrace","tSupBox","TRACE"), @("csTrace","tSupInst","TRACE","INST"), @("csTrace","tTriBig","TRACE","TRI"), @("csTrace","tTriInst","TRACE","TRI","INST"),
  @("csVerts","csVertsLod","LOD"), @("csTrace","tTriLod","TRACE","TRI","LOD"))
foreach ($x in $s) { $defs = @(); if ($x.Count -gt 2) { foreach ($q in $x[2..($x.Count-1)]) { $defs += @("-D", $q) } }
  & $dxc -T cs_6_5 -E $x[0] @defs -O3 -WX "$d\shaders.hlsl" -Fo "$d\dxil\$($x[1]).dxil"; if ($LASTEXITCODE -ne 0) { throw "dxc failed on $($x[1])" } }
cmd /c "call `"$vc`" >nul 2>nul && cl.exe /nologo /O2 /EHsc /std:c++17 /W3 /Fo`"$d\main.obj`" /Fe`"$d\dxr_support.exe`" `"$d\main.cpp`" /link d3d12.lib dxgi.lib dxguid.lib"
if ($LASTEXITCODE -ne 0) { throw "cl failed" }
