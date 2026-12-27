"""Make a copy of native/dxr_bench that reads 32-byte packets, in native/_pk32/ (git-ignored). The original is not changed.
Then: pwsh native/_pk32/build_and_run.ps1   (compare its RESULTS.json with native/dxr_bench/RESULTS.json)"""
import os, re, shutil, subprocess, sys
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); src, dst = os.path.join(root, 'dxr_bench'), os.path.join(root, '_pk32'); os.makedirs(dst, exist_ok=True)
for f in ('sponza_loader.h', 'build_and_run.ps1'): shutil.copy(os.path.join(src, f), dst)
if not os.path.isdir(os.path.join(dst, 'browser_ref')): shutil.copytree(os.path.join(src, 'browser_ref'), os.path.join(dst, 'browser_ref'))
subprocess.check_call([sys.executable, os.path.join(root, 'packet_format', 'pack.py'), os.path.join(src, 'sponza_default_packets.bin'), os.path.join(dst, 'sponza_default_packets.bin'), 'b30'])
def sub(t, a, b, n=1):
    assert t.count(a) == n, (a, t.count(a)); return t.replace(a, b)
s = open(os.path.join(src, 'shaders.hlsl'), encoding='utf-8').read()
s = sub(s, 'StructuredBuffer<WavePacketRaw> gWavePkts : register(t0);', open(os.path.join(root, 'packet_format', 'decode.hlsli')).read())
s = sub(s, 'StructuredBuffer<WavePktUv>     gWaveUv : register(t1);', ''); s = sub(s, 'gWavePkts[iid]', 'loadPkt(iid)'); s = sub(s, 'gWavePkts[gid]', 'loadPkt(gid)'); s = sub(s, 'gWavePkts[bestGid]', 'loadPkt(bestGid)'); s = sub(s, 'gWaveUv[s2.bestSrc]', 'loadUv(s2.bestSrc)')
open(os.path.join(dst, 'shaders.hlsl'), 'w', encoding='utf-8', newline='\n').write(s)
m = open(os.path.join(src, 'main.cpp'), encoding='utf-8').read()
m = sub(m, 'auto wavePktBuf = dx.uploadBufferData(waveSet.pkts.data(), waveSet.pkts.size() * sizeof(WavePacketRaw),', 'auto packed32 = readBinaryFile(waveBinPath + ".packed"); auto wavePktBuf = dx.uploadBufferData(packed32.data(), packed32.size(),')
m = sub(m, 'wavePktBuf.Get(), nWavePkts, sizeof(WavePacketRaw)', 'wavePktBuf.Get(), (UINT)(packed32.size() / 32), 32')
open(os.path.join(dst, 'main.cpp'), 'w', encoding='utf-8', newline='\n').write(m)
