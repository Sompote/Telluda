import Metal
import Foundation

let src = """
#include <metal_stdlib>
using namespace metal;
kernel void k(device uchar* heap [[buffer(0)]],
              uint3 gid [[thread_position_in_grid]],
              uint3 tid [[thread_position_in_threadgroup]]) {
    ulong i = gid.x;
    // typed access through a byte heap with 64-bit offsets
    ulong pa = 4096ul + i * 4ul;
    ulong pb = 8192ul + i * 8ul;
    float x = *(device float*)(heap + pa);
    // local (thread) memory punning
    uchar depot[16];
    *(thread float*)(depot + 4) = x * 2.0f;
    float y = *(thread float*)(depot + 4);
    ulong a = 0x123456789abcdef0ul + i;
    ulong hi = mulhi(a, 0xfedcba9876543210ul);
    float f = fma(x, y, 1.0f);
    uint pc = 0; ulong acc = 0;
    while (true) { switch (pc) {
        case 0: acc = 0; pc = 1; break;
        case 1: acc += hi ^ (ulong)as_type<uint>(f); pc = (acc & 1ul) ? 2 : 3; break;
        case 2: acc += 1; pc = 3; break;
        default: *(device ulong*)(heap + pb) = acc; return;
    } }
}
"""
for dev in MTLCopyAllDevices() {
    print("device:", dev.name, "lowPower:", dev.isLowPower, "maxBuffer MB:", dev.maxBufferLength >> 20,
          "recommendedMaxWorkingSet MB:", dev.recommendedMaxWorkingSetSize >> 20)
    let opts = MTLCompileOptions()
    opts.fastMathEnabled = false
    do {
        let lib = try dev.makeLibrary(source: src, options: opts)
        let pso = try dev.makeComputePipelineState(function: lib.makeFunction(name: "k")!)
        let n = 1024
        let buf = dev.makeBuffer(length: 1 << 20, options: .storageModeShared)!
        let p = buf.contents()
        for i in 0..<n { p.storeBytes(of: Float(i) * 0.5, toByteOffset: 4096 + 4*i, as: Float.self) }
        let q = dev.makeCommandQueue()!
        let cb = q.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        enc.setComputePipelineState(pso)
        enc.setBuffer(buf, offset: 0, index: 0)
        enc.dispatchThreadgroups(MTLSize(width: n/64, height: 1, depth: 1),
                                 threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        enc.endEncoding(); cb.commit(); cb.waitUntilCompleted()
        var bad = 0
        for i in 0..<n {
            let x = Float(i) * 0.5, y = x * 2
            let f = (x * y + 1).bitPattern   // exact here (small ints/halves)
            let a = 0x123456789abcdef0 as UInt64 &+ UInt64(i)
            let hi = a.multipliedFullWidth(by: 0xfedcba9876543210).high
            var acc = hi ^ UInt64(f)
            if acc & 1 == 1 { acc &+= 1 }
            let got = p.load(fromByteOffset: 8192 + 8*i, as: UInt64.self)
            if got != acc { bad += 1; if bad < 3 { print("  mismatch", i, got, acc) } }
        }
        print("  compile OK, maxThreadsPerGroup:", pso.maxTotalThreadsPerThreadgroup, "mismatches:", bad, "/", n)
    } catch { print("  FAILED:", error) }
}
