//! Ceiling test for convolution on the Metal GPU, outside the translator: hand-written Metal kernels for
//! one 3x3 (or 1x1) layer in several memory layouts. `cargo run --release --example convbench [C K HW KS]`
use metal::*;
use std::time::Instant;

const SRC: &str = r#"
#include <metal_stdlib>
using namespace metal;
#define P (OH * OW)
static inline float silu(float a) { return a / (1.0f + exp(-a)); }
static inline float4 silu4(float4 a) { return a / (1.0f + exp(-a)); }

kernel void fill(device float* b [[buffer(0)]], constant uint& n [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.x; if (i >= n) return;
    uint h = i * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    b[i] = (float)(h & 0xffffu) / 65536.0f * 0.2f - 0.1f;
}
kernel void fillh(device half* b [[buffer(0)]], constant uint& n [[buffer(1)]], uint3 g [[thread_position_in_grid]]) {
    uint i = g.x; if (i >= n) return;
    uint h = i * 2654435761u; h ^= h >> 15; h *= 2246822519u; h ^= h >> 13;
    b[i] = (half)((float)(h & 0xffffu) / 65536.0f * 0.2f - 0.1f);
}

// V0: the algorithm of the translated kernel in native Metal: NCHW, scalar loads, 4 output channels per thread
kernel void v0(device const float* x [[buffer(0)]], device const float* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= (K / 4) * P) return;
    int ox = idx % OW, oy = (idx / OW) % OH, k0 = (idx / P) * 4;
    const int J = C * KS * KS;
    float a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (int c = 0; c < C; c++) for (int ky = 0; ky < KS; ky++) {
        int iy = oy - PAD + ky; if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < KS; kx++) {
            int ix = ox - PAD + kx; if (ix < 0 || ix >= W) continue;
            float v = x[c * H * W + iy * W + ix];
            int j = (c * KS + ky) * KS + kx;
            a0 += v * w[k0 * J + j]; a1 += v * w[(k0 + 1) * J + j]; a2 += v * w[(k0 + 2) * J + j]; a3 += v * w[(k0 + 3) * J + j];
        }
    }
    y[k0 * P + oy * OW + ox] = silu(a0); y[(k0 + 1) * P + oy * OW + ox] = silu(a1);
    y[(k0 + 2) * P + oy * OW + ox] = silu(a2); y[(k0 + 3) * P + oy * OW + ox] = silu(a3);
}

// Packed layout: x[(iy*W+ix)*C4 + c4] is a float4 of 4 channels; w[(((k4*KS+ky)*KS+kx)*C4 + c4)*4 + i] is the
// float4 of the 4 output channels of group k4 for input channel 4*c4+i; y[(oy*OW+ox)*K4 + k4].
#define C4 (C / 4)
#define K4 (K / 4)
#define TAP(acc, xv, wp) { float4 t = xv; acc += wp[0] * t.x + wp[1] * t.y + wp[2] * t.z + wp[3] * t.w; }

// V1: packed, one pixel and 4 output channels per thread, threads ordered pixel-major
kernel void v1(device const float4* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float4* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * P) return;
    int k4 = idx % K4, p = idx / K4, ox = p % OW, oy = p / OW;
    float4 a = 0;
    for (int ky = 0; ky < KS; ky++) {
        int iy = oy - PAD + ky; if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < KS; kx++) {
            int ix = ox - PAD + kx; if (ix < 0 || ix >= W) continue;
            device const float4* xp = x + (iy * W + ix) * C4;
            device const float4* wp = w + ((k4 * KS + ky) * KS + kx) * C4 * 4;
            for (int c = 0; c < C4; c++) TAP(a, xp[c], (wp + 4 * c))
        }
    }
    y[p * K4 + k4] = silu4(a);
}

// V2: packed, 2 pixels (along x) and 4 output channels per thread
kernel void v2(device const float4* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float4* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * (P / 2)) return;
    int k4 = idx % K4, p = idx / K4, ox = (p % (OW / 2)) * 2, oy = p / (OW / 2);
    float4 a = 0, b = 0;
    for (int ky = 0; ky < KS; ky++) {
        int iy = oy - PAD + ky; if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < KS; kx++) {
            int ix = ox - PAD + kx;
            float ma = (ix >= 0 && ix < W) ? 1.0f : 0.0f, mb = (ix + 1 < W) ? 1.0f : 0.0f;
            device const float4* xa = x + (iy * W + clamp(ix, 0, W - 1)) * C4;
            device const float4* xb = x + (iy * W + clamp(ix + 1, 0, W - 1)) * C4;
            device const float4* wp = w + ((k4 * KS + ky) * KS + kx) * C4 * 4;
            for (int c = 0; c < C4; c++) {
                float4 w0 = wp[4 * c], w1 = wp[4 * c + 1], w2 = wp[4 * c + 2], w3 = wp[4 * c + 3];
                float4 s = xa[c] * ma, t = xb[c] * mb;
                a += w0 * s.x + w1 * s.y + w2 * s.z + w3 * s.w;
                b += w0 * t.x + w1 * t.y + w2 * t.z + w3 * t.w;
            }
        }
    }
    int q = oy * OW + ox;
    y[q * K4 + k4] = silu4(a); y[(q + 1) * K4 + k4] = silu4(b);
}

// V3: packed, 4 pixels (2 x 2) and 4 output channels per thread
#define V3BODY(XT, WT, YT) \
    uint idx = g.x; if (idx >= K4 * (P / 4)) return; \
    int k4 = idx % K4, p = idx / K4, ox = (p % (OW / 2)) * 2, oy = (p / (OW / 2)) * 2; \
    float4 a = 0, b = 0, cc = 0, d = 0; \
    for (int ky = 0; ky < KS; ky++) { \
        int iy = oy - PAD + ky; \
        float my0 = (iy >= 0 && iy < H) ? 1.0f : 0.0f, my1 = (iy + 1 < H) ? 1.0f : 0.0f; \
        int r0 = clamp(iy, 0, H - 1) * W, r1 = clamp(iy + 1, 0, H - 1) * W; \
        for (int kx = 0; kx < KS; kx++) { \
            int ix = ox - PAD + kx; \
            float mx0 = (ix >= 0 && ix < W) ? 1.0f : 0.0f, mx1 = (ix + 1 < W) ? 1.0f : 0.0f; \
            int c0 = clamp(ix, 0, W - 1), c1 = clamp(ix + 1, 0, W - 1); \
            device const XT* xa = x + (r0 + c0) * C4; device const XT* xb = x + (r0 + c1) * C4; \
            device const XT* xc = x + (r1 + c0) * C4; device const XT* xd = x + (r1 + c1) * C4; \
            device const WT* wp = w + ((k4 * KS + ky) * KS + kx) * C4 * 4; \
            float fa = my0 * mx0, fb = my0 * mx1, fc = my1 * mx0, fd = my1 * mx1; \
            for (int c = 0; c < C4; c++) { \
                float4 w0 = float4(wp[4 * c]), w1 = float4(wp[4 * c + 1]), w2 = float4(wp[4 * c + 2]), w3 = float4(wp[4 * c + 3]); \
                float4 s = float4(xa[c]) * fa, t = float4(xb[c]) * fb, u = float4(xc[c]) * fc, v = float4(xd[c]) * fd; \
                a += w0 * s.x + w1 * s.y + w2 * s.z + w3 * s.w; \
                b += w0 * t.x + w1 * t.y + w2 * t.z + w3 * t.w; \
                cc += w0 * u.x + w1 * u.y + w2 * u.z + w3 * u.w; \
                d += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w; \
            } \
        } \
    } \
    int q = oy * OW + ox; \
    y[q * K4 + k4] = YT(silu4(a)); y[(q + 1) * K4 + k4] = YT(silu4(b)); \
    y[(q + OW) * K4 + k4] = YT(silu4(cc)); y[(q + OW + 1) * K4 + k4] = YT(silu4(d));

kernel void v3(device const float4* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float4* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) { V3BODY(float4, float4, float4) }
// V4: as V3 with activations and weights stored in half precision, arithmetic in single precision
kernel void v4(device const half4* x [[buffer(0)]], device const half4* w [[buffer(1)]], device half4* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) { V3BODY(half4, half4, half4) }

// V5: packed, 4 pixels and 8 output channels per thread
kernel void v5(device const float4* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float4* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= (K4 / 2) * (P / 4)) return;
    int k4 = (idx % (K4 / 2)) * 2, p = idx / (K4 / 2), ox = (p % (OW / 2)) * 2, oy = (p / (OW / 2)) * 2;
    float4 a = 0, b = 0, cc = 0, d = 0, a2 = 0, b2 = 0, c2 = 0, d2 = 0;
    for (int ky = 0; ky < KS; ky++) {
        int iy = oy - PAD + ky;
        float my0 = (iy >= 0 && iy < H) ? 1.0f : 0.0f, my1 = (iy + 1 < H) ? 1.0f : 0.0f;
        int r0 = clamp(iy, 0, H - 1) * W, r1 = clamp(iy + 1, 0, H - 1) * W;
        for (int kx = 0; kx < KS; kx++) {
            int ix = ox - PAD + kx;
            float mx0 = (ix >= 0 && ix < W) ? 1.0f : 0.0f, mx1 = (ix + 1 < W) ? 1.0f : 0.0f;
            int c0 = clamp(ix, 0, W - 1), c1 = clamp(ix + 1, 0, W - 1);
            device const float4* xa = x + (r0 + c0) * C4; device const float4* xb = x + (r0 + c1) * C4;
            device const float4* xc = x + (r1 + c0) * C4; device const float4* xd = x + (r1 + c1) * C4;
            device const float4* wp = w + ((k4 * KS + ky) * KS + kx) * C4 * 4;
            device const float4* wq = w + (((k4 + 1) * KS + ky) * KS + kx) * C4 * 4;
            float fa = my0 * mx0, fb = my0 * mx1, fc = my1 * mx0, fd = my1 * mx1;
            for (int c = 0; c < C4; c++) {
                float4 s = xa[c] * fa, t = xb[c] * fb, u = xc[c] * fc, v = xd[c] * fd;
                float4 w0 = wp[4 * c], w1 = wp[4 * c + 1], w2 = wp[4 * c + 2], w3 = wp[4 * c + 3];
                a += w0 * s.x + w1 * s.y + w2 * s.z + w3 * s.w;
                b += w0 * t.x + w1 * t.y + w2 * t.z + w3 * t.w;
                cc += w0 * u.x + w1 * u.y + w2 * u.z + w3 * u.w;
                d += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w;
                w0 = wq[4 * c]; w1 = wq[4 * c + 1]; w2 = wq[4 * c + 2]; w3 = wq[4 * c + 3];
                a2 += w0 * s.x + w1 * s.y + w2 * s.z + w3 * s.w;
                b2 += w0 * t.x + w1 * t.y + w2 * t.z + w3 * t.w;
                c2 += w0 * u.x + w1 * u.y + w2 * u.z + w3 * u.w;
                d2 += w0 * v.x + w1 * v.y + w2 * v.z + w3 * v.w;
            }
        }
    }
    int q = oy * OW + ox;
    y[q * K4 + k4] = silu4(a); y[(q + 1) * K4 + k4] = silu4(b); y[(q + OW) * K4 + k4] = silu4(cc); y[(q + OW + 1) * K4 + k4] = silu4(d);
    y[q * K4 + k4 + 1] = silu4(a2); y[(q + 1) * K4 + k4 + 1] = silu4(b2); y[(q + OW) * K4 + k4 + 1] = silu4(c2); y[(q + OW + 1) * K4 + k4 + 1] = silu4(d2);
}
// Row-vector tiling on NCHW with a zero border (no bounds tests). xp is (C, H+2*PAD, W+2*PAD); wr[((k4*C + c)*KS + ky)*KS + kx]
// is the float4 of the 4 output channels of group k4. Threads are ordered channel-major, so a wave shares its weights and
// reads consecutive input addresses. One thread: 4 pixels in a row x 4 output channels, 16 accumulators.
#define WP (W + 2 * PAD)
#define HP (H + 2 * PAD)
#define LD4(p) float4(*(device const packed_float4*)(p))
kernel void v6(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * (P / 4)) return;
    int q = idx % (P / 4), k4 = idx / (P / 4), ox = (q % (OW / 4)) * 4, oy = q / (OW / 4);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) for (int kx = 0; kx < KS; kx++) {
            float4 xv = LD4(xc + ky * WP + kx);
            float4 wv = wp[(c * KS + ky) * KS + kx];
            a0 += wv * xv.x; a1 += wv * xv.y; a2 += wv * xv.z; a3 += wv * xv.w;
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
    }
}
kernel void v6a(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * (P / 4)) return;
    int q = idx % (P / 4), k4 = idx / (P / 4), ox = (q % (OW / 4)) * 4, oy = q / (OW / 4);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) for (int kx = 0; kx < KS; kx++) {
            float4 xv = float4(c, ky, kx, 1) * 0.01f;
            float4 wv = wp[(c * KS + ky) * KS + kx];
            a0 += wv * xv.x; a1 += wv * xv.y; a2 += wv * xv.z; a3 += wv * xv.w;
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
    }
}
kernel void v6b(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * (P / 4)) return;
    int q = idx % (P / 4), k4 = idx / (P / 4), ox = (q % (OW / 4)) * 4, oy = q / (OW / 4);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) for (int kx = 0; kx < KS; kx++) {
            float4 xv = LD4(xc + ky * WP + kx);
            float4 wv = float4(c, ky, kx, 1) * 0.01f;
            a0 += wv * xv.x; a1 += wv * xv.y; a2 += wv * xv.z; a3 += wv * xv.w;
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
    }
}
kernel void v6c(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * (P / 4)) return;
    int q = idx % (P / 4), k4 = idx / (P / 4), ox = (q % (OW / 4)) * 4, oy = q / (OW / 4);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) {
            float4 r0 = LD4(xc + ky * WP), r1 = LD4(xc + ky * WP + 4);
            float r[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            for (int kx = 0; kx < KS; kx++) {
                float4 wv = wp[(c * KS + ky) * KS + kx];
                a0 = fma(wv, float4(r[kx]), a0); a1 = fma(wv, float4(r[kx + 1]), a1); a2 = fma(wv, float4(r[kx + 2]), a2); a3 = fma(wv, float4(r[kx + 3]), a3);
            }
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
    }
}
// V7: as V6 with 8 output channels per thread
kernel void v7(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= (K4 / 2) * (P / 4)) return;
    int q = idx % (P / 4), k4 = (idx / (P / 4)) * 2, ox = (q % (OW / 4)) * 4, oy = q / (OW / 4);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    device const float4* wq = wp + C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) for (int kx = 0; kx < KS; kx++) {
            float4 xv = LD4(xc + ky * WP + kx);
            float4 wv = wp[(c * KS + ky) * KS + kx], wu = wq[(c * KS + ky) * KS + kx];
            a0 += wv * xv.x; a1 += wv * xv.y; a2 += wv * xv.z; a3 += wv * xv.w;
            b0 += wu * xv.x; b1 += wu * xv.y; b2 += wu * xv.z; b3 += wu * xv.w;
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3); b0 = silu4(b0); b1 = silu4(b1); b2 = silu4(b2); b3 = silu4(b3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
        *(device packed_float4*)(yp + 4 * HP * WP) = float4(b0[j], b1[j], b2[j], b3[j]);
    }
}
// V8: as V6 with 8 pixels in a row per thread
kernel void v8(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= K4 * (P / 8)) return;
    int q = idx % (P / 8), k4 = idx / (P / 8), ox = (q % (OW / 8)) * 8, oy = q / (OW / 8);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) for (int kx = 0; kx < KS; kx++) {
            float4 xv = LD4(xc + ky * WP + kx), xu = LD4(xc + ky * WP + kx + 4);
            float4 wv = wp[(c * KS + ky) * KS + kx];
            a0 += wv * xv.x; a1 += wv * xv.y; a2 += wv * xv.z; a3 += wv * xv.w;
            b0 += wv * xu.x; b1 += wv * xu.y; b2 += wv * xu.z; b3 += wv * xu.w;
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3); b0 = silu4(b0); b1 = silu4(b1); b2 = silu4(b2); b3 = silu4(b3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
        *(device packed_float4*)(yp + 4) = float4(b0[j], b1[j], b2[j], b3[j]);
    }
}
// arithmetic ceiling: 16 fused multiply-adds per iteration on registers only, no loads in the loop
kernel void peak(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x;
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    float4 wv = w[idx & 255u], xv = LD4(x + (idx & 1023u));
    for (int i = 0; i < 2048; i++) {
        a0 = fma(wv, float4(xv.x), a0); a1 = fma(wv, float4(xv.y), a1); a2 = fma(wv, float4(xv.z), a2); a3 = fma(wv, float4(xv.w), a3);
        xv = xv.yzwx;
    }
    y[idx] = a0.x + a1.y + a2.z + a3.w;
}
// V9: row tile 4 px x 8 output channels, one row load per (c, ky), explicit fma
kernel void v9(device const float* x [[buffer(0)]], device const float4* w [[buffer(1)]], device float* y [[buffer(2)]], uint3 g [[thread_position_in_grid]]) {
    uint idx = g.x; if (idx >= (K4 / 2) * (P / 4)) return;
    int q = idx % (P / 4), k4 = (idx / (P / 4)) * 2, ox = (q % (OW / 4)) * 4, oy = q / (OW / 4);
    float4 a0 = 0, a1 = 0, a2 = 0, a3 = 0, b0 = 0, b1 = 0, b2 = 0, b3 = 0;
    device const float4* wp = w + k4 * C * KS * KS;
    device const float4* wq = wp + C * KS * KS;
    for (int c = 0; c < C; c++) {
        device const float* xc = x + (c * HP + oy) * WP + ox;
        for (int ky = 0; ky < KS; ky++) {
            float4 r0 = LD4(xc + ky * WP), r1 = LD4(xc + ky * WP + 4);
            float r[8] = {r0.x, r0.y, r0.z, r0.w, r1.x, r1.y, r1.z, r1.w};
            for (int kx = 0; kx < KS; kx++) {
                float4 wv = wp[(c * KS + ky) * KS + kx], wu = wq[(c * KS + ky) * KS + kx];
                a0 = fma(wv, float4(r[kx]), a0); a1 = fma(wv, float4(r[kx + 1]), a1); a2 = fma(wv, float4(r[kx + 2]), a2); a3 = fma(wv, float4(r[kx + 3]), a3);
                b0 = fma(wu, float4(r[kx]), b0); b1 = fma(wu, float4(r[kx + 1]), b1); b2 = fma(wu, float4(r[kx + 2]), b2); b3 = fma(wu, float4(r[kx + 3]), b3);
            }
        }
    }
    a0 = silu4(a0); a1 = silu4(a1); a2 = silu4(a2); a3 = silu4(a3); b0 = silu4(b0); b1 = silu4(b1); b2 = silu4(b2); b3 = silu4(b3);
    for (int j = 0; j < 4; j++) {
        device float* yp = y + ((k4 * 4 + j) * HP + oy + PAD) * WP + ox + PAD;
        *(device packed_float4*)yp = float4(a0[j], a1[j], a2[j], a3[j]);
        *(device packed_float4*)(yp + 4 * HP * WP) = float4(b0[j], b1[j], b2[j], b3[j]);
    }
}
"#;

fn main() {
    let a: Vec<usize> = std::env::args().skip(1).map(|s| s.parse().unwrap()).collect();
    let (c, k, hw, ks) = (*a.get(0).unwrap_or(&80), *a.get(1).unwrap_or(&80), *a.get(2).unwrap_or(&80), *a.get(3).unwrap_or(&3));
    let fast = std::env::var("FAST").is_ok();
    let dev = telluda::rt::devices().into_iter().next().expect("device");
    let defs = format!("#define C {c}\n#define K {k}\n#define H {hw}\n#define W {hw}\n#define OH {hw}\n#define OW {hw}\n#define KS {ks}\n#define PAD {}\n", ks / 2);
    let opts = CompileOptions::new();
    opts.set_fast_math_enabled(fast);
    opts.set_language_version(MTLLanguageVersion::V3_0);
    let lib = dev.new_library_with_source(&format!("{defs}{SRC}"), &opts).expect("compile");
    let pso = |n: &str| dev.new_compute_pipeline_state_with_function(&lib.get_function(n, None).unwrap()).expect(n);
    let q = dev.new_command_queue();
    let pd = hw + 2 * (ks / 2);
    let (nx, nw, ny) = (c * pd * pd, k * c * ks * ks, k * pd * pd);
    let mk = |n: usize| dev.new_buffer((n * 4) as u64, MTLResourceOptions::StorageModePrivate);
    let (x, w, y) = (mk(nx), mk(nw), mk(ny));
    let run = |name: &str, bufs: &[&Buffer], threads: usize, reps: usize| -> f64 {
        let p = pso(name);
        let mut best = f64::MAX;
        for _ in 0..5 {
            let cb = q.new_command_buffer();
            let e = cb.new_compute_command_encoder();
            e.set_compute_pipeline_state(&p);
            for (i, b) in bufs.iter().enumerate() { e.set_buffer(i as u64, Some(b), 0); }
            let t = Instant::now();
            for _ in 0..reps { e.dispatch_thread_groups(MTLSize { width: ((threads + 255) / 256) as u64, height: 1, depth: 1 }, MTLSize { width: 256, height: 1, depth: 1 }); }
            e.end_encoding(); cb.commit(); cb.wait_until_completed();
            best = best.min(t.elapsed().as_secs_f64() / reps as f64);
        }
        best
    };
    let fill = |name: &str, b: &Buffer, n: usize| {
        let cnt = dev.new_buffer_with_data(&(n as u32) as *const u32 as *const _, 4, MTLResourceOptions::StorageModeShared);
        run(name, &[b, &cnt], n, 1);
    };
    let mac = (k * c * ks * ks * hw * hw) as f64;
    println!("device {}; layer C{c} K{k} {hw}x{hw} k{ks}: {:.1} MMAC; fast math {}", dev.name(), mac / 1e6, fast);
    let p = hw * hw;
    let rep = |label: &str, t: f64| println!("  {label:58} {:7.3} ms  {:6.0} GMAC/s", t * 1e3, mac / t / 1e9);
    fill("fill", &x, nx); fill("fill", &w, nw);
    rep("V0 NCHW scalar, 4 out ch/thread (as translated)", run("v0", &[&x, &w, &y], k / 4 * p, 20));
    rep("V1 packed float4, 1 px x 4 ch", run("v1", &[&x, &w, &y], k / 4 * p, 20));
    rep("V2 packed float4, 2 px x 4 ch", run("v2", &[&x, &w, &y], k / 4 * p / 2, 20));
    rep("V3 packed float4, 4 px x 4 ch", run("v3", &[&x, &w, &y], k / 4 * p / 4, 20));
    if k % 8 == 0 { rep("V5 packed float4, 4 px x 8 ch", run("v5", &[&x, &w, &y], k / 8 * p / 4, 20)); }
    rep("V6 NCHW zero border, row tile 4 px x 4 ch, channel-major", run("v6", &[&x, &w, &y], k / 4 * p / 4, 20));
    rep("V6a = V6 without input loads (probe)", run("v6a", &[&x, &w, &y], k / 4 * p / 4, 20));
    rep("V6b = V6 without weight loads (probe)", run("v6b", &[&x, &w, &y], k / 4 * p / 4, 20));
    rep("V6c = V6, one row load per (c, ky), explicit fma", run("v6c", &[&x, &w, &y], k / 4 * p / 4, 20));
    if k % 8 == 0 { rep("V9 = V6c with 8 output channels", run("v9", &[&x, &w, &y], k / 8 * p / 4, 20)); }
    if k % 8 == 0 { rep("V7 as V6, 4 px x 8 ch", run("v7", &[&x, &w, &y], k / 8 * p / 4, 20)); }
    if hw % 8 == 0 { rep("V8 as V6, 8 px x 4 ch", run("v8", &[&x, &w, &y], k / 4 * p / 8, 20)); }
    { let n = 1usize << 18; let tp = run("peak", &[&x, &w, &y], n, 5); println!("  arithmetic ceiling (registers only): {:.0} G fma/s", n as f64 * 2048.0 * 16.0 / tp / 1e9); }
    fill("fillh", &x, nx); fill("fillh", &w, nw);
    rep("V4 packed half4 storage, 4 px x 4 ch", run("v4", &[&x, &w, &y], k / 4 * p / 4, 20));
}
