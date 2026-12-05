"""Gradient kernels of the convolution (CUDA C), from the kernel study in yolo/: row-tiled input gradient,
register-block weight gradient in column mode, sliced fallbacks. Every kernel assigns its outputs."""
NAMES = ['conv_bwd_xr1', 'conv_bwd_xr3', 'conv_bwd_xr32', 'conv_bwd_wt31', 'conv_bwd_wt32', 'conv_bwd_wt11', 'conv_bwd_wp', 'reduce_s', 'conv_bwd_bp', 'conv_bwd_x4']
SRC = r'''
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)

// input gradient at stride one: 4 pixels of an input row by 4 input channels per thread; the dz row segment is read once
extern "C" __global__ void conv_bwd_xr1(const float* dz, const float* w, float* dx, int N, int C, int H, int W, int K, int OH, int OW, int pad) {
    const int KH = 1, KW = 1, R = KW + 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int NT = (W + 3) / 4, Q = H * NT, C4 = C / 4, P = OH * OW, J = C * KH * KW;
    if (idx >= N * C4 * Q) return;
    int q = idx % Q, c0 = ((idx / Q) % C4) * 4, n = idx / (Q * C4), iy = q / NT, ix = (q % NT) * 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    int ob = ix + pad - KW + 1;
    bool ok[R];
    for (int i = 0; i < R; i++) ok[i] = ob + i >= 0 && ob + i < OW;
    const float* dn = dz + (long long)n * K * P;
    for (int k = 0; k < K; k++) {
        const float* wk = w + ((long long)k * C + c0) * KH * KW;
        for (int ky = 0; ky < KH; ky++) {
            int oy = iy + pad - ky;
            if (oy < 0 || oy >= OH) continue;
            const float* dr = dn + ((long long)k * OH + oy) * OW + ob;
            float r[R];
            for (int i = 0; i < R; i++) { float v = dr[i]; r[i] = ok[i] ? v : 0.0f; }
            for (int kx = 0; kx < KW; kx++)
                for (int j = 0; j < 4; j++) {
                    float ww = wk[j * KH * KW + ky * KW + kx];
                    for (int i = 0; i < 4; i++) acc[i][j] += r[i + KW - 1 - kx] * ww;
                }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) if (ix + i < W) dx[(((long long)n * C + c0 + j) * H + iy) * W + ix + i] = acc[i][j];
}

// input gradient at stride one: 4 pixels of an input row by 4 input channels per thread; the dz row segment is read once
extern "C" __global__ void conv_bwd_xr3(const float* dz, const float* w, float* dx, int N, int C, int H, int W, int K, int OH, int OW, int pad) {
    const int KH = 3, KW = 3, R = KW + 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int NT = (W + 3) / 4, Q = H * NT, C4 = C / 4, P = OH * OW, J = C * KH * KW;
    if (idx >= N * C4 * Q) return;
    int q = idx % Q, c0 = ((idx / Q) % C4) * 4, n = idx / (Q * C4), iy = q / NT, ix = (q % NT) * 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    int ob = ix + pad - KW + 1;
    bool ok[R];
    for (int i = 0; i < R; i++) ok[i] = ob + i >= 0 && ob + i < OW;
    const float* dn = dz + (long long)n * K * P;
    for (int k = 0; k < K; k++) {
        const float* wk = w + ((long long)k * C + c0) * KH * KW;
        for (int ky = 0; ky < KH; ky++) {
            int oy = iy + pad - ky;
            if (oy < 0 || oy >= OH) continue;
            const float* dr = dn + ((long long)k * OH + oy) * OW + ob;
            float r[R];
            for (int i = 0; i < R; i++) { float v = dr[i]; r[i] = ok[i] ? v : 0.0f; }
            for (int kx = 0; kx < KW; kx++)
                for (int j = 0; j < 4; j++) {
                    float ww = wk[j * KH * KW + ky * KW + kx];
                    for (int i = 0; i < 4; i++) acc[i][j] += r[i + KW - 1 - kx] * ww;
                }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) if (ix + i < W) dx[(((long long)n * C + c0 + j) * H + iy) * W + ix + i] = acc[i][j];
}

extern "C" __global__ void conv_bwd_xr32(const float* dz, const float* w, float* dx, int N, int C, int H, int W, int K, int OH, int OW, int pad) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int NT = W / 4, Q = H * NT, C4 = C / 4, P = OH * OW;
    if (idx >= N * C4 * Q) return;
    int q = idx % Q, c0 = ((idx / Q) % C4) * 4, n = idx / (Q * C4), iy = q / NT, ix = (q % NT) * 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = 0.0f;
    int ob = ix / 2;
    bool ok2 = ob + 2 < OW;
    const float* dn = dz + (long long)n * K * P;
    for (int k = 0; k < K; k++) {
        const float* wk = w + ((long long)k * C + c0) * 9;
        for (int ky = 0; ky < 3; ky++) {
            int ty = iy + 1 - ky;
            if (ty < 0 || (ty & 1) != 0) continue;
            int oy = ty / 2;
            if (oy >= OH) continue;
            const float* dr = dn + ((long long)k * OH + oy) * OW + ob;
            float r0 = dr[0], r1 = dr[1], r2 = dr[2];
            r2 = ok2 ? r2 : 0.0f;
            for (int j = 0; j < 4; j++) {
                float w0 = wk[j * 9 + ky * 3], w1 = wk[j * 9 + ky * 3 + 1], w2 = wk[j * 9 + ky * 3 + 2];
                acc[0][j] += r0 * w1;
                acc[1][j] += r1 * w0 + r0 * w2;
                acc[2][j] += r1 * w1;
                acc[3][j] += r2 * w0 + r1 * w2;
            }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) dx[(((long long)n * C + c0 + j) * H + iy) * W + ix + i] = acc[i][j];
}

extern "C" __global__ void conv_bwd_wt31(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                        int pad, int SL) {
    const int S = 1;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K4 = K / 4, RW = N * OH, P = OH * OW;
    if (idx >= K4 * C * (SL < 0 ? -SL : SL)) return;
    // SL > 0: slices of rows, the input channel runs fastest. SL < 0: column mode with -SL = OW slices, a thread owns
    // one output column and the column runs fastest, so the threads of a wave read consecutive addresses
    int col = SL < 0; if (col) SL = -SL;
    int c, sc, k0 = (idx / (C * SL)) * 4;
    if (col) { sc = idx % SL; c = (idx / SL) % C; } else { c = idx % C; sc = (idx / C) % SL; }
    int r0 = col ? 0 : (int)((long long)sc * RW / SL), r1 = col ? RW : (int)((long long)(sc + 1) * RW / SL);
    int ox0 = col ? sc : 0, ox1 = col ? sc + 1 : OW;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0, a20 = 0, a21 = 0, a22 = 0, a23 = 0;
    float b00 = 0, b01 = 0, b02 = 0, b03 = 0, b10 = 0, b11 = 0, b12 = 0, b13 = 0, b20 = 0, b21 = 0, b22 = 0, b23 = 0;
    float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c20 = 0, c21 = 0, c22 = 0, c23 = 0;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        int iy = oy * S - pad;
        bool ya = iy >= 0 && iy < H, yb = iy + 1 >= 0 && iy + 1 < H, yc = iy + 2 >= 0 && iy + 2 < H;
        const float* xb = x + ((long long)n * C + c) * H * W - pad;
        const float* xa = xb + (ya ? iy : 0) * W;
        const float* xm = xb + (yb ? iy + 1 : 0) * W;
        const float* xc = xb + (yc ? iy + 2 : 0) * W;
        const float* d = dz + ((long long)n * K + k0) * P + oy * OW;
        for (int ox = ox0; ox < ox1; ox++) {
            float e0 = d[ox], e1 = d[P + ox], e2 = d[2 * P + ox], e3 = d[3 * P + ox];
            int ix = ox * S;
            bool m0 = ix >= pad && ix < W + pad, m1 = ix + 1 >= pad && ix + 1 < W + pad, m2 = ix + 2 >= pad && ix + 2 < W + pad;
            float u0 = xa[ix], u1 = xa[ix + 1], u2 = xa[ix + 2];
            float v0 = xm[ix], v1 = xm[ix + 1], v2 = xm[ix + 2];
            float w0 = xc[ix], w1 = xc[ix + 1], w2 = xc[ix + 2];
            u0 = (ya && m0) ? u0 : 0.0f; u1 = (ya && m1) ? u1 : 0.0f; u2 = (ya && m2) ? u2 : 0.0f;
            v0 = (yb && m0) ? v0 : 0.0f; v1 = (yb && m1) ? v1 : 0.0f; v2 = (yb && m2) ? v2 : 0.0f;
            w0 = (yc && m0) ? w0 : 0.0f; w1 = (yc && m1) ? w1 : 0.0f; w2 = (yc && m2) ? w2 : 0.0f;
            a00 += u0 * e0; a01 += u0 * e1; a02 += u0 * e2; a03 += u0 * e3;
            a10 += u1 * e0; a11 += u1 * e1; a12 += u1 * e2; a13 += u1 * e3;
            a20 += u2 * e0; a21 += u2 * e1; a22 += u2 * e2; a23 += u2 * e3;
            b00 += v0 * e0; b01 += v0 * e1; b02 += v0 * e2; b03 += v0 * e3;
            b10 += v1 * e0; b11 += v1 * e1; b12 += v1 * e2; b13 += v1 * e3;
            b20 += v2 * e0; b21 += v2 * e1; b22 += v2 * e2; b23 += v2 * e3;
            c00 += w0 * e0; c01 += w0 * e1; c02 += w0 * e2; c03 += w0 * e3;
            c10 += w1 * e0; c11 += w1 * e1; c12 += w1 * e2; c13 += w1 * e3;
            c20 += w2 * e0; c21 += w2 * e1; c22 += w2 * e2; c23 += w2 * e3;
        }
    }
    long long J = (long long)C * 9, o = ((long long)k0 * C + c) * 9;
    float* p0 = part + o * SL + sc; float* p1 = p0 + J * SL; float* p2 = p1 + J * SL; float* p3 = p2 + J * SL;
    p0[0] = a00; p0[SL] = a10; p0[2 * SL] = a20; p0[3 * SL] = b00; p0[4 * SL] = b10; p0[5 * SL] = b20; p0[6 * SL] = c00; p0[7 * SL] = c10; p0[8 * SL] = c20;
    p1[0] = a01; p1[SL] = a11; p1[2 * SL] = a21; p1[3 * SL] = b01; p1[4 * SL] = b11; p1[5 * SL] = b21; p1[6 * SL] = c01; p1[7 * SL] = c11; p1[8 * SL] = c21;
    p2[0] = a02; p2[SL] = a12; p2[2 * SL] = a22; p2[3 * SL] = b02; p2[4 * SL] = b12; p2[5 * SL] = b22; p2[6 * SL] = c02; p2[7 * SL] = c12; p2[8 * SL] = c22;
    p3[0] = a03; p3[SL] = a13; p3[2 * SL] = a23; p3[3 * SL] = b03; p3[4 * SL] = b13; p3[5 * SL] = b23; p3[6 * SL] = c03; p3[7 * SL] = c13; p3[8 * SL] = c23;
}

extern "C" __global__ void conv_bwd_wt32(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                        int pad, int SL) {
    const int S = 2;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K4 = K / 4, RW = N * OH, P = OH * OW;
    if (idx >= K4 * C * (SL < 0 ? -SL : SL)) return;
    // SL > 0: slices of rows, the input channel runs fastest. SL < 0: column mode with -SL = OW slices, a thread owns
    // one output column and the column runs fastest, so the threads of a wave read consecutive addresses
    int col = SL < 0; if (col) SL = -SL;
    int c, sc, k0 = (idx / (C * SL)) * 4;
    if (col) { sc = idx % SL; c = (idx / SL) % C; } else { c = idx % C; sc = (idx / C) % SL; }
    int r0 = col ? 0 : (int)((long long)sc * RW / SL), r1 = col ? RW : (int)((long long)(sc + 1) * RW / SL);
    int ox0 = col ? sc : 0, ox1 = col ? sc + 1 : OW;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0, a20 = 0, a21 = 0, a22 = 0, a23 = 0;
    float b00 = 0, b01 = 0, b02 = 0, b03 = 0, b10 = 0, b11 = 0, b12 = 0, b13 = 0, b20 = 0, b21 = 0, b22 = 0, b23 = 0;
    float c00 = 0, c01 = 0, c02 = 0, c03 = 0, c10 = 0, c11 = 0, c12 = 0, c13 = 0, c20 = 0, c21 = 0, c22 = 0, c23 = 0;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        int iy = oy * S - pad;
        bool ya = iy >= 0 && iy < H, yb = iy + 1 >= 0 && iy + 1 < H, yc = iy + 2 >= 0 && iy + 2 < H;
        const float* xb = x + ((long long)n * C + c) * H * W - pad;
        const float* xa = xb + (ya ? iy : 0) * W;
        const float* xm = xb + (yb ? iy + 1 : 0) * W;
        const float* xc = xb + (yc ? iy + 2 : 0) * W;
        const float* d = dz + ((long long)n * K + k0) * P + oy * OW;
        for (int ox = ox0; ox < ox1; ox++) {
            float e0 = d[ox], e1 = d[P + ox], e2 = d[2 * P + ox], e3 = d[3 * P + ox];
            int ix = ox * S;
            bool m0 = ix >= pad && ix < W + pad, m1 = ix + 1 >= pad && ix + 1 < W + pad, m2 = ix + 2 >= pad && ix + 2 < W + pad;
            float u0 = xa[ix], u1 = xa[ix + 1], u2 = xa[ix + 2];
            float v0 = xm[ix], v1 = xm[ix + 1], v2 = xm[ix + 2];
            float w0 = xc[ix], w1 = xc[ix + 1], w2 = xc[ix + 2];
            u0 = (ya && m0) ? u0 : 0.0f; u1 = (ya && m1) ? u1 : 0.0f; u2 = (ya && m2) ? u2 : 0.0f;
            v0 = (yb && m0) ? v0 : 0.0f; v1 = (yb && m1) ? v1 : 0.0f; v2 = (yb && m2) ? v2 : 0.0f;
            w0 = (yc && m0) ? w0 : 0.0f; w1 = (yc && m1) ? w1 : 0.0f; w2 = (yc && m2) ? w2 : 0.0f;
            a00 += u0 * e0; a01 += u0 * e1; a02 += u0 * e2; a03 += u0 * e3;
            a10 += u1 * e0; a11 += u1 * e1; a12 += u1 * e2; a13 += u1 * e3;
            a20 += u2 * e0; a21 += u2 * e1; a22 += u2 * e2; a23 += u2 * e3;
            b00 += v0 * e0; b01 += v0 * e1; b02 += v0 * e2; b03 += v0 * e3;
            b10 += v1 * e0; b11 += v1 * e1; b12 += v1 * e2; b13 += v1 * e3;
            b20 += v2 * e0; b21 += v2 * e1; b22 += v2 * e2; b23 += v2 * e3;
            c00 += w0 * e0; c01 += w0 * e1; c02 += w0 * e2; c03 += w0 * e3;
            c10 += w1 * e0; c11 += w1 * e1; c12 += w1 * e2; c13 += w1 * e3;
            c20 += w2 * e0; c21 += w2 * e1; c22 += w2 * e2; c23 += w2 * e3;
        }
    }
    long long J = (long long)C * 9, o = ((long long)k0 * C + c) * 9;
    float* p0 = part + o * SL + sc; float* p1 = p0 + J * SL; float* p2 = p1 + J * SL; float* p3 = p2 + J * SL;
    p0[0] = a00; p0[SL] = a10; p0[2 * SL] = a20; p0[3 * SL] = b00; p0[4 * SL] = b10; p0[5 * SL] = b20; p0[6 * SL] = c00; p0[7 * SL] = c10; p0[8 * SL] = c20;
    p1[0] = a01; p1[SL] = a11; p1[2 * SL] = a21; p1[3 * SL] = b01; p1[4 * SL] = b11; p1[5 * SL] = b21; p1[6 * SL] = c01; p1[7 * SL] = c11; p1[8 * SL] = c21;
    p2[0] = a02; p2[SL] = a12; p2[2 * SL] = a22; p2[3 * SL] = b02; p2[4 * SL] = b12; p2[5 * SL] = b22; p2[6 * SL] = c02; p2[7 * SL] = c12; p2[8 * SL] = c22;
    p3[0] = a03; p3[SL] = a13; p3[2 * SL] = a23; p3[3 * SL] = b03; p3[4 * SL] = b13; p3[5 * SL] = b23; p3[6 * SL] = c03; p3[7 * SL] = c13; p3[8 * SL] = c23;
}

extern "C" __global__ void conv_bwd_wt11(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                        int pad, int SL) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K4 = K / 4, C4 = C / 4, RW = N * OH, P = OH * OW, HW = H * W;
    int col = SL < 0; if (col) SL = -SL;
    if (idx >= K4 * C4 * SL) return;
    int c0, sc, k0 = (idx / (C4 * SL)) * 4;
    if (col) { sc = idx % SL; c0 = ((idx / SL) % C4) * 4; } else { c0 = (idx % C4) * 4; sc = (idx / C4) % SL; }
    int r0 = col ? 0 : (int)((long long)sc * RW / SL), r1 = col ? RW : (int)((long long)(sc + 1) * RW / SL);
    int ox0 = col ? sc : 0, ox1 = col ? sc + 1 : OW;
    float a00 = 0, a01 = 0, a02 = 0, a03 = 0, a10 = 0, a11 = 0, a12 = 0, a13 = 0, a20 = 0, a21 = 0, a22 = 0, a23 = 0, a30 = 0, a31 = 0, a32 = 0, a33 = 0;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        const float* xr = x + (((long long)n * C + c0) * H + oy) * W;
        const float* d = dz + ((long long)n * K + k0) * P + oy * OW;
        for (int ox = ox0; ox < ox1; ox++) {
            float e0 = d[ox], e1 = d[P + ox], e2 = d[2 * P + ox], e3 = d[3 * P + ox];
            float v0 = xr[ox], v1 = xr[HW + ox], v2 = xr[2 * HW + ox], v3 = xr[3 * HW + ox];
            a00 += v0 * e0; a01 += v0 * e1; a02 += v0 * e2; a03 += v0 * e3;
            a10 += v1 * e0; a11 += v1 * e1; a12 += v1 * e2; a13 += v1 * e3;
            a20 += v2 * e0; a21 += v2 * e1; a22 += v2 * e2; a23 += v2 * e3;
            a30 += v3 * e0; a31 += v3 * e1; a32 += v3 * e2; a33 += v3 * e3;
        }
    }
    float* p0 = part + ((long long)k0 * C + c0) * SL + sc; float* p1 = p0 + (long long)C * SL; float* p2 = p1 + (long long)C * SL; float* p3 = p2 + (long long)C * SL;
    p0[0] = a00; p0[SL] = a10; p0[2 * SL] = a20; p0[3 * SL] = a30;
    p1[0] = a01; p1[SL] = a11; p1[2 * SL] = a21; p1[3 * SL] = a31;
    p2[0] = a02; p2[SL] = a12; p2[2 * SL] = a22; p2[3 * SL] = a32;
    p3[0] = a03; p3[SL] = a13; p3[2 * SL] = a23; p3[3 * SL] = a33;
}
extern "C" __global__ void conv_bwd_wp(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                       int kh, int kw, int stride, int pad, int S) {
    int idx = IDX;
    int khw = kh * kw, J = C * khw, K4 = (K + 3) / 4, R = N * OH, P = OH * OW;
    if (idx >= K4 * J * S) return;
    // the weight index runs fastest: the threads of a wave share their slice of rows, hence their dz reads, and read
    // neighbouring x values; with WP_OLD_ORDER the slice index runs fastest (the first version, measured slower)
#ifndef WP_OLD_ORDER
    int j = idx % J, sc = (idx / J) % S, k0 = (idx / (S * J)) * 4;
#else
    int sc = idx % S, j = (idx / S) % J, k0 = (idx / (S * J)) * 4;
#endif
    int c = j / khw, r = j - c * khw, ky = r / kw, kx = r - ky * kw;
    int k1 = k0 + 1 < K ? k0 + 1 : k0, k2 = k0 + 2 < K ? k0 + 2 : k0, k3 = k0 + 3 < K ? k0 + 3 : k0;
    int r0 = (int)((long long)sc * R / S), r1 = (int)((long long)(sc + 1) * R / S);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        int iy = oy * stride - pad + ky;
        if (iy < 0 || iy >= H) continue;
        const float* xr = x + (((long long)n * C + c) * H + iy) * W;
        const float* d = dz + (long long)n * K * P + oy * OW;
        const float *d0 = d + (long long)k0 * P, *d1 = d + (long long)k1 * P, *d2 = d + (long long)k2 * P, *d3 = d + (long long)k3 * P;
        for (int ox = 0; ox < OW; ox++) {
            int ix = ox * stride - pad + kx;
            if (ix < 0 || ix >= W) continue;
            float v = xr[ix];
            a0 += v * d0[ox]; a1 += v * d1[ox]; a2 += v * d2[ox]; a3 += v * d3[ox];
        }
    }
    part[((long long)k0 * J + j) * S + sc] = a0;
    if (k0 + 1 < K) part[((long long)(k0 + 1) * J + j) * S + sc] = a1;
    if (k0 + 2 < K) part[((long long)(k0 + 2) * J + j) * S + sc] = a2;
    if (k0 + 3 < K) part[((long long)(k0 + 3) * J + j) * S + sc] = a3;
}

extern "C" __global__ void reduce_s(const float* part, float* out, int n, int S) {
    int i = IDX;
    if (i >= n) return;
    float acc = 0.0f;
    for (int s = 0; s < S; s++) acc += part[(long long)i * S + s];
    out[i] = acc;
}

extern "C" __global__ void conv_bwd_bp(const float* dz, float* part, int N, int K, int OH, int OW, int S) {
    int idx = IDX;
    if (idx >= K * S) return;
    int sc = idx % S, k = idx / S, R = N * OH, P = OH * OW;
    int r0 = (int)((long long)sc * R / S), r1 = (int)((long long)(sc + 1) * R / S);
    float acc = 0.0f;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        const float* d = dz + ((long long)n * K + k) * P + oy * OW;
        for (int ox = 0; ox < OW; ox++) acc += d[ox];
    }
    part[(long long)k * S + sc] = acc;
}

extern "C" __global__ void conv_bwd_x4(const float* dz, const float* w, float* dx, int N, int C, int H, int W, int K, int OH, int OW,
                                       int kh, int kw, int stride, int pad) {
    int idx = IDX;
    int C4 = (C + 3) / 4, HW = H * W;
    if (idx >= N * C4 * HW) return;
    int ix = idx % W, iy = (idx / W) % H, c0 = ((idx / HW) % C4) * 4, n = idx / (HW * C4);
    int P = OH * OW, khw = kh * kw, J = C * khw;
    int c1 = c0 + 1 < C ? c0 + 1 : c0, c2 = c0 + 2 < C ? c0 + 2 : c0, c3 = c0 + 3 < C ? c0 + 3 : c0;
    const float* dn = dz + (long long)n * K * P;
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int ky = 0; ky < kh; ky++) {
        int ty = iy + pad - ky;
        if (ty < 0 || ty % stride != 0) continue;
        int oy = ty / stride;
        if (oy >= OH) continue;
        for (int kx = 0; kx < kw; kx++) {
            int tx = ix + pad - kx;
            if (tx < 0 || tx % stride != 0) continue;
            int ox = tx / stride;
            if (ox >= OW) continue;
            const float* d = dn + oy * OW + ox;
            int t = ky * kw + kx;
            const float *w0 = w + c0 * khw + t, *w1 = w + c1 * khw + t, *w2 = w + c2 * khw + t, *w3 = w + c3 * khw + t;
            for (int k = 0; k < K; k++) {
                float v = d[(long long)k * P];
                long long o = (long long)k * J;
                a0 += v * w0[o]; a1 += v * w1[o]; a2 += v * w2[o]; a3 += v * w3[o];
            }
        }
    }
    float* dxn = dx + (long long)n * C * HW + iy * W + ix;
    dxn[(long long)c0 * HW] = a0;
    if (c0 + 1 < C) dxn[(long long)(c0 + 1) * HW] = a1;
    if (c0 + 2 < C) dxn[(long long)(c0 + 2) * HW] = a2;
    if (c0 + 3 < C) dxn[(long long)(c0 + 3) * HW] = a3;
}

'''
