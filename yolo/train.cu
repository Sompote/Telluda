// CUDA C kernels for training YOLOv8 (single precision, NCHW with a batch dimension).
// Forward kernels keep what the backward pass needs; backward kernels add into the gradient of their input.
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)

// convolution, four output channels per thread; writes the pre-activation z and, when act is set, a = SiLU(z)
extern "C" __global__ void conv_fwd(const float* x, const float* w, const float* b, float* z, float* a, int N, int C, int H, int W,
                                    int K, int OH, int OW, int kh, int kw, int stride, int pad, int act) {
    int idx = IDX;
    int P = OH * OW, K4 = (K + 3) / 4;
    if (idx >= N * K4 * P) return;
    int ox = idx % OW, oy = (idx / OW) % OH, k0 = ((idx / P) % K4) * 4, n = idx / (P * K4);
    int khw = kh * kw, J = C * khw;
    int k1 = k0 + 1 < K ? k0 + 1 : k0, k2 = k0 + 2 < K ? k0 + 2 : k0, k3 = k0 + 3 < K ? k0 + 3 : k0;
    const float *w0 = w + (long long)k0 * J, *w1 = w + (long long)k1 * J, *w2 = w + (long long)k2 * J, *w3 = w + (long long)k3 * J;
    float a0 = b[k0], a1 = b[k1], a2 = b[k2], a3 = b[k3];
    const float* xn = x + (long long)n * C * H * W;
    for (int c = 0; c < C; c++) {
        const float* xc = xn + (long long)c * H * W;
        for (int ky = 0; ky < kh; ky++) {
            int iy = oy * stride - pad + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < kw; kx++) {
                int ix = ox * stride - pad + kx;
                if (ix < 0 || ix >= W) continue;
                float v = xc[iy * W + ix];
                int j = c * khw + ky * kw + kx;
                a0 += v * w0[j]; a1 += v * w1[j]; a2 += v * w2[j]; a3 += v * w3[j];
            }
        }
    }
    long long base = (long long)n * K * P + oy * OW + ox;
    float r[4] = {a0, a1, a2, a3};
    for (int t = 0; t < 4 && k0 + t < K; t++) {
        long long o = base + (long long)(k0 + t) * P;
        z[o] = r[t];
        if (act == 1) a[o] = r[t] / (1.0f + expf(-r[t]));
    }
}

// dz = da * d SiLU(z)/dz
extern "C" __global__ void silu_bwd(const float* z, const float* da, float* dz, int n) {
    int i = IDX;
    if (i >= n) return;
    float s = 1.0f / (1.0f + expf(-z[i]));
    dz[i] = da[i] * s * (1.0f + z[i] * (1.0f - s));
}

// gradient with respect to the input: dx[n,c,iy,ix] += sum_k,ky,kx dz[n,k,oy,ox] w[k,c,ky,kx]
extern "C" __global__ void conv_bwd_x(const float* dz, const float* w, float* dx, int N, int C, int H, int W, int K, int OH, int OW,
                                      int kh, int kw, int stride, int pad) {
    int idx = IDX;
    if (idx >= N * C * H * W) return;
    int ix = idx % W, iy = (idx / W) % H, c = (idx / (W * H)) % C, n = idx / (W * H * C);
    int P = OH * OW, khw = kh * kw, J = C * khw;
    const float* dn = dz + (long long)n * K * P;
    float acc = 0.0f;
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
            const float* wj = w + c * khw + ky * kw + kx;
            for (int k = 0; k < K; k++) acc += d[(long long)k * P] * wj[(long long)k * J];
        }
    }
    dx[idx] += acc;
}

// gradient with respect to the weights: dw[k,c,ky,kx] = sum_n,oy,ox dz[n,k,oy,ox] x[n,c,iy,ix]
extern "C" __global__ void conv_bwd_w(const float* x, const float* dz, float* dw, int N, int C, int H, int W, int K, int OH, int OW,
                                      int kh, int kw, int stride, int pad) {
    int idx = IDX;
    if (idx >= K * C * kh * kw) return;
    int kx = idx % kw, ky = (idx / kw) % kh, c = (idx / (kw * kh)) % C, k = idx / (kw * kh * C);
    int P = OH * OW;
    float acc = 0.0f;
    for (int n = 0; n < N; n++) {
        const float* d = dz + ((long long)n * K + k) * P;
        const float* xc = x + ((long long)n * C + c) * H * W;
        for (int oy = 0; oy < OH; oy++) {
            int iy = oy * stride - pad + ky;
            if (iy < 0 || iy >= H) continue;
            for (int ox = 0; ox < OW; ox++) {
                int ix = ox * stride - pad + kx;
                if (ix < 0 || ix >= W) continue;
                acc += d[oy * OW + ox] * xc[iy * W + ix];
            }
        }
    }
    dw[idx] = acc;
}

// gradient with respect to the bias: db[k] = sum_n,p dz[n,k,p]
extern "C" __global__ void conv_bwd_b(const float* dz, float* db, int N, int K, int P) {
    int k = IDX;
    if (k >= K) return;
    float acc = 0.0f;
    for (int n = 0; n < N; n++) { const float* d = dz + ((long long)n * K + k) * P; for (int p = 0; p < P; p++) acc += d[p]; }
    db[k] = acc;
}

extern "C" __global__ void add_fwd(const float* a, const float* b, float* y, int n) { int i = IDX; if (i < n) y[i] = a[i] + b[i]; }
extern "C" __global__ void acc_add(float* dst, const float* src, int n) { int i = IDX; if (i < n) dst[i] += src[i]; }
extern "C" __global__ void zero(float* x, int n) { int i = IDX; if (i < n) x[i] = 0.0f; }

// copies along one axis (see kernels.cu); the *_acc forms add, for the backward pass of concat and split
extern "C" __global__ void scatter_axis(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX; if (i >= outer * si) return;
    dst[(i / si) * di + off + i % si] = src[i];
}
extern "C" __global__ void gather_axis(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX; if (i >= outer * di) return;
    dst[i] = src[(i / di) * si + off + i % di];
}
extern "C" __global__ void scatter_acc(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX; if (i >= outer * si) return;
    dst[(i / si) * di + off + i % si] += src[i];
}
extern "C" __global__ void gather_acc(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX; if (i >= outer * di) return;
    dst[i] += src[(i / di) * si + off + i % di];
}

// max pooling k x k, stride 1, and its gradient (an input receives the gradient of every window whose first maximum it is)
extern "C" __global__ void maxpool_fwd(const float* x, float* y, int NC, int H, int W, int k, int pad) {
    int idx = IDX;
    if (idx >= NC * H * W) return;
    int ox = idx % W, oy = (idx / W) % H, c = idx / (W * H);
    const float* xc = x + (long long)c * H * W;
    float m = -3.4e38f;
    for (int ky = 0; ky < k; ky++) { int iy = oy - pad + ky; if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < k; kx++) { int ix = ox - pad + kx; if (ix < 0 || ix >= W) continue; m = fmaxf(m, xc[iy * W + ix]); } }
    y[idx] = m;
}
extern "C" __global__ void maxpool_bwd(const float* x, const float* y, const float* dy, float* dx, int NC, int H, int W, int k, int pad) {
    int idx = IDX;
    if (idx >= NC * H * W) return;
    int ix = idx % W, iy = (idx / W) % H, c = idx / (W * H);
    const float* xc = x + (long long)c * H * W;
    const float* yc = y + (long long)c * H * W;
    const float* dc = dy + (long long)c * H * W;
    float v = xc[iy * W + ix], acc = 0.0f;
    for (int ky = 0; ky < k; ky++) { int oy = iy + pad - ky; if (oy < 0 || oy >= H) continue;
        for (int kx = 0; kx < k; kx++) { int ox = ix + pad - kx; if (ox < 0 || ox >= W) continue;
            if (yc[oy * W + ox] != v) continue;
            // among equal maxima the gradient goes to the first one in scan order of the window
            bool first = true;
            for (int qy = 0; qy < k && first; qy++) { int jy = oy - pad + qy; if (jy < 0 || jy >= H) continue;
                for (int qx = 0; qx < k; qx++) { int jx = ox - pad + qx; if (jx < 0 || jx >= W) continue;
                    if (jy == iy && jx == ix) { qy = k; break; }
                    if (xc[jy * W + jx] == v) { first = false; break; } } }
            if (first) acc += dc[oy * W + ox]; } }
    dx[idx] += acc;
}

// nearest-neighbour upsampling by s and its gradient
extern "C" __global__ void upsample_fwd(const float* x, float* y, int NC, int H, int W, int s) {
    int idx = IDX;
    int OW = W * s, OH = H * s;
    if (idx >= NC * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, c = idx / (OW * OH);
    y[idx] = x[((long long)c * H + oy / s) * W + ox / s];
}
extern "C" __global__ void upsample_bwd(const float* dy, float* dx, int NC, int H, int W, int s) {
    int idx = IDX;
    if (idx >= NC * H * W) return;
    int ix = idx % W, iy = (idx / W) % H, c = idx / (W * H);
    int OW = W * s;
    const float* d = dy + (long long)c * H * s * OW;
    float acc = 0.0f;
    for (int a = 0; a < s; a++) for (int b = 0; b < s; b++) acc += d[(iy * s + a) * OW + ix * s + b];
    dx[idx] += acc;
}

// SGD with momentum and weight decay: v = mu v + g + wd w; w -= lr v
extern "C" __global__ void sgd(float* w, const float* g, float* v, int n, float lr, float mu, float wd) {
    int i = IDX;
    if (i >= n) return;
    float nv = mu * v[i] + g[i] + wd * w[i];
    v[i] = nv;
    w[i] -= lr * nv;
}

// ---- faster gradient kernels -------------------------------------------------------------------------
// Weight gradient in two stages. The sum over the N*OH output rows is cut into S slices; one thread handles
// one slice for one (c, ky, kx) and four output channels, so that layers with few weights and many pixels
// still fill the GPU, and each input value is read once for four channels. With S = 1 the partial sums are
// the gradient; otherwise reduce_s adds the S slices.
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
// bias gradient, sliced the same way: part[k*S + sc] = sum of dz[n,k,row,:] over the rows of slice sc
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
// input gradient, four input channels per thread: each dz value is read once and used four times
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
    dxn[(long long)c0 * HW] += a0;
    if (c0 + 1 < C) dxn[(long long)(c0 + 1) * HW] += a1;
    if (c0 + 2 < C) dxn[(long long)(c0 + 2) * HW] += a2;
    if (c0 + 3 < C) dxn[(long long)(c0 + 3) * HW] += a3;
}

// Weight gradient, 4 x 4 block per thread: four output channels by four input channels for one (ky, kx) and one
// slice of rows. Per pixel it reads four dz values and four x values for sixteen products, where conv_bwd_wp reads
// five values for four products; both operands are large feature maps, so the reads are what limits this kernel.
extern "C" __global__ void conv_bwd_wq(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                       int kh, int kw, int stride, int pad, int S) {
    int idx = IDX;
    int khw = kh * kw, J = C * khw, K4 = (K + 3) / 4, C4 = (C + 3) / 4, R = N * OH, P = OH * OW, HW = H * W;
    if (idx >= K4 * C4 * khw * S) return;
    int sc = idx % S, t = (idx / S) % khw, c0 = ((idx / (S * khw)) % C4) * 4, k0 = (idx / (S * khw * C4)) * 4;
    int ky = t / kw, kx = t - ky * kw;
    int kk[4], cc[4];
    for (int q = 0; q < 4; q++) { kk[q] = k0 + q < K ? k0 + q : k0; cc[q] = c0 + q < C ? c0 + q : c0; }
    int r0 = (int)((long long)sc * R / S), r1 = (int)((long long)(sc + 1) * R / S);
    float a[16];
    for (int q = 0; q < 16; q++) a[q] = 0.0f;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        int iy = oy * stride - pad + ky;
        if (iy < 0 || iy >= H) continue;
        const float* xb = x + (long long)n * C * HW + iy * W;
        const float* db = dz + (long long)n * K * P + oy * OW;
        const float *x0 = xb + (long long)cc[0] * HW, *x1 = xb + (long long)cc[1] * HW, *x2 = xb + (long long)cc[2] * HW, *x3 = xb + (long long)cc[3] * HW;
        const float *d0 = db + (long long)kk[0] * P, *d1 = db + (long long)kk[1] * P, *d2 = db + (long long)kk[2] * P, *d3 = db + (long long)kk[3] * P;
        for (int ox = 0; ox < OW; ox++) {
            int ix = ox * stride - pad + kx;
            if (ix < 0 || ix >= W) continue;
            float v0 = x0[ix], v1 = x1[ix], v2 = x2[ix], v3 = x3[ix];
            float e0 = d0[ox], e1 = d1[ox], e2 = d2[ox], e3 = d3[ox];
            a[0] += e0 * v0; a[1] += e0 * v1; a[2] += e0 * v2; a[3] += e0 * v3;
            a[4] += e1 * v0; a[5] += e1 * v1; a[6] += e1 * v2; a[7] += e1 * v3;
            a[8] += e2 * v0; a[9] += e2 * v1; a[10] += e2 * v2; a[11] += e2 * v3;
            a[12] += e3 * v0; a[13] += e3 * v1; a[14] += e3 * v2; a[15] += e3 * v3;
        }
    }
    for (int qk = 0; qk < 4 && k0 + qk < K; qk++)
        for (int qc = 0; qc < 4 && c0 + qc < C; qc++)
            part[((long long)(k0 + qk) * J + (c0 + qc) * khw + t) * S + sc] = a[qk * 4 + qc];
}
