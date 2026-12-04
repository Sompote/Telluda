// CUDA C kernels for YOLOv8 inference (single precision, NCHW). One thread per output element.
// Plain CUDA: compiled by NVRTC on an NVIDIA system, or by telluda's NVRTC entry points on a Mac.
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)

// convolution with optional SiLU; weights K x C x kh x kw
extern "C" __global__ void conv2d(const float* x, const float* w, const float* b, float* y, int C, int H, int W, int K, int OH, int OW,
                                  int kh, int kw, int stride, int pad, int act) {
    int idx = IDX;
    if (idx >= K * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, k = idx / (OW * OH);
    float acc = b[k];
    const float* wk = w + (long long)k * C * kh * kw;
    for (int c = 0; c < C; c++) {
        const float* xc = x + (long long)c * H * W;
        const float* wc = wk + c * kh * kw;
        for (int ky = 0; ky < kh; ky++) {
            int iy = oy * stride - pad + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < kw; kx++) {
                int ix = ox * stride - pad + kx;
                if (ix < 0 || ix >= W) continue;
                acc += xc[iy * W + ix] * wc[ky * kw + kx];
            }
        }
    }
    if (act == 1) acc = acc / (1.0f + expf(-acc));
    y[idx] = acc;
}

extern "C" __global__ void sigmoid(const float* x, float* y, int n) {
    int i = IDX;
    if (i < n) y[i] = 1.0f / (1.0f + expf(-x[i]));
}

// y = a op b, element by element; op 0 add, 1 sub, 2 mul, 3 div
extern "C" __global__ void binary(const float* a, const float* b, float* y, int n, int op) {
    int i = IDX;
    if (i >= n) return;
    float u = a[i], v = b[i];
    y[i] = op == 0 ? u + v : (op == 1 ? u - v : (op == 2 ? u * v : u / v));
}

extern "C" __global__ void maxpool(const float* x, float* y, int C, int H, int W, int k, int stride, int pad, int OH, int OW) {
    int idx = IDX;
    if (idx >= C * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, c = idx / (OW * OH);
    const float* xc = x + (long long)c * H * W;
    float m = -3.4e38f;
    for (int ky = 0; ky < k; ky++) {
        int iy = oy * stride - pad + ky;
        if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < k; kx++) {
            int ix = ox * stride - pad + kx;
            if (ix < 0 || ix >= W) continue;
            m = fmaxf(m, xc[iy * W + ix]);
        }
    }
    y[idx] = m;
}

// nearest-neighbour upsampling by an integer factor
extern "C" __global__ void upsample(const float* x, float* y, int C, int H, int W, int s) {
    int idx = IDX;
    int OW = W * s, OH = H * s;
    if (idx >= C * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, c = idx / (OW * OH);
    y[idx] = x[(c * H + oy / s) * W + ox / s];
}

// copies along one axis of contiguous tensors. With `outer` leading blocks, `si` and `di` elements per block
// in source and destination: scatter writes the whole source block at offset `off` of the destination block
// (concatenation); gather reads the destination block from offset `off` of the source block (split, slice).
extern "C" __global__ void scatter_axis(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX;
    if (i >= outer * si) return;
    dst[(i / si) * di + off + i % si] = src[i];
}
extern "C" __global__ void gather_axis(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX;
    if (i >= outer * di) return;
    dst[i] = src[(i / di) * si + off + i % di];
}

// transpose of a 4-D tensor: output axis k is input axis p_k; s are the input sizes
extern "C" __global__ void transpose4(const float* x, float* y, int s0, int s1, int s2, int s3, int p0, int p1, int p2, int p3) {
    int i = IDX;
    int s[4] = {s0, s1, s2, s3}, p[4] = {p0, p1, p2, p3};
    int o[4] = {s[p0], s[p1], s[p2], s[p3]};
    if (i >= o[0] * o[1] * o[2] * o[3]) return;
    int oi[4], r = i;
    for (int k = 3; k >= 0; k--) { oi[k] = r % o[k]; r /= o[k]; }
    int ii[4];
    for (int k = 0; k < 4; k++) ii[p[k]] = oi[k];
    y[i] = x[((ii[0] * s1 + ii[1]) * s2 + ii[2]) * s3 + ii[3]];
}

// softmax along an axis of length `len` whose elements are `inner` apart; one thread per vector
extern "C" __global__ void softmax(const float* x, float* y, int outer, int len, int inner) {
    int i = IDX;
    if (i >= outer * inner) return;
    int base = (i / inner) * len * inner + i % inner;
    float m = -3.4e38f;
    for (int k = 0; k < len; k++) m = fmaxf(m, x[base + k * inner]);
    float s = 0.0f;
    for (int k = 0; k < len; k++) s += expf(x[base + k * inner] - m);
    for (int k = 0; k < len; k++) y[base + k * inner] = expf(x[base + k * inner] - m) / s;
}

// Tiled convolution: the same result as conv2d, computed as a blocked matrix product on the implicit
// patch matrix. A block of 16 x 16 threads owns 16 output channels by 16 output pixels. For every 16
// consecutive (input channel, ky, kx) taps it loads the 16 x 16 weights and the 16 x 16 patch values into
// shared memory once, and each thread then forms its 16 products from shared memory, so every value read
// from global memory is used 16 times. (Blocks of 32 to 128 taps were measured slower on the Radeon Pro 5500M.)
#define TS 16
// The body is a macro so that 1 x 1 and 3 x 3 convolutions get kernels with constant kernel sizes (their index
// arithmetic then needs no division). Two shared buffers alternate between steps: a step's values are written
// to one while the other may still be read, so one barrier per step is enough.
#define CONV_TILED(NAME, KH, KW)                                                                                    \
extern "C" __global__ void NAME(const float* x, const float* w, const float* b, float* y, int C, int H, int W,   \
                                int K, int OH, int OW, int kh, int kw, int stride, int pad, int act) {          \
    __shared__ float SA[2 * TS * TS];                                                                              \
    __shared__ float SB[2 * TS * TS];                                                                              \
    int ti = threadIdx.y, tj = threadIdx.x;                                                                        \
    int k = blockIdx.y * TS + ti;   /* output channel of this thread, and the weight row it loads */               \
    int p = blockIdx.x * TS + tj;   /* output pixel of this thread */                                              \
    int pl = blockIdx.x * TS + ti;  /* pixel whose patch values this thread loads */                               \
    int P = OH * OW, khw = (KH) * (KW), J = C * khw;                                                               \
    int iy0 = (pl / OW) * stride - pad, ix0 = (pl % OW) * stride - pad;                                            \
    const float* wk = w + (long long)k * J;                                                                        \
    bool kv = k < K, pv = pl < P;                                                                                  \
    float acc = 0.0f;                                                                                              \
    int half = 0;                                                                                                  \
    for (int j0 = 0; j0 < J; j0 += TS) {                                                                           \
        int j = j0 + tj;                                                                                           \
        float wv = 0.0f, xv = 0.0f;                                                                                \
        if (j < J) {                                                                                               \
            if (kv) wv = wk[j];                                                                                    \
            if (pv) {                                                                                              \
                int c = j / khw, r = j - c * khw, ky = r / (KW), kx = r - ky * (KW);                               \
                int iy = iy0 + ky, ix = ix0 + kx;                                                                  \
                if (iy >= 0 && iy < H && ix >= 0 && ix < W) xv = x[(c * H + iy) * W + ix];                         \
            }                                                                                                      \
        }                                                                                                          \
        SA[half + ti * TS + tj] = wv;                                                                              \
        SB[half + ti * TS + tj] = xv;                                                                              \
        __syncthreads();                                                                                           \
        for (int q = 0; q < TS; q++) acc += SA[half + ti * TS + q] * SB[half + tj * TS + q];                       \
        half = (TS * TS) - half;                                                                                   \
    }                                                                                                              \
    if (kv && p < P) {                                                                                             \
        acc += b[k];                                                                                               \
        if (act == 1) acc = acc / (1.0f + expf(-acc));                                                             \
        y[k * P + p] = acc;                                                                                        \
    }                                                                                                              \
}
CONV_TILED(conv2d_t, kh, kw)
CONV_TILED(conv2d_t1, 1, 1)
CONV_TILED(conv2d_t3, 3, 3)

// direct convolution, four output channels per thread: each input value is read once and used four times
extern "C" __global__ void conv2d_k4(const float* x, const float* w, const float* b, float* y, int C, int H, int W, int K, int OH, int OW,
                                     int kh, int kw, int stride, int pad, int act) {
    int idx = IDX;
    int P = OH * OW;
    if (idx >= ((K + 3) / 4) * P) return;
    int ox = idx % OW, oy = (idx / OW) % OH, k0 = (idx / P) * 4;
    int khw = kh * kw, J = C * khw;
    int k1 = k0 + 1 < K ? k0 + 1 : k0, k2 = k0 + 2 < K ? k0 + 2 : k0, k3 = k0 + 3 < K ? k0 + 3 : k0;
    const float *w0 = w + (long long)k0 * J, *w1 = w + (long long)k1 * J, *w2 = w + (long long)k2 * J, *w3 = w + (long long)k3 * J;
    float a0 = b[k0], a1 = b[k1], a2 = b[k2], a3 = b[k3];
    for (int c = 0; c < C; c++) {
        const float* xc = x + (long long)c * H * W;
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
    if (act == 1) { a0 = a0 / (1.0f + expf(-a0)); a1 = a1 / (1.0f + expf(-a1)); a2 = a2 / (1.0f + expf(-a2)); a3 = a3 / (1.0f + expf(-a3)); }
    int p = oy * OW + ox;
    y[k0 * P + p] = a0;
    if (k0 + 1 < K) y[(k0 + 1) * P + p] = a1;
    if (k0 + 2 < K) y[(k0 + 2) * P + p] = a2;
    if (k0 + 3 < K) y[(k0 + 3) * P + p] = a3;
}

// direct convolution with NK output channels per thread (each input value read once, used NK times)
#define CONV_DIRECT(NAME, NK)                                                                                       \
extern "C" __global__ void NAME(const float* x, const float* w, const float* b, float* y, int C, int H, int W,   \
                                int K, int OH, int OW, int kh, int kw, int stride, int pad, int act) {          \
    int idx = IDX;                                                                                                 \
    int P = OH * OW;                                                                                               \
    if (idx >= ((K + NK - 1) / NK) * P) return;                                                                    \
    int ox = idx % OW, oy = (idx / OW) % OH, k0 = (idx / P) * NK;                                                  \
    int khw = kh * kw, J = C * khw;                                                                                \
    float a[NK];                                                                                                   \
    for (int t = 0; t < NK; t++) a[t] = b[k0 + t < K ? k0 + t : k0];                                               \
    const float* wb = w + (long long)k0 * J;                                                                       \
    int nk = K - k0 < NK ? K - k0 : NK;                                                                            \
    for (int c = 0; c < C; c++) {                                                                                  \
        const float* xc = x + (long long)c * H * W;                                                                \
        for (int ky = 0; ky < kh; ky++) {                                                                          \
            int iy = oy * stride - pad + ky;                                                                       \
            if (iy < 0 || iy >= H) continue;                                                                       \
            for (int kx = 0; kx < kw; kx++) {                                                                      \
                int ix = ox * stride - pad + kx;                                                                   \
                if (ix < 0 || ix >= W) continue;                                                                   \
                float v = xc[iy * W + ix];                                                                         \
                const float* wj = wb + c * khw + ky * kw + kx;                                                     \
                if (nk == NK) { for (int t = 0; t < NK; t++) a[t] += v * wj[t * J]; }                              \
                else { for (int t = 0; t < nk; t++) a[t] += v * wj[t * J]; }                                       \
            }                                                                                                      \
        }                                                                                                          \
    }                                                                                                              \
    int p = oy * OW + ox;                                                                                          \
    for (int t = 0; t < nk; t++) {                                                                                 \
        float r = a[t];                                                                                            \
        if (act == 1) r = r / (1.0f + expf(-r));                                                                   \
        y[(k0 + t) * P + p] = r;                                                                                   \
    }                                                                                                              \
}
CONV_DIRECT(conv2d_k8, 8)
CONV_DIRECT(conv2d_k16, 16)
