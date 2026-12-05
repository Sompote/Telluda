"""Training of YOLOv8 on the CUDA driver API: the network's forward and backward passes and the SGD update
are CUDA kernels (train.cu); the YOLO loss is Ultralytics' own, evaluated on the host for the three head
outputs. Batch normalisation is folded into the convolutions and frozen, so this is fine-tuning.
"""
import os, sys, time, copy, numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from cuyolo import Cuda, Dev

BLOCK = os.environ.get("CUTRAIN_BLOCK", "0") == "1"      # 4 x 4 block per thread in the weight gradient (measured slower)
FAST = os.environ.get("CUTRAIN_FAST", "1") == "1"        # sliced, four-channel gradient kernels
SPREAD = int(os.environ.get("CUTRAIN_SPREAD", "4096"))   # threads aimed at per weight-gradient launch (best of 1 to 262144 measured)
# Row-tiled kernels (see the ROW template in cuyolo.py), generated for each kernel width and stride so that the
# loops over the kernel window unroll. A thread keeps a 4 x 4 block of sums in registers and reads each row
# segment of its large operand once. Reads past a row end are masked (the buffers carry a guard band).
ROW = os.environ.get("CUTRAIN_ROW", "1") == "1"            # row-tiled forward convolution
ROW_BWD = os.environ.get("CUTRAIN_ROW_BWD", "0") == "1"    # first row-tiled weight gradient (conv_bwd_wr, correct, measured slower)
ROW_XG = os.environ.get("CUTRAIN_ROW_X", "1") == "1"        # row-tiled input gradient at stride one
ROW_SRC = """
// forward: 4 pixels of an output row by 4 output channels per thread
extern "C" __global__ void conv_fwd_r%(KW)d%(S)d(const float* x, const float* w, const float* b, float* z, float* a, int N, int C, int H, int W,
                                       int K, int OH, int OW, int pad, int act) {
    const int KH = %(KW)d, KW = %(KW)d, S = %(S)d, R = 3 * S + KW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int NT = (OW + 3) / 4, Q = OH * NT, K4 = K / 4, P = OH * OW, J = C * KH * KW;
    if (idx >= N * K4 * Q) return;
    int q = idx %% Q, k0 = ((idx / Q) %% K4) * 4, n = idx / (Q * K4), oy = q / NT, ox = (q %% NT) * 4;
    if (ox > OW - 4) ox = OW - 4;
    float acc[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) acc[i][j] = b[k0 + j];
    int iyb = oy * S - pad, ixb = ox * S - pad;
    bool ok[R];
    for (int i = 0; i < R; i++) ok[i] = ixb + i >= 0 && ixb + i < W;
    const float* wk = w + (long long)k0 * J;
    const float* xn = x + (long long)n * C * H * W;
    for (int c = 0; c < C; c++) {
        for (int ky = 0; ky < KH; ky++) {
            int iy = iyb + ky;
            if (iy < 0 || iy >= H) continue;
            const float* xr = xn + ((long long)c * H + iy) * W + ixb;
            float r[R];
            for (int i = 0; i < R; i++) { float v = xr[i]; r[i] = ok[i] ? v : 0.0f; }
            for (int kx = 0; kx < KW; kx++) {
                int jj = (c * KH + ky) * KW + kx;
                for (int j = 0; j < 4; j++) {
                    float ww = wk[j * J + jj];
                    for (int i = 0; i < 4; i++) acc[i][j] += r[kx + i * S] * ww;
                }
            }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) {
            long long o = ((long long)n * K + k0 + j) * P + oy * OW + ox + i;
            float v = acc[i][j];
            z[o] = v;
            if (act == 1) a[o] = v / (1.0f + expf(-v));
        }
}
// weight gradient: one thread owns one (c, ky), four output channels and one slice of rows, and computes all KW
// kernel columns, so the four dz values of a pixel are read once for 4 * KW products
extern "C" __global__ void conv_bwd_wr%(KW)d%(S)d(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                         int pad, int SL) {
    const int KH = %(KW)d, KW = %(KW)d, S = %(S)d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int J = C * KH * KW, K4 = K / 4, CK = C * KH, RW = N * OH, P = OH * OW;
    if (idx >= K4 * CK * SL) return;
    int sc = idx %% SL, jc = (idx / SL) %% CK, k0 = (idx / (SL * CK)) * 4, c = jc / KH, ky = jc - c * KH;
    int r0 = (int)((long long)sc * RW / SL), r1 = (int)((long long)(sc + 1) * RW / SL);
    float acc[KW][4];
    for (int t = 0; t < KW; t++) for (int j = 0; j < 4; j++) acc[t][j] = 0.0f;
    for (int row = r0; row < r1; row++) {
        int n = row / OH, oy = row - n * OH;
        int iy = oy * S - pad + ky;
        if (iy < 0 || iy >= H) continue;
        const float* xr = x + (((long long)n * C + c) * H + iy) * W - pad;
        const float* d = dz + ((long long)n * K + k0) * P + oy * OW;
        for (int ox = 0; ox < OW; ox++) {
            float e0 = d[ox], e1 = d[P + ox], e2 = d[2 * P + ox], e3 = d[3 * P + ox];
            for (int t = 0; t < KW; t++) {
                int ix = ox * S + t;
                float v = xr[ix];
                v = (ix >= pad && ix < W + pad) ? v : 0.0f;
                acc[t][0] += v * e0; acc[t][1] += v * e1; acc[t][2] += v * e2; acc[t][3] += v * e3;
            }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int t = 0; t < KW; t++) part[(((long long)(k0 + j) * C + c) * KH * KW + ky * KW + t) * SL + sc] = acc[t][j];
}
"""
ROW_X = """
// input gradient at stride one: 4 pixels of an input row by 4 input channels per thread; the dz row segment is read once
extern "C" __global__ void conv_bwd_xr%(KW)d(const float* dz, const float* w, float* dx, int N, int C, int H, int W, int K, int OH, int OW, int pad) {
    const int KH = %(KW)d, KW = %(KW)d, R = KW + 3;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int NT = (W + 3) / 4, Q = H * NT, C4 = C / 4, P = OH * OW, J = C * KH * KW;
    if (idx >= N * C4 * Q) return;
    int q = idx %% Q, c0 = ((idx / Q) %% C4) * 4, n = idx / (Q * C4), iy = q / NT, ix = (q %% NT) * 4;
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
        for (int i = 0; i < 4; i++) if (ix + i < W) dx[(((long long)n * C + c0 + j) * H + iy) * W + ix + i] += acc[i][j];
}
"""
# input gradient of a 3 x 3 convolution with stride 2 and padding 1. Of the four pixels of a thread the even ones
# receive the middle kernel column and the odd ones the two outer columns, all from three dz values of a row.
ROW_X2 = """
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
        for (int i = 0; i < 4; i++) dx[(((long long)n * C + c0 + j) * H + iy) * W + ix + i] += acc[i][j];
}
"""
ROW_KS = [(1, 1), (3, 1), (3, 2)]
ROW_ALL = "".join(ROW_SRC % dict(KW=k, S=s) for k, s in ROW_KS) + "".join(ROW_X % dict(KW=k) for k in (1, 3)) + ROW_X2
ROW_NAMES = [f"{b}{k}{s}" for k, s in ROW_KS for b in ("conv_fwd_r", "conv_bwd_wr")] + ["conv_bwd_xr1", "conv_bwd_xr3", "conv_bwd_xr32"]
# Weight gradient with a block of sums in registers. For a 3 x 3 kernel one thread owns four output channels, one
# input channel and all nine taps (36 sums) for one slice of rows, so a pixel costs 13 reads for 36 products where
# conv_bwd_wp needs 45. For a 1 x 1 kernel a thread owns 4 x 4 channels (8 reads for 16 products). The input channel
# runs fastest over the threads and the slice next, so a wave shares its dz reads.
WT3 = """
extern "C" __global__ void conv_bwd_wt3%(S)d(const float* x, const float* dz, float* part, int N, int C, int H, int W, int K, int OH, int OW,
                                        int pad, int SL) {
    const int S = %(S)d;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int K4 = K / 4, RW = N * OH, P = OH * OW;
    if (idx >= K4 * C * (SL < 0 ? -SL : SL)) return;
    // SL > 0: slices of rows, the input channel runs fastest. SL < 0: column mode with -SL = OW slices, a thread owns
    // one output column and the column runs fastest, so the threads of a wave read consecutive addresses
    int col = SL < 0; if (col) SL = -SL;
    int c, sc, k0 = (idx / (C * SL)) * 4;
    if (col) { sc = idx %% SL; c = (idx / SL) %% C; } else { c = idx %% C; sc = (idx / C) %% SL; }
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
"""
WT1 = """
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
"""
REPLAY = os.environ.get("CUTRAIN_REPLAY", "1") == "1"      # replay recorded launch lists
WT = os.environ.get("CUTRAIN_WT", "1") == "1"
COL = os.environ.get("CUTRAIN_COL", "1") == "1"            # column mode of the register-block weight gradient
ROW_ALL += WT3 % dict(S=1) + WT3 % dict(S=2) + WT1
ROW_NAMES += ["conv_bwd_wt31", "conv_bwd_wt32", "conv_bwd_wt11"]
KERNELS = ["conv_fwd", "silu_bwd", "conv_bwd_x", "conv_bwd_w", "conv_bwd_b", "add_fwd", "acc_add", "zero", "scatter_axis", "gather_axis",
           "scatter_acc", "gather_acc", "conv_bwd_wp", "conv_bwd_wq", "reduce_s", "conv_bwd_bp", "conv_bwd_x4", "maxpool_fwd", "maxpool_bwd", "upsample_fwd", "upsample_bwd", "sgd"]


class Var:
    """a tensor on the device with a gradient buffer"""
    def __init__(self, d): self.d, self.g, self.shape = d, None, d.shape
    @property
    def size(self): return self.d.size


class Engine:
    def __init__(self, fused, cuda=None):
        self.cu = cuda or Cuda()
        self.cu.compile(open(os.path.join(HERE, "train.cu")).read() + ROW_ALL, KERNELS + ROW_NAMES)
        self.net = fused
        self.bufs, self.tape, self.vars = {}, [], []
        # parameters: every convolution's weight and bias, with gradient and momentum buffers
        self.params = []
        mods = [(name, m) for name, m in fused.named_modules() if isinstance(m, torch.nn.Conv2d) and not name.endswith("dfl.conv")]
        # all weights, then all biases, in one arena each for the values, the gradients and the momentum, with the
        # same layout, so that the update is two launches (weights with decay, biases without)
        nw = sum(m.weight.numel() for _, m in mods); nb = sum(m.bias.numel() for _, m in mods)
        self.nw, self.nb = nw, nb
        self.A = {k: self.cu.upload(np.zeros(nw + nb, np.float32)) for k in ("w", "g", "v")}
        sub = lambda k, off, shape: Dev(self.A[k].ptr + 4 * off, shape)
        ow, ob = 0, nw
        for name, m in mods:
            w = m.weight.detach().numpy(); b = m.bias.detach().numpy()
            p = dict(mod=m, name=name, w=sub("w", ow, w.shape), b=sub("w", ob, b.shape), gw=sub("g", ow, w.shape), gb=sub("g", ob, b.shape))
            self.cu.upload(w, p["w"]); self.cu.upload(b, p["b"])
            ow += w.size; ob += b.size
            self.params.append(p); m._cu = p

    # ---- buffers and tape ----
    def buf(self, key, shape):
        if key not in self.bufs or self.bufs[key].shape != tuple(shape): self.bufs[key] = self.cu.alloc(shape)
        return self.bufs[key]

    def var(self, shape):
        v = Var(self.buf(("v", len(self.vars)), shape)); v.g = self.buf(("g", len(self.vars)), shape); v.leaf = False
        self.vars.append(v); return v

    # ---- operations (each records its backward step) ----
    def conv(self, x, m, act):
        cu, p = self.cu, m._cu
        N, C, H, W = x.shape; K, _, kh, kw = m.weight.shape; s, pad = m.stride[0], m.padding[0]
        OH, OW = (H + 2 * pad - kh) // s + 1, (W + 2 * pad - kw) // s + 1
        out = self.var((N, K, OH, OW))
        z = self.buf(("z", len(self.vars)), out.shape) if act else out.d
        geo = (N, C, H, W, K, OH, OW, kh, kw, s, pad)
        ks = f"{kw}{s}"
        row = ROW and kh == kw and (kw, s) in ROW_KS and K % 4 == 0 and OW >= 4
        if row: cu.launch("conv_fwd_r" + ks, N * (K // 4) * OH * ((OW + 3) // 4), x.d, p["w"], p["b"], z, out.d, N, C, H, W, K, OH, OW, pad, 1 if act else 0, block=64)
        else: cu.launch("conv_fwd", N * ((K + 3) // 4) * OH * OW, x.d, p["w"], p["b"], z, out.d, *geo, 1 if act else 0)
        dz = self.buf(("dz", len(self.vars)), out.shape) if act else out.g
        key = len(self.vars)
        def back():
            if act: cu.launch("silu_bwd", out.size, z, out.g, dz, out.size)
            if FAST:
                J, K4, R = C * kh * kw, (K + 3) // 4, N * OH
                # slices of the row sum, so that about SPREAD threads work on every layer
                kern, nth = ("conv_bwd_wq", K4 * ((C + 3) // 4) * kh * kw) if BLOCK else ("conv_bwd_wp", K4 * J)
                wgeo = geo + ()
                if ROW_BWD and row and kw > 1: kern, nth, wgeo = "conv_bwd_wr" + ks, (K // 4) * C * kh, (N, C, H, W, K, OH, OW, pad)
                if WT and kh == kw == 3 and K % 4 == 0 and s in (1, 2): kern, nth, wgeo = f"conv_bwd_wt3{s}", (K // 4) * C, (N, C, H, W, K, OH, OW, pad)
                if WT and kh == kw == 1 and s == 1 and pad == 0 and K % 4 == 0 and C % 4 == 0: kern, nth, wgeo = "conv_bwd_wt11", (K // 4) * (C // 4), (N, C, H, W, K, OH, OW, pad)
                S = max(1, min(R, SPREAD // nth))
                if COL and kern.startswith("conv_bwd_wt"):
                    part = self.buf(("pw", key), (K * J, OW))
                    cu.launch(kern, nth * OW, x.d, dz, part, *wgeo, -OW, block=64)
                    cu.launch("reduce_s", K * J, part, p["gw"], K * J, OW)
                elif S == 1: cu.launch(kern, nth, x.d, dz, p["gw"], *wgeo, 1)
                else:
                    part = self.buf(("pw", key), (K * J, S))
                    cu.launch(kern, nth * S, x.d, dz, part, *wgeo, S)
                    cu.launch("reduce_s", K * J, part, p["gw"], K * J, S)
                Sb = max(1, min(R, SPREAD // K))
                pb = self.buf(("pb", key), (K, Sb))
                cu.launch("conv_bwd_bp", K * Sb, dz, pb, N, K, OH, OW, Sb)
                cu.launch("reduce_s", K, pb, p["gb"], K, Sb)
                if not x.leaf:
                    if ROW_XG and s == 1 and kh == kw and kw in (1, 3) and C % 4 == 0 and W >= 4:
                        cu.launch(f"conv_bwd_xr{kw}", N * (C // 4) * H * ((W + 3) // 4), dz, p["w"], x.g, N, C, H, W, K, OH, OW, pad, block=64)
                    elif ROW_XG and s == 2 and kh == kw == 3 and pad == 1 and C % 4 == 0 and W % 4 == 0 and H % 2 == 0:
                        cu.launch("conv_bwd_xr32", N * (C // 4) * H * (W // 4), dz, p["w"], x.g, N, C, H, W, K, OH, OW, pad, block=64)
                    else: cu.launch("conv_bwd_x4", N * ((C + 3) // 4) * H * W, dz, p["w"], x.g, *geo)
            else:
                cu.launch("conv_bwd_w", K * C * kh * kw, x.d, dz, p["gw"], *geo)
                cu.launch("conv_bwd_b", K, dz, p["gb"], N, K, OH * OW)
                if not x.leaf: cu.launch("conv_bwd_x", x.size, dz, p["w"], x.g, *geo)
        self.tape.append(back); return out

    def add(self, a, b):
        out = self.var(a.shape)
        self.cu.launch("add_fwd", out.size, a.d, b.d, out.d, out.size)
        def back():
            self.cu.launch("acc_add", out.size, a.g, out.g, out.size); self.cu.launch("acc_add", out.size, b.g, out.g, out.size)
        self.tape.append(back); return out

    def cat(self, xs):
        N = xs[0].shape[0]; tail = xs[0].shape[2] * xs[0].shape[3]; Ct = sum(x.shape[1] for x in xs)
        out = self.var((N, Ct, xs[0].shape[2], xs[0].shape[3]))
        offs, off = [], 0
        for x in xs:
            self.cu.launch("scatter_axis", x.size, x.d, out.d, N, x.shape[1] * tail, Ct * tail, off); offs.append(off); off += x.shape[1] * tail
        def back():
            for x, o in zip(xs, offs): self.cu.launch("gather_acc", x.size, out.g, x.g, N, Ct * tail, x.shape[1] * tail, o)
        self.tape.append(back); return out

    def chunk2(self, x):
        N, C, H, W = x.shape; tail = H * W; h = C // 2; outs = []
        for i in range(2):
            o = self.var((N, h, H, W))
            self.cu.launch("gather_axis", o.size, x.d, o.d, N, C * tail, h * tail, i * h * tail); outs.append(o)
        def back():
            for i, o in enumerate(outs): self.cu.launch("scatter_acc", o.size, o.g, x.g, N, h * tail, C * tail, i * h * tail)
        self.tape.append(back); return list(outs)      # a copy: callers extend the list they receive

    def maxpool(self, x, k):
        N, C, H, W = x.shape; out = self.var(x.shape)
        self.cu.launch("maxpool_fwd", out.size, x.d, out.d, N * C, H, W, k, k // 2)
        self.tape.append(lambda: self.cu.launch("maxpool_bwd", x.size, x.d, out.d, out.g, x.g, N * C, H, W, k, k // 2)); return out

    def upsample(self, x, s):
        N, C, H, W = x.shape; out = self.var((N, C, H * s, W * s))
        self.cu.launch("upsample_fwd", out.size, x.d, out.d, N * C, H, W, s)
        self.tape.append(lambda: self.cu.launch("upsample_bwd", x.size, out.g, x.g, N * C, H, W, s)); return out

    # ---- the Ultralytics modules of YOLOv8, on fused convolutions ----
    def module(self, m, x):
        t = type(m).__name__
        if t == "Conv": return self.conv(x, m.conv, not isinstance(m.act, torch.nn.Identity))
        if t == "Conv2d": return self.conv(x, m, False)
        if t == "Sequential":
            for q in m: x = self.module(q, x)
            return x
        if t == "Bottleneck":
            y = self.module(m.cv2, self.module(m.cv1, x)); return self.add(x, y) if m.add else y
        if t == "C2f":
            y = self.chunk2(self.module(m.cv1, x))
            for q in m.m: y.append(self.module(q, y[-1]))
            return self.module(m.cv2, self.cat(y))
        if t == "SPPF":
            y = [self.module(m.cv1, x)]
            for _ in range(3): y.append(self.maxpool(y[-1], m.m.kernel_size))
            return self.module(m.cv2, self.cat(y))
        if t == "Upsample": return self.upsample(x, int(m.scale_factor))
        if t == "Concat": return self.cat(x)
        if t == "Detect": return [self.cat([self.module(m.cv2[i], xi), self.module(m.cv3[i], xi)]) for i, xi in enumerate(x)]
        raise NotImplementedError(t)

    def forward(self, img):
        """img: numpy (N, 3, H, W). Returns the three head outputs as device variables."""
        cu = self.cu
        # replay: for a fixed input shape the launches of both passes are fixed, so they are recorded on the second
        # step and launched from the list afterwards
        if getattr(self, "_shape", None) != img.shape: self._shape, self._n, self._ft, self._bt = img.shape, 0, None, None
        self._n += 1
        if REPLAY and self._ft is not None:
            cu.upload(img, self.bufs["in"]); cu.replay(self._ft); return self.outs
        self.tape, self.vars = [], []
        x = Var(self.cu.upload(img, self.buf("in", img.shape) if "in" in self.bufs and self.bufs["in"].shape == img.shape else None)); x.leaf = True
        self.bufs["in"] = x.d
        rec = REPLAY and self._n == 2
        if rec: cu.tape = []
        saved = []
        for m in self.net.model:
            if m.f != -1: x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            x = self.module(m, x)
            saved.append(x if m.i in self.net.save else None)
        self.outs = x
        if rec: self._ft, cu.tape = cu.tape, None
        return x

    def backward(self, grads):
        """grads: gradients of the loss with respect to the head outputs (numpy)"""
        cu = self.cu
        if REPLAY and self._bt is not None:
            cu.replay(self._bt[0])
            for o, g in zip(self.outs, grads): cu.upload(g, o.g)
            cu.replay(self._bt[1]); return
        rec = REPLAY and self._ft is not None or (REPLAY and self._n == 2)
        if rec: cu.tape = []
        for v in self.vars: self.cu.launch("zero", v.size, v.g, v.size)
        if rec: zt, cu.tape = cu.tape, []
        for o, g in zip(self.outs, grads): self.cu.upload(g, o.g)
        for back in reversed(self.tape): back()
        if rec: self._bt, cu.tape = (zt, cu.tape), None

    def step(self, lr, mu=0.9, wd=5e-4):
        sub = lambda k, off, n: Dev(self.A[k].ptr + 4 * off, (n,))
        self.cu.launch("sgd", self.nw, sub("w", 0, self.nw), sub("g", 0, self.nw), sub("v", 0, self.nw), self.nw, float(lr), float(mu), float(wd))
        self.cu.launch("sgd", self.nb, sub("w", self.nw, self.nb), sub("g", self.nw, self.nb), sub("v", self.nw, self.nb), self.nb, float(lr), float(mu), 0.0)

    def pull(self):
        """copy the trained weights back into the PyTorch modules"""
        for p in self.params:
            p["mod"].weight.data = torch.from_numpy(self.cu.download(p["w"]).copy()); p["mod"].bias.data = torch.from_numpy(self.cu.download(p["b"]).copy())


def setup(data="coco8.yaml", imgsz=320, batch=4, epochs=1, out="/tmp/cutrain"):
    """Ultralytics' trainer supplies the model, the data loader with augmentation and the loss"""
    from ultralytics.models.yolo.detect import DetectionTrainer
    tr = DetectionTrainer(overrides=dict(model=os.path.join(HERE, "yolov8n.pt"), data=data, imgsz=imgsz, batch=batch, workers=0, device="cpu",
                                         epochs=epochs, amp=False, plots=False, project=out, name="run", exist_ok=True, verbose=False))
    tr._setup_train(world_size=1)
    tr.model.criterion = tr.model.init_criterion()
    fused = copy.deepcopy(tr.model).fuse(verbose=False).train()
    # the folded weights must be independent parameters (fusing leaves them attached to the originals)
    for m in fused.modules():
        if isinstance(m, torch.nn.Conv2d):
            m.weight = torch.nn.Parameter(m.weight.detach().clone())
            m.bias = torch.nn.Parameter(m.bias.detach().clone() if m.bias is not None else torch.zeros(m.weight.shape[0]))
    return tr, fused


def loss_and_grads(tr, outs_np, batch):
    preds = [torch.from_numpy(o).requires_grad_(True) for o in outs_np]
    loss, items = tr.model.criterion(preds, batch)
    loss.sum().backward()
    return float(loss.sum()), items.numpy(), [p.grad.numpy() for p in preds]
