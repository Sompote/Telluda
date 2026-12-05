"""telluda_torch: a PyTorch compile backend that runs an unmodified model on the Mac's GPU through Telluda.

    import telluda_torch
    model = telluda_torch.compile(model)                       # recommended: the graph is traced by running the model
    model = torch.compile(model, backend="telluda")            # also registered as a torch.compile backend

The first form is the one to use with PyTorch 2.2: its torch.compile tracer mis-traces `list.extend(generator)`,
which Ultralytics uses in SPPF and C2f, and returns wrong values with every backend, including PyTorch's own.

PyTorch hands the backend the graph of tensor operations of the model (and, in training, of its gradient). The
backend runs the operations it has kernels for as CUDA kernels through Telluda's driver interface and leaves every
other operation to PyTorch on the CPU, so a model is never rejected for an operation that is missing here. Nothing
in the model, the loss or the data pipeline is changed.

Environment: TELLUDA_LIB (path of libtelluda.dylib), TELLUDA_TORCH_VERBOSE=1 (report what runs where),
TELLUDA_TORCH_CACHE (folder for compiled kernels, default ~/.cache/telluda_torch).
"""
import ctypes as C, hashlib, operator, os, weakref
import numpy as np
import torch
from torch._dynamo import register_backend
from torch._dynamo.backends.common import aot_autograd

HERE = os.path.dirname(os.path.abspath(__file__))
LIB = os.environ.get("TELLUDA_LIB", os.path.join(HERE, "..", "..", "target", "release", "libtelluda.dylib"))
CACHE = os.environ.get("TELLUDA_TORCH_CACHE", os.path.expanduser("~/.cache/telluda_torch"))
VERBOSE = os.environ.get("TELLUDA_TORCH_VERBOSE", "0") == "1"
KINDS = int(os.environ.get("TELLUDA_TORCH_KINDS", "8"))          # how many CPU-side operation kinds the report lists
PACK = os.environ.get("TELLUDA_TORCH_PACK", "1") == "1"          # copy small outputs and gradients to the host in one transfer
RESIDENT = os.environ.get("TELLUDA_TORCH_RESIDENT", "1") == "1"  # values saved for the gradient stay in device memory
LAZY = os.environ.get("TELLUDA_TORCH_LAZY", "1") == "1"         # copy tuple outputs to the host only when they are read
INPLACE_CAT = os.environ.get("TELLUDA_TORCH_INPLACE_CAT", "1") == "1"
PROFILE = os.environ.get("TELLUDA_TORCH_PROFILE", "0") in ("1", "2")   # time every step (each one synchronised) and keep totals in `profile`
profile = {}
GUARD = 128                                   # bytes of guard band on each side of a buffer (row-tiled kernels)


class Dev:
    """a float32 tensor in device memory"""
    __slots__ = ("ptr", "shape", "size")

    def __init__(self, ptr, shape):
        self.ptr, self.shape = ptr, tuple(int(s) for s in shape)
        self.size = int(np.prod(self.shape)) if self.shape else 1


class Driver:
    """the CUDA driver interface and NVRTC, as exported by Telluda"""

    def __init__(self):
        self.cu = C.CDLL(LIB)
        self.ck(self.cu.cuInit(0), "cuInit")
        dev, ctx = C.c_int(), C.c_void_p()
        self.ck(self.cu.cuDeviceGet(C.byref(dev), 0), "cuDeviceGet")
        name = C.create_string_buffer(128)
        self.cu.cuDeviceGetName(name, 128, dev)
        self.device = name.value.decode()
        self.ck(self.cu.cuCtxCreate_v2(C.byref(ctx), 0, dev), "cuCtxCreate")
        self.cu.cuMemAlloc_v2.argtypes = [C.POINTER(C.c_ulonglong), C.c_size_t]
        self.cu.cuMemcpyHtoD_v2.argtypes = [C.c_ulonglong, C.c_void_p, C.c_size_t]
        self.cu.cuMemcpyDtoH_v2.argtypes = [C.c_void_p, C.c_ulonglong, C.c_size_t]
        self.cu.cuLaunchKernel.argtypes = [C.c_void_p] + [C.c_uint] * 7 + [C.c_void_p, C.POINTER(C.c_void_p), C.c_void_p]
        self.funcs, self.done = {}, set()
        self.compile(BASE, BASE_NAMES)

    def need_grad_kernels(self):
        if "gradk" not in self.done:
            from . import gradk
            self.compile(gradk.SRC, gradk.NAMES); self.done.add("gradk")

    def ck(self, r, what):
        if r != 0: raise RuntimeError(f"telluda_torch: {what} failed with CUDA error {r}")

    def compile(self, src, names):
        """CUDA C -> PTX through the NVRTC entry points (PTX cached on disk), then load the module"""
        os.makedirs(CACHE, exist_ok=True)
        f = os.path.join(CACHE, hashlib.sha1(src.encode()).hexdigest()[:20] + ".ptx")
        if os.path.exists(f): ptx = C.create_string_buffer(open(f, "rb").read())
        else:
            prog = C.c_void_p()
            self.ck(self.cu.nvrtcCreateProgram(C.byref(prog), src.encode(), b"telluda_torch.cu", 0, None, None), "nvrtcCreateProgram")
            if self.cu.nvrtcCompileProgram(prog, 0, None) != 0:
                n = C.c_size_t(); self.cu.nvrtcGetProgramLogSize(prog, C.byref(n))
                log = C.create_string_buffer(n.value); self.cu.nvrtcGetProgramLog(prog, log)
                raise RuntimeError("telluda_torch: NVRTC: " + log.value.decode())
            n = C.c_size_t(); self.cu.nvrtcGetPTXSize(prog, C.byref(n))
            ptx = C.create_string_buffer(n.value); self.cu.nvrtcGetPTX(prog, ptx)
            open(f, "wb").write(ptx.raw)
        mod = C.c_void_p()
        self.ck(self.cu.cuModuleLoadData(C.byref(mod), ptx), "cuModuleLoadData")
        for nm in names:
            fn = C.c_void_p()
            self.ck(self.cu.cuModuleGetFunction(C.byref(fn), mod, nm.encode()), "cuModuleGetFunction " + nm)
            self.funcs[nm] = fn

    def alloc(self, shape):
        p = C.c_ulonglong()
        n = int(np.prod(shape)) if len(shape) else 1
        self.ck(self.cu.cuMemAlloc_v2(C.byref(p), max(4 * n, 4) + 2 * GUARD), "cuMemAlloc")
        return Dev(p.value + GUARD, shape)

    def upload(self, t, d):
        a = t.detach().contiguous().numpy() if isinstance(t, torch.Tensor) else np.ascontiguousarray(t, dtype=np.float32)
        self.ck(self.cu.cuMemcpyHtoD_v2(d.ptr, a.ctypes.data, a.nbytes), "cuMemcpyHtoD")

    def download(self, d):
        a = np.empty(d.shape, dtype=np.float32)
        self.ck(self.cu.cuMemcpyDtoH_v2(a.ctypes.data, d.ptr, a.nbytes), "cuMemcpyDtoH")
        return torch.from_numpy(a)

    def call(self, name, n, *args, block=256):
        """a prepared launch: one thread per element in blocks of `block`; Dev -> pointer, int -> int, float -> float"""
        vals = [C.c_ulonglong(a.ptr) if isinstance(a, Dev) else (C.c_float(a) if isinstance(a, float) else C.c_int(int(a))) for a in args]
        params = (C.c_void_p * len(vals))(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])
        return (self.funcs[name], (int(n) + block - 1) // block, block, params, vals)

    def run(self, launches):
        f = self.cu.cuLaunchKernel
        for fn, g, b, params, _ in launches:
            if f(fn, g, 1, 1, b, 1, 1, 0, None, params, None) != 0: self.ck(1, "cuLaunchKernel")


# ---- kernels --------------------------------------------------------------------------------------------------
BASE_NAMES = ["tt_unary", "tt_binary", "tt_maxpool", "tt_upsample", "tt_scatter", "tt_gather", "tt_scalar", "tt_bcast", "tt_permute", "tt_softmax", "tt_conv", "tt_fill",
              "tt_bn_sum", "tt_bn_mean", "tt_bn_sq", "tt_bn_fin", "tt_bn_apply", "tt_bn_bsum", "tt_bn_bfin", "tt_bn_bapply", "tt_maxpool_bwd", "tt_silu_bwd", "tt_upsample_bwd"]
BASE = r"""
#define IDX (blockIdx.x * blockDim.x + threadIdx.x)
// op 0 sigmoid, 1 SiLU, 2 ReLU
extern "C" __global__ void tt_unary(const float* x, float* y, int n, int op) {
    int i = IDX; if (i >= n) return;
    float v = x[i];
    y[i] = op == 0 ? 1.0f / (1.0f + expf(-v)) : (op == 1 ? v / (1.0f + expf(-v)) : (v > 0.0f ? v : 0.0f));
}
// op 0 add, 1 sub, 2 mul, 3 div
extern "C" __global__ void tt_binary(const float* a, const float* b, float* y, int n, int op) {
    int i = IDX; if (i >= n) return;
    float u = a[i], v = b[i];
    y[i] = op == 0 ? u + v : (op == 1 ? u - v : (op == 2 ? u * v : u / v));
}
extern "C" __global__ void tt_maxpool(const float* x, float* y, int C, int H, int W, int k, int stride, int pad, int OH, int OW) {
    int idx = IDX; if (idx >= C * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, c = idx / (OW * OH);
    const float* xc = x + (long long)c * H * W;
    float m = -3.4e38f;
    for (int ky = 0; ky < k; ky++) {
        int iy = oy * stride - pad + ky; if (iy < 0 || iy >= H) continue;
        for (int kx = 0; kx < k; kx++) {
            int ix = ox * stride - pad + kx; if (ix < 0 || ix >= W) continue;
            m = fmaxf(m, xc[iy * W + ix]);
        }
    }
    y[idx] = m;
}
extern "C" __global__ void tt_upsample(const float* x, float* y, int C, int H, int W, int s) {
    int idx = IDX; int OW = W * s, OH = H * s;
    if (idx >= C * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, c = idx / (OW * OH);
    y[idx] = x[(c * H + oy / s) * W + ox / s];
}
// copies along one axis: `outer` leading blocks, si and di elements per block in source and destination
extern "C" __global__ void tt_scatter(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX; if (i >= outer * si) return;
    dst[(i / si) * di + off + i % si] = src[i];
}
extern "C" __global__ void tt_gather(const float* src, float* dst, int outer, int si, int di, int off) {
    int i = IDX; if (i >= outer * di) return;
    dst[i] = src[(i / di) * si + off + i % di];
}
// y = x op s (rev 0) or s op x (rev 1) with a scalar s
extern "C" __global__ void tt_scalar(const float* x, float* y, int n, int op, float s, int rev) {
    int i = IDX; if (i >= n) return;
    float u = rev ? s : x[i], v = rev ? x[i] : s;
    y[i] = op == 0 ? u + v : (op == 1 ? u - v : (op == 2 ? u * v : u / v));
}
// element-wise arithmetic with broadcasting, all shapes padded to four axes (o: output, a and b: inputs)
extern "C" __global__ void tt_bcast(const float* a, const float* b, float* y, int o0, int o1, int o2, int o3,
                                    int a0, int a1, int a2, int a3, int b0, int b1, int b2, int b3, int op) {
    int i = IDX; if (i >= o0 * o1 * o2 * o3) return;
    int i3 = i % o3, i2 = (i / o3) % o2, i1 = (i / (o3 * o2)) % o1, i0 = i / (o3 * o2 * o1);
    float u = a[(((a0 > 1 ? i0 : 0) * a1 + (a1 > 1 ? i1 : 0)) * a2 + (a2 > 1 ? i2 : 0)) * a3 + (a3 > 1 ? i3 : 0)];
    float v = b[(((b0 > 1 ? i0 : 0) * b1 + (b1 > 1 ? i1 : 0)) * b2 + (b2 > 1 ? i2 : 0)) * b3 + (b3 > 1 ? i3 : 0)];
    y[i] = op == 0 ? u + v : (op == 1 ? u - v : (op == 2 ? u * v : u / v));
}
// permutation of four axes: output axis k is input axis p_k; s are the input sizes
extern "C" __global__ void tt_permute(const float* x, float* y, int s0, int s1, int s2, int s3, int p0, int p1, int p2, int p3) {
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
extern "C" __global__ void tt_softmax(const float* x, float* y, int outer, int len, int inner) {
    int i = IDX; if (i >= outer * inner) return;
    int base = (i / inner) * len * inner + i % inner;
    float m = -3.4e38f;
    for (int k = 0; k < len; k++) m = fmaxf(m, x[base + k * inner]);
    float s = 0.0f;
    for (int k = 0; k < len; k++) s += expf(x[base + k * inner] - m);
    for (int k = 0; k < len; k++) y[base + k * inner] = expf(x[base + k * inner] - m) / s;
}
extern "C" __global__ void tt_fill(float* y, int n, float v) { int i = IDX; if (i < n) y[i] = v; }
// Batch normalisation in training mode. The sums over the N*HW values of a channel are cut into S interleaved slices
// (slice s takes the positions s, s+S, ...), so that neighbouring threads read neighbouring values.
extern "C" __global__ void tt_bn_sum(const float* x, float* part, int N, int C, int HW, int S) {
    int i = IDX; if (i >= C * S) return;
    int s = i % S, c = i / S; float acc = 0.0f;
    for (int n = 0; n < N; n++) { const float* p = x + ((long long)n * C + c) * HW; for (int e = s; e < HW; e += S) acc += p[e]; }
    part[i] = acc;
}
extern "C" __global__ void tt_bn_mean(const float* part, float* mean, int C, int S, float cnt) {
    int c = IDX; if (c >= C) return;
    float acc = 0.0f; for (int s = 0; s < S; s++) acc += part[c * S + s];
    mean[c] = acc / cnt;
}
extern "C" __global__ void tt_bn_sq(const float* x, const float* mean, float* part, int N, int C, int HW, int S) {
    int i = IDX; if (i >= C * S) return;
    int s = i % S, c = i / S; float acc = 0.0f, m = mean[c];
    for (int n = 0; n < N; n++) { const float* p = x + ((long long)n * C + c) * HW; for (int e = s; e < HW; e += S) { float d = p[e] - m; acc += d * d; } }
    part[i] = acc;
}
// invstd, and the new running statistics (unbiased variance, as PyTorch); rm == 0 pointer means no running statistics
extern "C" __global__ void tt_bn_fin(const float* part, const float* mean, float* invstd, const float* rm, const float* rv, float* nrm, float* nrv,
                                     int C, int S, float cnt, float mom, float eps, int track) {
    int c = IDX; if (c >= C) return;
    float acc = 0.0f; for (int s = 0; s < S; s++) acc += part[c * S + s];
    float var = acc / cnt;
    invstd[c] = 1.0f / sqrtf(var + eps);
    if (track) { nrm[c] = (1.0f - mom) * rm[c] + mom * mean[c]; nrv[c] = (1.0f - mom) * rv[c] + mom * var * cnt / (cnt - 1.0f); }
}
extern "C" __global__ void tt_bn_apply(const float* x, float* y, const float* mean, const float* invstd, const float* w, const float* b, int N, int C, int HW) {
    int i = IDX; if (i >= N * C * HW) return;
    int c = (i / HW) % C;
    y[i] = (x[i] - mean[c]) * invstd[c] * w[c] + b[c];
}
// gradient of batch normalisation in training mode: part holds, per channel and slice, sum(dy) and sum(dy * xhat)
extern "C" __global__ void tt_bn_bsum(const float* dy, const float* x, const float* mean, const float* invstd, float* part, int N, int C, int HW, int S) {
    int i = IDX; if (i >= C * S) return;
    int s = i % S, c = i / S; float a0 = 0.0f, a1 = 0.0f, m = mean[c], is = invstd[c];
    for (int n = 0; n < N; n++) {
        long long o = ((long long)n * C + c) * HW;
        for (int e = s; e < HW; e += S) { float g = dy[o + e]; a0 += g; a1 += g * (x[o + e] - m) * is; }
    }
    part[2 * i] = a0; part[2 * i + 1] = a1;
}
extern "C" __global__ void tt_bn_bfin(const float* part, float* gw, float* gb, int C, int S) {
    int c = IDX; if (c >= C) return;
    float a0 = 0.0f, a1 = 0.0f;
    for (int s = 0; s < S; s++) { a0 += part[2 * (c * S + s)]; a1 += part[2 * (c * S + s) + 1]; }
    gb[c] = a0; gw[c] = a1;
}
extern "C" __global__ void tt_bn_bapply(const float* dy, const float* x, const float* mean, const float* invstd, const float* w, const float* gw, const float* gb,
                                        float* dx, int N, int C, int HW, float cnt) {
    int i = IDX; if (i >= N * C * HW) return;
    int c = (i / HW) % C;
    float xh = (x[i] - mean[c]) * invstd[c];
    dx[i] = w[c] * invstd[c] / cnt * (cnt * dy[i] - gb[c] - xh * gw[c]);
}
// gradient of nearest upsampling by s: every input value collects its s x s output values
extern "C" __global__ void tt_upsample_bwd(const float* dy, float* dx, int NC, int H, int W, int s) {
    int idx = IDX; if (idx >= NC * H * W) return;
    int ix = idx % W, iy = (idx / W) % H, c = idx / (W * H);
    const float* p = dy + ((long long)c * H * s + iy * s) * (W * s) + ix * s;
    float acc = 0.0f;
    for (int a = 0; a < s; a++) for (int b = 0; b < s; b++) acc += p[a * W * s + b];
    dx[idx] = acc;
}
// gradient of SiLU: dz = g * s * (1 + z * (1 - s)) with s = sigmoid(z)
extern "C" __global__ void tt_silu_bwd(const float* z, const float* g, float* dz, int n) {
    int i = IDX; if (i >= n) return;
    float v = z[i], s = 1.0f / (1.0f + expf(-v));
    dz[i] = g[i] * s * (1.0f + v * (1.0f - s));
}
// gradient of max pooling: an input value receives the gradient of every window whose first maximum it is
extern "C" __global__ void tt_maxpool_bwd(const float* x, const float* dy, float* dx, int NC, int H, int W, int OH, int OW, int k, int stride, int pad) {
    int idx = IDX; if (idx >= NC * H * W) return;
    int ix = idx % W, iy = (idx / W) % H, c = idx / (W * H);
    const float* xc = x + (long long)c * H * W; const float* dc = dy + (long long)c * OH * OW;
    float acc = 0.0f;
    for (int oy = 0; oy < OH; oy++) {
        int y0 = oy * stride - pad; if (iy < y0 || iy >= y0 + k) continue;
        for (int ox = 0; ox < OW; ox++) {
            int x0 = ox * stride - pad; if (ix < x0 || ix >= x0 + k) continue;
            float m = -3.4e38f; int by = -1, bx = -1;
            for (int ky = 0; ky < k; ky++) {
                int yy = y0 + ky; if (yy < 0 || yy >= H) continue;
                for (int kx = 0; kx < k; kx++) {
                    int xx = x0 + kx; if (xx < 0 || xx >= W) continue;
                    float v = xc[yy * W + xx];
                    if (v > m) { m = v; by = yy; bx = xx; }
                }
            }
            if (by == iy && bx == ix) acc += dc[oy * OW + ox];
        }
    }
    dx[idx] = acc;
}
// general convolution, one thread per output value (used where the row-tiled kernel does not apply)
extern "C" __global__ void tt_conv(const float* x, const float* w, const float* b, float* y, int N, int C, int H, int W, int K, int OH, int OW,
                                   int kh, int kw, int sh, int sw, int ph, int pw) {
    int idx = IDX; if (idx >= N * K * OH * OW) return;
    int ox = idx % OW, oy = (idx / OW) % OH, k = (idx / (OW * OH)) % K, n = idx / (OW * OH * K);
    float acc = b[k];
    const float* wk = w + (long long)k * C * kh * kw;
    const float* xn = x + (long long)n * C * H * W;
    for (int c = 0; c < C; c++)
        for (int ky = 0; ky < kh; ky++) {
            int iy = oy * sh - ph + ky; if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < kw; kx++) {
                int ix = ox * sw - pw + kx; if (ix < 0 || ix >= W) continue;
                acc += xn[(c * H + iy) * W + ix] * wk[(c * kh + ky) * kw + kx];
            }
        }
    y[idx] = acc;
}
"""

# Row-tiled convolution with the sizes of one layer as constants. A thread owns four output channels by four
# pixels of one output row, keeps the 16 sums in registers, and reads each input row segment once per input
# channel and kernel row. Threads are ordered channel-major, so a wave shares its weights and reads consecutive
# input values. The weights are repacked on the host as [K/4][C][kh][kw][4]. Row ends are masked.
CONV = """
extern "C" __global__ void %(name)s(const float* x, const float* w, const float* b, float* y) {
    const int N = %(N)d, C = %(C)d, H = %(H)d, W = %(W)d, K = %(K)d, OH = %(OH)d, OW = %(OW)d, KH = %(kh)d, KW = %(kw)d, S = %(s)d, PAD = %(p)d;
    const int NT = (OW + 3) / 4, Q = OH * NT, R = 3 * S + KW, P = OH * OW, J = C * KH * KW * 4, K4 = K / 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= N * K4 * Q) return;
    int q = idx %% Q, k0 = ((idx / Q) %% K4) * 4, n = idx / (Q * K4), oy = q / NT, ox = (q %% NT) * 4;
    if (ox > OW - 4) ox = OW - 4;
    float a[4][4];
    for (int i = 0; i < 4; i++) for (int j = 0; j < 4; j++) a[i][j] = b[k0 + j];
    int iyb = oy * S - PAD, ixb = ox * S - PAD;
    bool ok[R];
    for (int i = 0; i < R; i++) ok[i] = ixb + i >= 0 && ixb + i < W;
    const float* wk = w + (k0 / 4) * J;
    const float* xn = x + n * (C * H * W);
    for (int c = 0; c < C; c++) {
        for (int ky = 0; ky < KH; ky++) {
            int iy = iyb + ky;
            if (iy < 0 || iy >= H) continue;
            const float* xr = xn + (c * H + iy) * W + ixb;
            float r[R];
            for (int i = 0; i < R; i++) { float v = xr[i]; r[i] = ok[i] ? v : 0.0f; }
            for (int kx = 0; kx < KW; kx++) {
                const float* wv = wk + ((c * KH + ky) * KW + kx) * 4;
                for (int j = 0; j < 4; j++) {
                    // RAW: the weights in PyTorch's own layout [K][C][kh][kw], used in training where they change every step
                    float ww = %(raw)d ? w[(k0 + j) * (J / 4) + (c * KH + ky) * KW + kx] : wv[j];
                    for (int i = 0; i < 4; i++) a[i][j] += r[kx + i * S] * ww;
                }
            }
        }
    }
    for (int j = 0; j < 4; j++)
        for (int i = 0; i < 4; i++) {
            float v = a[i][j];
            if (%(act)d == 1) v = v / (1.0f + expf(-v));
            if (%(act)d == 2) v = v > 0.0f ? v : 0.0f;
            y[(n * K + k0 + j) * P + oy * OW + ox + i] = v;
        }
}
"""

class _Pending:
    """the outputs of one call that are still in device memory (kept alive only by the tuple that was returned)"""

    def __init__(self, thunks):
        self.thunks, self.vals, self.done = thunks, [None] * len(thunks), [False] * len(thunks)

    def get(self, i):
        if not self.done[i]: self.vals[i] = self.thunks[i](); self.done[i] = True
        return self.vals[i]

    def resolve(self):
        return tuple(self.get(i) for i in range(len(self.thunks)))


class LazyTuple(tuple):
    """a tuple of outputs whose elements are copied from device memory when they are first read"""

    def __new__(cls, thunks):
        self = super().__new__(cls, thunks)
        self._p = _Pending(thunks)
        return self

    def __getitem__(self, i):
        if isinstance(i, slice): return tuple(self._p.get(k) for k in range(*i.indices(len(self))))
        return self._p.get(range(len(self))[i])

    def __iter__(self): return iter(self._p.resolve())
    def __repr__(self): return repr(self._p.resolve())
    def __eq__(self, other): return self._p.resolve() == other
    def __hash__(self): return id(self)


_driver = None
def driver():
    global _driver
    if _driver is None: _driver = Driver()
    return _driver


# ---- graph compilation ----------------------------------------------------------------------------------------
class Slot:
    """the value of one graph node: a device buffer, a host object, or both"""
    __slots__ = ("dev", "host", "on_dev", "on_host", "items", "shape", "const", "resident", "ph")

    def __init__(self):
        self.dev = self.host = self.items = self.shape = None
        self.on_dev = self.on_host = False
        self.const = False                    # a value that does not depend on the inputs of the graph
        self.resident = False                 # saved for the gradient graph, which reads it from device memory
        self.ph = None                        # the stand-in tensor handed to PyTorch for a resident value


def _shape(node):
    v = node.meta.get("val")
    return tuple(v.shape) if isinstance(v, torch.Tensor) and v.dtype == torch.float32 else None


UNARY = {"aten.sigmoid.default": 0, "aten.silu.default": 1, "aten.relu.default": 2}
BINARY = {"aten.add.Tensor": 0, "aten.sub.Tensor": 1, "aten.mul.Tensor": 2, "aten.div.Tensor": 3}
PURE_SOURCES = {"aten.arange.default", "aten.arange.start", "aten.arange.start_step", "aten.zeros.default", "aten.ones.default", "aten.full.default"}
SCALAR = {"aten.add.Scalar": (0, 0), "aten.sub.Scalar": (1, 0), "aten.mul.Scalar": (2, 0), "aten.div.Scalar": (3, 0), "aten.rsub.Scalar": (1, 1)}
VIEWS = {"aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.unsqueeze.default", "aten.squeeze.dim", "aten.flatten.using_ints",
         "aten.view_copy.default", "aten.unsqueeze_copy.default", "aten.squeeze_copy.dim"}
SPLITS = {"aten.split.Tensor", "aten.split_with_sizes.default", "aten.split_copy.Tensor", "aten.split_with_sizes_copy.default"}
BN = "aten._native_batch_norm_legit_no_training.default"


_fw_last = None       # the forward graph compiled last, for pairing with its gradient graph


def compile_fx(gm, example_inputs, lazy_ok=False, role=None):
    """compile one graph; PyTorch calls this while its shape-only tensor mode is active, which must not touch the
    constants that are computed and uploaded here"""
    from torch.fx.experimental.proxy_tensor import maybe_disable_fake_tensor_mode
    with maybe_disable_fake_tensor_mode():
        return _compile_fx(gm, example_inputs, lazy_ok, role)


def _compile_fx(gm, example_inputs, lazy_ok=False, role=None):
    """turn one graph into a callable: device kernels where they exist, PyTorch on the CPU elsewhere"""
    global _fw_last
    drv = driver()
    from torch.fx import Node
    nodes = list(gm.graph.nodes)
    env, launches, folds = {}, [], []

    class Steps(list):
        """the step list; with TELLUDA_TORCH_PROFILE every step is timed under the label of what it does"""
        label = "launch"
        def append(self, f):
            if PROFILE:
                import time
                lab = self.label
                def timed(f=f, lab=lab):
                    t0 = time.perf_counter(); f()
                    if lab == "launches": drv.ck(drv.cu.cuCtxSynchronize(), "cuCtxSynchronize")
                    profile[lab] = profile.get(lab, 0.0) + time.perf_counter() - t0
                list.append(self, timed)
            else: list.append(self, f)
    steps = Steps()
    count = {"device": 0, "host": 0, "fused": 0}
    host_kinds = {}
    conv_src, conv_names = [], []

    def flush():
        """close the current run of launches; convolution launches are bound to their kernels at the first call"""
        if launches:
            batch = list(launches); launches.clear()
            if os.environ.get("TELLUDA_TORCH_PROFILE") == "2":       # one step per launch, labelled by kernel family
                inv = {v.value: k for k, v in drv.funcs.items()}
                for e in batch:
                    def one(e=e, st={}):
                        if "r" not in st: st["r"] = [drv.call(e[0], e[1], *e[2], block=e[3]) if isinstance(e[0], str) else e]
                        drv.run(st["r"]); drv.ck(drv.cu.cuCtxSynchronize(), "cuCtxSynchronize")
                    steps.label = "kernel " + ("conv" if isinstance(e[0], str) else inv.get(e[0].value, "?")); steps.append(one)
                return
            state = {}
            def go():
                if "r" not in state: state["r"] = [drv.call(e[0], e[1], *e[2], block=e[3]) if isinstance(e[0], str) else e for e in batch]
                drv.run(state["r"])
            steps.label = "launches"; steps.append(go)

    def need_dev(s):
        """make sure the slot's value is in device memory before the launches that follow"""
        if s.on_dev: return s.dev
        if s.dev is None: s.dev = drv.alloc(s.shape)
        if s.const: drv.upload(s.host.float(), s.dev)       # a constant is uploaded once, now
        else:
            flush()
            steps.label = "upload"; steps.append(lambda: drv.upload(s.host, s.dev))
        s.on_dev = True
        return s.dev

    def need_host(s):
        if s.on_host: return
        flush()
        d = s.dev
        def down(): s.host = drv.download(d)
        steps.label = "download %s" % (s.shape,); steps.append(down); s.on_host = True

    # In-place concatenation: an input of a concatenation along the channel axis of one image is produced directly at
    # its offset in the concatenated buffer, so the concatenation itself copies nothing for that input.
    place, owned, placed, by_name = {}, {}, set(), {n.name: n for n in nodes}
    PLACEABLE = ("aten.convolution.default", "aten.cat.default", "aten.upsample_nearest2d") + tuple(UNARY) + tuple(BINARY)
    if INPLACE_CAT:
        for n in nodes:
            if n.op == "call_function" and str(n.target) == "aten.cat.default" and _shape(n) is not None:
                shp_ = _shape(n); ax_ = (n.args[1] if len(n.args) > 1 else n.kwargs.get("dim", 0)) % len(shp_)
                if int(np.prod(shp_[:ax_])) != 1: continue
                off = 0
                for tn in n.args[0]:
                    sh = _shape(tn)
                    if sh is None: break
                    src = tn
                    if src.op == "call_function" and src.target is operator.getitem and isinstance(src.args[0], Node): src = src.args[0]
                    kind = str(src.target) if src.op == "call_function" else ""
                    ok_ = kind.startswith(PLACEABLE) or kind in (BN, "aten.max_pool2d_with_indices.default")
                    if ok_ and tn.name not in place and list(n.args[0]).count(tn) == 1: place[tn.name] = (n.name, off)
                    off += int(np.prod(sh))

    def buf_for(name, shape):
        if name in place:
            cname, off = place[name]
            base = buf_for(cname, _shape(by_name[cname])); placed.add(name)
            return Dev(base.ptr + 4 * off, shape)
        if name not in owned: owned[name] = drv.alloc(shape)
        return owned[name]

    # Parameters of a training graph live in one device buffer. Each step the tensors that changed are copied into a
    # host staging buffer and the changed range is uploaded in one transfer; the gradient graph reads the same buffer.
    pdev, pa = {}, {"dev": None, "off": 0, "reg": [], "stage": None}
    pa_total = sum(int(np.prod(_shape(n))) for n in nodes if n.op == "placeholder" and _shape(n) is not None) if role in ("fw", "bw") else 0
    def sync_params():
        lo = hi = None
        for s, off, n, st_ in pa["reg"]:
            tt = s.host; key = (tt.data_ptr(), tt._version)
            if key != st_["key"]:
                pa["stage"][off:off + n] = tt.detach().reshape(-1); st_["key"] = key
                lo = off if lo is None else min(lo, off); hi = off + n if hi is None else max(hi, off + n)
        if lo is not None: drv.upload(pa["stage"][lo:hi], Dev(pa["dev"].ptr + 4 * lo, (hi - lo,)))

    def param_dev(node, shape, default):
        """a device copy of a host tensor that is an input of the graph, uploaded again only when the tensor has changed"""
        if not isinstance(node, Node):
            d = drv.alloc(shape); drv.upload(torch.full(shape, float(default)), d); return d
        s = env[node.name]
        if s.on_dev: return s.dev
        if node.name in pdev: return pdev[node.name]
        if node.name in pairedparam:
            pdev[node.name] = pairedparam[node.name]; return pdev[node.name]
        if node.op == "placeholder" and pa_total and _shape(node) is not None:
            if pa["dev"] is None:
                pa["dev"] = drv.alloc((pa_total,)); pa["stage"] = torch.empty(pa_total); folds.append(sync_params)
            n = int(np.prod(shape)); off = pa["off"]; pa["off"] += n
            pa["reg"].append((s, off, n, {"key": None}))
            pdev[node.name] = Dev(pa["dev"].ptr + 4 * off, shape); return pdev[node.name]
        d = pdev[node.name] = drv.alloc(shape); state = {"key": None}
        def sync(s=s, d=d, state=state):
            t = s.host; key = (t.data_ptr(), t._version)
            if key != state["key"]: drv.upload(t.detach(), d); state["key"] = key
        if node.op in ("placeholder", "get_attr"): folds.append(sync)
        else: flush(); steps.label = "upload"; steps.append(sync)
        return d

    def new_dev(node, value=None):
        """the output buffer of a device operation; `value` is the node under whose name the result is read"""
        s = Slot(); s.shape = _shape(node); s.dev = buf_for((value or node).name, s.shape); s.on_dev = True
        env[node.name] = s; count["device"] += 1
        return s

    def is_dev_tensor(a):
        return isinstance(a, Node) and a.name in env and env[a.name].shape is not None and env[a.name].items is None

    def live(n):
        """the users of a node whose own value is read by somebody"""
        return [u for u in n.users if u.op == "output" or len(u.users) > 0]

    def sole_user(n):
        u = live(n)
        return u[0] if len(u) == 1 else None

    def row_conv(node, tgt, shp):
        """can this convolution use the row-tiled kernel?"""
        a = node.args
        if not (tgt == "aten.convolution.default" and shp is not None and is_dev_tensor(a[0]) and isinstance(a[1], Node)): return False
        xs, ws = env[a[0].name].shape, _shape(a[1])
        st, pd, dl, tr, gr = a[3], a[4], a[5], a[6], a[8]
        return (len(xs) == 4 and ws is not None and not tr and gr == 1 and list(dl) == [1, 1] and st[0] == st[1] and pd[0] == pd[1]
                and ws[2] == ws[3] and ws[0] % 4 == 0 and shp[3] >= 4 and st[0] in (1, 2) and ws[2] <= 7)

    # The gradient graph receives the values that the forward graph saved for it. PyTorch passes them as host tensors,
    # but both graphs are executed here, so a saved value that the forward graph left in device memory is read from
    # there, and the forward graph is told that it need not copy that value to the host at all.
    paired, constpair, pairedparam = {}, {}, {}
    if role == "bw" and RESIDENT and _fw_last is not None:
        saved = [n for n in nodes if n.op == "placeholder" and not n.name.startswith("tangents")]
        outs = _fw_last["outs"]
        if len(saved) <= len(outs):
            lead = {id(s) for s in outs[:len(outs) - len(saved)] if s is not None}
            for n, s in zip(saved, outs[len(outs) - len(saved):]):
                if s is not None and s.items is None and s.dev is not None and s.on_dev and s.shape is not None and s.shape == _shape(n):
                    paired[n.name] = s
                    if id(s) not in lead: s.resident = True
                elif s is not None and s.items is None and s.const and s.on_host: constpair[n.name] = s.host   # e.g. index tensors
                elif s is not None and id(s) in _fw_last["pdev"]: pairedparam[n.name] = _fw_last["pdev"][id(s)]  # a parameter

    # The gradient of SiLU arrives as seven element-wise operations, sigmoid(z), ones, 1 - s, z * (1 - s), + 1, s * (...)
    # and the product with the incoming gradient. The pattern is recognised and replaced by one kernel.
    silu_bwd, dead = {}, set()
    def tname(n): return str(n.target) if n.op == "call_function" else ""
    for sg in nodes:
        if tname(sg) != "aten.sigmoid.default" or not isinstance(sg.args[0], Node): continue
        z = sg.args[0]; us = list(sg.users)
        if len(us) != 3: continue
        el = [u for u in us if tname(u) == "aten.empty_like.default"]; sb = [u for u in us if tname(u) == "aten.sub.Tensor"]; m3 = [u for u in us if tname(u) == "aten.mul.Tensor"]
        if not (len(el) == len(sb) == len(m3) == 1): continue
        el, sb, m3 = el[0], sb[0], m3[0]
        fl = list(el.users)
        if len(fl) != 1 or tname(fl[0]) != "aten.fill.Scalar" or fl[0].args[1] != 1 or list(fl[0].users) != [sb] or sb.args[0] is not fl[0] or sb.args[1] is not sg: continue
        m2 = list(sb.users)
        if len(m2) != 1 or tname(m2[0]) != "aten.mul.Tensor" or set(m2[0].args) != {z, sb}: continue
        ad = list(m2[0].users)
        if len(ad) != 1 or tname(ad[0]) != "aten.add.Scalar" or ad[0].args[1] != 1 or list(ad[0].users) != [m3] or set(m3.args) != {sg, ad[0]}: continue
        m4 = list(m3.users)
        if len(m4) != 1 or tname(m4[0]) != "aten.mul.Tensor" or len(m4[0].args) != 2 or m3 not in m4[0].args: continue
        g = [x for x in m4[0].args if x is not m3]
        if len(g) != 1 or not isinstance(g[0], Node): continue
        silu_bwd[m4[0].name] = (z, g[0]); dead |= {sg.name, el.name, fl[0].name, sb.name, m2[0].name, ad[0].name, m3.name}

    def nearest_factor(index, small, big):
        """is this index list (None, None, rows, columns) nearest upsampling from shape `small` to shape `big`?"""
        if not (isinstance(index, (list, tuple)) and len(index) == 4 and index[0] is None and index[1] is None): return False
        ih, iw = index[2], index[3]
        if not (isinstance(ih, Node) and isinstance(iw, Node) and env[ih.name].const and env[iw.name].const): return False
        vh, vw = env[ih.name].host, env[iw.name].host
        if not (isinstance(vh, torch.Tensor) and isinstance(vw, torch.Tensor)) or len(small) != 4 or len(big) != 4: return False
        if small[2] == 0 or big[2] % small[2] or big[3] % small[3] or big[2] // small[2] != big[3] // small[3]: return False
        f = big[2] // small[2]
        return (vh.numel() == big[2] and vw.numel() == big[3] and torch.equal(vh.flatten().long(), torch.arange(big[2]) // f)
                and torch.equal(vw.flatten().long(), torch.arange(big[3]) // f))

    skip = {}
    for node in nodes:
        if node.name in dead: count["fused"] += 1; continue
        if node.name in silu_bwd and all(is_dev_tensor(v) for v in silu_bwd[node.name]) and _shape(node) is not None \
                and env[silu_bwd[node.name][0].name].shape == env[silu_bwd[node.name][1].name].shape == _shape(node):
            zz, gg = (need_dev(env[v.name]) for v in silu_bwd[node.name]); out = new_dev(node)
            launches.append(drv.call("tt_silu_bwd", out.dev.size, zz, gg, out.dev, out.dev.size)); continue
        if node.name in skip:
            env[node.name] = skip[node.name]; count["fused"] += 1
            continue
        if node.op == "placeholder":
            s = Slot(); s.on_host = True; s.shape = _shape(node); env[node.name] = s
            if node.name in paired: s.dev, s.on_dev, s.on_host = paired[node.name].dev, True, False
            if node.name in constpair: s.host, s.const = constpair[node.name], True
            continue
        if node.op == "get_attr":
            s = Slot(); s.on_host = True; s.host = getattr(gm, node.target); s.const = True; env[node.name] = s
            s.shape = tuple(s.host.shape) if isinstance(s.host, torch.Tensor) and s.host.dtype == torch.float32 else _shape(node)
            continue
        if node.op == "output": break
        if node.op == "call_function" and len(node.users) == 0: continue      # a value nobody reads
        tgt = str(node.target) if node.op == "call_function" else node.op
        a = node.args
        shp = _shape(node)
        done = False

        # aliases: an item of a device tuple, or a new shape of the same memory
        if node.target is operator.getitem and isinstance(a[0], Node) and env[a[0].name].items is not None:
            env[node.name] = env[a[0].name].items[a[1]]; done = True
        elif tgt in VIEWS and is_dev_tensor(a[0]) and env[a[0].name].on_dev and shp is not None:
            src = env[a[0].name]
            s = Slot(); s.shape = shp; s.dev = Dev(src.dev.ptr, shp); s.on_dev = True; env[node.name] = s; done = True

        elif row_conv(node, tgt, shp):
            xs, ws = env[a[0].name].shape, _shape(a[1])
            st, pd, dl, tr, gr = a[3], a[4], a[5], a[6], a[8]
            if True:
                # fuse a following batch normalisation (inference form) and activation into the convolution
                bn = act = None; last = node; actc = 0
                u = sole_user(node)
                if u is not None and str(u.target) == BN and u.args[0] is node:
                    g = live(u)
                    if len(g) == 1 and g[0].target is operator.getitem and g[0].args[1] == 0: bn, last = u, g[0]
                u = sole_user(last)
                if u is not None and str(u.target) in ("aten.silu.default", "aten.relu.default"):
                    act, actc = u, (1 if "silu" in str(u.target) else 2)
                N, Cc, H, W = xs; K, _, kh, kw = ws; OH, OW = shp[2], shp[3]
                raw = 1 if (role in ("fw", "bw") and bn is None and a[1].op == "placeholder") else 0
                geo = dict(N=N, C=Cc, H=H, W=W, K=K, OH=OH, OW=OW, kh=kh, kw=kw, s=st[0], p=pd[0], act=actc, raw=raw)
                name = "tc_" + hashlib.sha1(repr(sorted(geo.items())).encode()).hexdigest()[:12]
                if name not in conv_names: conv_names.append(name); conv_src.append(CONV % dict(geo, name=name))
                x = need_dev(env[a[0].name])
                out = new_dev(node, act or (last if bn is not None else node))
                if raw:
                    wd, bd = param_dev(a[1], ws, 0.0), param_dev(a[2], (K,), 0.0)
                    launches.append((name, N * (K // 4) * OH * ((OW + 3) // 4), (x, wd, bd, out.dev), 64))
                    if act is not None: skip[act.name] = out
                    continue
                wd, bd = drv.alloc((K * Cc * kh * kw,)), drv.alloc((K,))
                srcs = [env[a[1].name], env[a[2].name] if isinstance(a[2], Node) else None]
                if bn is not None: srcs += [env[t.name] if isinstance(t, Node) else None for t in bn.args[1:5]]
                eps = bn.args[6] if bn is not None else 0.0
                for s in srcs:
                    if s is not None: need_host(s)
                state = {"key": None}
                def fold(srcs=srcs, wd=wd, bd=bd, state=state, eps=eps, has_bn=bn is not None, K=K, Cc=Cc, kh=kh, kw=kw):
                    # the weights are inputs of the graph: fold and upload them again only when one has changed
                    ts = [s.host if s is not None else None for s in srcs]
                    key = tuple((t.data_ptr(), t._version) if t is not None else None for t in ts)
                    if key == state["key"]: return
                    w = ts[0].detach(); b = ts[1].detach() if ts[1] is not None else torch.zeros(K)
                    if has_bn:
                        gamma = ts[2].detach() if ts[2] is not None else torch.ones(K)
                        beta = ts[3].detach() if ts[3] is not None else torch.zeros(K)
                        sc = gamma / torch.sqrt(ts[5].detach() + eps)
                        w = w * sc.view(-1, 1, 1, 1); b = (b - ts[4].detach()) * sc + beta
                    drv.upload(w.reshape(K // 4, 4, Cc, kh, kw).permute(0, 2, 3, 4, 1).contiguous(), wd)
                    drv.upload(b.contiguous(), bd)
                    state["key"] = key
                src_nodes = [a[1]] + ([a[2]] if isinstance(a[2], Node) else []) + ([t for t in bn.args[1:5] if isinstance(t, Node)] if bn is not None else [])
                if all(n.op in ("placeholder", "get_attr") for n in src_nodes): folds.append(fold)   # graph inputs: fold before all launches
                else: flush(); steps.append(fold)                                                 # computed inside the graph
                launches.append((name, N * (K // 4) * OH * ((OW + 3) // 4), (x, wd, bd, out.dev), 64))
                for extra in (bn, last if bn is not None else None, act):
                    if extra is not None: skip[extra.name] = out
                done = True

        elif tgt == "aten.convolution.default" and shp is not None and is_dev_tensor(a[0]) and env[a[0].name].on_dev and isinstance(a[1], Node) \
                and len(shp) == 4 and not a[6] and a[8] == 1 and list(a[5]) == [1, 1] and a[1].op in ("placeholder", "get_attr"):
            # a convolution outside the row-tiled form (few output channels, unequal strides): the general kernel
            xs, ws = env[a[0].name].shape, _shape(a[1])
            x = env[a[0].name].dev; out = new_dev(node)
            K, Cc, kh, kw = ws
            wd, bd = drv.alloc(ws), drv.alloc((K,))
            srcs = [env[a[1].name], env[a[2].name] if isinstance(a[2], Node) else None]
            state = {"key": None}
            def fold_plain(srcs=srcs, wd=wd, bd=bd, state=state, K=K):
                ts = [s.host if s is not None else None for s in srcs]
                key = tuple((t.data_ptr(), t._version) if t is not None else None for t in ts)
                if key == state["key"]: return
                drv.upload(ts[0].detach(), wd); drv.upload(ts[1].detach() if ts[1] is not None else torch.zeros(K), bd)
                state["key"] = key
            folds.append(fold_plain)
            launches.append(drv.call("tt_conv", out.dev.size, x, wd, bd, out.dev, xs[0], Cc, xs[2], xs[3], K, shp[2], shp[3], kh, kw, a[3][0], a[3][1], a[4][0], a[4][1]))
            done = True

        elif (tgt in BINARY or tgt in SCALAR) and shp is not None and is_dev_tensor(a[0]) and env[a[0].name].on_dev and isinstance(a[1], (int, float)) and not node.kwargs:
            op, rev = (BINARY[tgt], 0) if tgt in BINARY else SCALAR[tgt]
            x = env[a[0].name].dev; out = new_dev(node)
            launches.append(drv.call("tt_scalar", out.dev.size, x, out.dev, out.dev.size, op, float(a[1]), rev)); done = True

        elif tgt == "aten.empty_like.default" and shp is not None and all(str(u.target) == "aten.fill.Scalar" for u in node.users):
            s = Slot(); s.shape = shp; env[node.name] = s; done = True                     # only its shape is used

        elif tgt in ("aten.fill.Scalar", "aten.new_zeros.default", "aten.zeros_like.default", "aten.ones_like.default") and shp is not None:
            v = float(a[1]) if tgt == "aten.fill.Scalar" else (1.0 if "ones" in tgt else 0.0)
            out = new_dev(node)
            launches.append(drv.call("tt_fill", out.dev.size, out.dev, out.dev.size, v)); done = True

        elif tgt == "aten.clone.default" and is_dev_tensor(a[0]) and env[a[0].name].on_dev:
            env[node.name] = env[a[0].name]; done = True                                   # values are never changed in place

        elif tgt == "aten.slice.Tensor" and shp is not None and is_dev_tensor(a[0]) and env[a[0].name].on_dev and (len(a) < 5 or a[4] == 1):
            src = env[a[0].name]; xs = src.shape; ax = (a[1] if len(a) > 1 else 0) % len(xs)
            st0 = 0 if len(a) < 3 or a[2] is None else (a[2] if a[2] >= 0 else a[2] + xs[ax]); st0 = min(max(st0, 0), xs[ax])
            ln = shp[ax]; outer, tail = int(np.prod(xs[:ax])), int(np.prod(xs[ax + 1:]))
            if outer == 1:
                s = Slot(); s.shape = shp; s.on_dev = True; s.dev = Dev(src.dev.ptr + 4 * st0 * tail, shp); env[node.name] = s
            else:
                out = new_dev(node)
                launches.append(drv.call("tt_gather", out.dev.size, src.dev, out.dev, outer, xs[ax] * tail, ln * tail, st0 * tail))
            done = True

        elif tgt in BINARY and shp is not None and len(shp) <= 4 and is_dev_tensor(a[0]) and is_dev_tensor(a[1]) and not node.kwargs \
                and env[a[0].name].shape != env[a[1].name].shape and (env[a[0].name].on_dev or env[a[1].name].on_dev):
            pad4 = lambda s: (1,) * (4 - len(s)) + tuple(s)
            sa, sb = env[a[0].name].shape, env[a[1].name].shape
            x, y = need_dev(env[a[0].name]), need_dev(env[a[1].name]); out = new_dev(node)
            launches.append(drv.call("tt_bcast", out.dev.size, x, y, out.dev, *pad4(shp), *pad4(sa), *pad4(sb), BINARY[tgt])); done = True

        elif tgt in ("aten.transpose_copy.int", "aten.transpose.int", "aten.permute_copy.default", "aten.permute.default") and shp is not None \
                and len(shp) <= 4 and is_dev_tensor(a[0]) and env[a[0].name].on_dev:
            xs = env[a[0].name].shape; r = len(xs)
            if "transpose" in tgt:
                perm = list(range(r)); d0, d1 = a[1] % r, a[2] % r; perm[d0], perm[d1] = perm[d1], perm[d0]
            else: perm = [d % r for d in a[1]]
            xs4 = (1,) * (4 - r) + tuple(xs); perm4 = list(range(4 - r)) + [d + 4 - r for d in perm]
            x = env[a[0].name].dev; out = new_dev(node)
            launches.append(drv.call("tt_permute", out.dev.size, x, out.dev, *xs4, *perm4)); done = True

        elif tgt == "aten._softmax.default" and shp is not None and is_dev_tensor(a[0]) and env[a[0].name].on_dev:
            ax = a[1] % len(shp); outer, inner = int(np.prod(shp[:ax])), int(np.prod(shp[ax + 1:]))
            x = env[a[0].name].dev; out = new_dev(node)
            launches.append(drv.call("tt_softmax", outer * inner, x, out.dev, outer, shp[ax], inner)); done = True

        elif tgt == "aten._native_batch_norm_legit_functional.default" and is_dev_tensor(a[0]) and len(env[a[0].name].shape) >= 2 and a[5] is True:
            xs = env[a[0].name].shape; N, Cc = xs[0], xs[1]; HW = int(np.prod(xs[2:])); S = min(HW, max(64, (16384 // Cc) // 64 * 64)); cnt = float(N * HW)
            x = need_dev(env[a[0].name])
            g0 = [u for u in live(node) if u.target is operator.getitem and u.args[1] == 0]
            y = Slot(); y.shape = xs; y.on_dev = True; y.dev = buf_for(g0[0].name if len(g0) == 1 else node.name, xs)
            vec = lambda: (lambda s: (setattr(s, "shape", (Cc,)), setattr(s, "dev", drv.alloc((Cc,))), setattr(s, "on_dev", True), s)[-1])(Slot())
            mean, invstd, nrm, nrv = vec(), vec(), vec(), vec()
            track = isinstance(a[3], Node) and isinstance(a[4], Node)
            wd, bd = param_dev(a[1], (Cc,), 1.0), param_dev(a[2], (Cc,), 0.0)
            rm, rv = (param_dev(a[3], (Cc,), 0.0), param_dev(a[4], (Cc,), 1.0)) if track else (mean.dev, mean.dev)
            part = drv.alloc((Cc * S,))
            launches.append(drv.call("tt_bn_sum", Cc * S, x, part, N, Cc, HW, S, block=64))
            launches.append(drv.call("tt_bn_mean", Cc, part, mean.dev, Cc, S, cnt))
            launches.append(drv.call("tt_bn_sq", Cc * S, x, mean.dev, part, N, Cc, HW, S, block=64))
            launches.append(drv.call("tt_bn_fin", Cc, part, mean.dev, invstd.dev, rm, rv, nrm.dev, nrv.dev, Cc, S, cnt, float(a[6]), float(a[7]), 1 if track else 0))
            launches.append(drv.call("tt_bn_apply", y.dev.size, x, y.dev, mean.dev, invstd.dev, wd, bd, N, Cc, HW))
            holder = Slot(); holder.items = [y, mean, invstd, nrm if track else None, nrv if track else None]
            env[node.name] = holder; count["device"] += 1; done = True

        elif tgt == "aten.native_batch_norm_backward.default" and a[7] is True and all(is_dev_tensor(a[k]) for k in (0, 1, 5, 6)) and len(env[a[1].name].shape) >= 2:
            xs = env[a[1].name].shape; N, Cc = xs[0], xs[1]; HW = int(np.prod(xs[2:])); S = min(HW, max(64, (16384 // Cc) // 64 * 64)); cnt = float(N * HW)
            dy, x, mean, invstd = (need_dev(env[a[k].name]) for k in (0, 1, 5, 6))
            wd = param_dev(a[2], (Cc,), 1.0)
            dx = Slot(); dx.shape = xs; dx.on_dev = True; dx.dev = drv.alloc(xs)
            gw = Slot(); gw.shape = (Cc,); gw.on_dev = True; gw.dev = drv.alloc((Cc,))
            gb = Slot(); gb.shape = (Cc,); gb.on_dev = True; gb.dev = drv.alloc((Cc,))
            part = drv.alloc((Cc * S * 2,))
            launches.append(drv.call("tt_bn_bsum", Cc * S, dy, x, mean, invstd, part, N, Cc, HW, S, block=64))
            launches.append(drv.call("tt_bn_bfin", Cc, part, gw.dev, gb.dev, Cc, S))
            launches.append(drv.call("tt_bn_bapply", dx.dev.size, dy, x, mean, invstd, wd, gw.dev, gb.dev, dx.dev, N, Cc, HW, cnt))
            holder = Slot(); holder.items = [dx, gw, gb]; env[node.name] = holder; count["device"] += 1; done = True

        elif tgt == "aten.convolution_backward.default" and is_dev_tensor(a[0]) and is_dev_tensor(a[1]) and isinstance(a[2], Node) and _shape(a[2]) is not None \
                and len(env[a[1].name].shape) == 4 and not a[7] and a[9] == 1 and list(a[6]) == [1, 1] and a[4][0] == a[4][1] and a[5][0] == a[5][1] \
                and _shape(a[2])[2] == _shape(a[2])[3]:
            drv.need_grad_kernels()
            xs, ws, ds = env[a[1].name].shape, _shape(a[2]), env[a[0].name].shape
            N, Cc, H, W = xs; K, _, kh, kw = ws; OH, OW = ds[2], ds[3]; st, pad = a[4][0], a[5][0]; mask = list(a[10])
            dz = need_dev(env[a[0].name])
            geo = (N, Cc, H, W, K, OH, OW, kh, kw, st, pad); J = Cc * kh * kw; R = N * OH
            items = [None, None, None]
            if mask[1]:
                x = need_dev(env[a[1].name])
                gw = Slot(); gw.shape = ws; gw.on_dev = True; gw.dev = drv.alloc(ws); items[1] = gw
                if kh == 3 and K % 4 == 0 and st in (1, 2):
                    part = drv.alloc((K * J * OW,))
                    launches.append(drv.call(f"conv_bwd_wt3{st}", (K // 4) * Cc * OW, x, dz, part, N, Cc, H, W, K, OH, OW, pad, -OW, block=64))
                    launches.append(drv.call("reduce_s", K * J, part, gw.dev, K * J, OW))
                elif kh == 1 and st == 1 and pad == 0 and K % 4 == 0 and Cc % 4 == 0:
                    part = drv.alloc((K * J * OW,))
                    launches.append(drv.call("conv_bwd_wt11", (K // 4) * (Cc // 4) * OW, x, dz, part, N, Cc, H, W, K, OH, OW, pad, -OW, block=64))
                    launches.append(drv.call("reduce_s", K * J, part, gw.dev, K * J, OW))
                else:
                    nth = ((K + 3) // 4) * J; S = max(1, min(R, 4096 // nth))
                    if S == 1: launches.append(drv.call("conv_bwd_wp", nth, x, dz, gw.dev, *geo, 1))
                    else:
                        part = drv.alloc((K * J * S,))
                        launches.append(drv.call("conv_bwd_wp", nth * S, x, dz, part, *geo, S))
                        launches.append(drv.call("reduce_s", K * J, part, gw.dev, K * J, S))
            if mask[2]:
                gb = Slot(); gb.shape = (K,); gb.on_dev = True; gb.dev = drv.alloc((K,)); items[2] = gb
                Sb = max(1, min(R, 4096 // K)); pb = drv.alloc((K * Sb,))
                launches.append(drv.call("conv_bwd_bp", K * Sb, dz, pb, N, K, OH, OW, Sb))
                launches.append(drv.call("reduce_s", K, pb, gb.dev, K, Sb))
            if mask[0]:
                wraw = param_dev(a[2], ws, 0.0)
                dx = Slot(); dx.shape = xs; dx.on_dev = True; dx.dev = drv.alloc(xs); items[0] = dx
                if st == 1 and kh in (1, 3) and Cc % 4 == 0 and W >= 4:
                    launches.append(drv.call(f"conv_bwd_xr{kh}", N * (Cc // 4) * H * ((W + 3) // 4), dz, wraw, dx.dev, N, Cc, H, W, K, OH, OW, pad, block=64))
                elif st == 2 and kh == 3 and pad == 1 and Cc % 4 == 0 and W % 4 == 0 and H % 2 == 0:
                    launches.append(drv.call("conv_bwd_xr32", N * (Cc // 4) * H * (W // 4), dz, wraw, dx.dev, N, Cc, H, W, K, OH, OW, pad, block=64))
                else:
                    launches.append(drv.call("conv_bwd_x4", N * ((Cc + 3) // 4) * H * W, dz, wraw, dx.dev, *geo))
            holder = Slot(); holder.items = items; env[node.name] = holder; count["device"] += 1; done = True

        elif tgt == "aten.max_pool2d_with_indices_backward.default" and is_dev_tensor(a[0]) and is_dev_tensor(a[1]) and len(env[a[1].name].shape) == 4 \
                and a[2][0] == a[2][1] and list(a[5]) == [1, 1] and not a[6]:
            xs, ds = env[a[1].name].shape, env[a[0].name].shape
            k = a[2][0]; st = a[3][0] if a[3] else k; pad = a[4][0]
            dy, x = need_dev(env[a[0].name]), need_dev(env[a[1].name]); out = new_dev(node)
            launches.append(drv.call("tt_maxpool_bwd", out.dev.size, x, dy, out.dev, xs[0] * xs[1], xs[2], xs[3], ds[2], ds[3], k, st, pad)); done = True

        elif tgt in ("aten._unsafe_index.Tensor", "aten.index.Tensor") and shp is not None and len(shp) == 4 and is_dev_tensor(a[0]) \
                and nearest_factor(a[1], env[a[0].name].shape, shp):
            xs = env[a[0].name].shape; x = need_dev(env[a[0].name]); out = new_dev(node)
            launches.append(drv.call("tt_upsample", out.dev.size, x, out.dev, xs[0] * xs[1], xs[2], xs[3], shp[2] // xs[2])); done = True

        elif tgt in ("aten._unsafe_index_put.default", "aten.index_put.default") and shp is not None and len(shp) == 4 and len(a) > 3 and a[3] is True \
                and isinstance(a[0], Node) and tname(a[0]) in ("aten.new_zeros.default", "aten.zeros_like.default", "aten.zeros.default") \
                and is_dev_tensor(a[2]) and nearest_factor(a[1], shp, env[a[2].name].shape):
            dy = need_dev(env[a[2].name]); out = new_dev(node)
            launches.append(drv.call("tt_upsample_bwd", out.dev.size, dy, out.dev, shp[0] * shp[1], shp[2], shp[3], env[a[2].name].shape[2] // shp[2])); done = True

        elif tgt in UNARY and shp is not None and is_dev_tensor(a[0]):
            x = need_dev(env[a[0].name]); out = new_dev(node)
            launches.append(drv.call("tt_unary", out.dev.size, x, out.dev, out.dev.size, UNARY[tgt])); done = True

        elif tgt in BINARY and shp is not None and is_dev_tensor(a[0]) and is_dev_tensor(a[1]) and env[a[0].name].shape == env[a[1].name].shape == shp \
                and (env[a[0].name].on_dev or env[a[1].name].on_dev) and not node.kwargs:
            x, y = need_dev(env[a[0].name]), need_dev(env[a[1].name]); out = new_dev(node)
            launches.append(drv.call("tt_binary", out.dev.size, x, y, out.dev, out.dev.size, BINARY[tgt])); done = True

        elif tgt == "aten.cat.default" and shp is not None and all(is_dev_tensor(t) for t in a[0]) and any(env[t.name].on_dev for t in a[0]):
            ax = (a[1] if len(a) > 1 else node.kwargs.get("dim", 0)) % len(shp)
            ins = [need_dev(env[t.name]) for t in a[0]]; out = new_dev(node)
            outer, tail = int(np.prod(shp[:ax])), int(np.prod(shp[ax + 1:])); off = 0
            for tn, d in zip(a[0], ins):
                si = d.shape[ax] * tail
                if not (tn.name in placed and place[tn.name][0] == node.name and d.ptr == out.dev.ptr + 4 * off):   # else already there
                    launches.append(drv.call("tt_scatter", d.size, d, out.dev, outer, si, shp[ax] * tail, off))
                off += si
            done = True

        elif tgt in SPLITS and is_dev_tensor(a[0]) and env[a[0].name].on_dev:
            src = env[a[0].name]; xs = src.shape
            ax = (a[2] if len(a) > 2 else node.kwargs.get("dim", 0)) % len(xs)
            sizes = list(a[1]) if not isinstance(a[1], int) else [min(a[1], xs[ax] - i) for i in range(0, xs[ax], a[1])]
            outer, tail = int(np.prod(xs[:ax])), int(np.prod(xs[ax + 1:]))
            holder = Slot(); holder.items = []; st0 = 0
            for ln in sizes:
                s = Slot(); s.shape = xs[:ax] + (ln,) + xs[ax + 1:]; s.on_dev = True
                if outer == 1: s.dev = Dev(src.dev.ptr + 4 * st0 * tail, s.shape)          # contiguous range: a view
                else:
                    s.dev = drv.alloc(s.shape)
                    launches.append(drv.call("tt_gather", s.dev.size, src.dev, s.dev, outer, xs[ax] * tail, ln * tail, st0 * tail))
                holder.items.append(s); st0 += ln
            env[node.name] = holder; count["device"] += 1; done = True

        elif tgt == "aten.max_pool2d_with_indices.default" and is_dev_tensor(a[0]) and env[a[0].name].on_dev:
            xs = env[a[0].name].shape; k = a[1]; st = a[2] if len(a) > 2 and a[2] else k; pd = a[3] if len(a) > 3 else [0, 0]
            dl = a[4] if len(a) > 4 else [1, 1]; ceil = a[5] if len(a) > 5 else False
            users = [u for u in live(node) if not (u.target is operator.getitem and u.args[1] == 1)]
            want_idx = any(u.target is operator.getitem and u.args[1] == 1 for u in live(node))
            if want_idx and role != "fw": users = [None]      # real indices are needed: PyTorch computes this pooling
            if len(xs) == 4 and k[0] == k[1] and st[0] == st[1] and pd[0] == pd[1] and list(dl) == [1, 1] and not ceil \
                    and all(u is not None and u.target is operator.getitem and u.args[1] == 0 for u in users):
                OH, OW = (xs[2] + 2 * pd[0] - k[0]) // st[0] + 1, (xs[3] + 2 * pd[0] - k[0]) // st[0] + 1
                s = Slot(); s.shape = (xs[0], xs[1], OH, OW); s.on_dev = True
                s.dev = buf_for(users[0].name if len(users) == 1 else node.name, s.shape)
                launches.append(drv.call("tt_maxpool", s.dev.size, env[a[0].name].dev, s.dev, xs[0] * xs[1], xs[2], xs[3], k[0], st[0], pd[0], OH, OW))
                idx = None
                if want_idx:       # the gradient kernel finds the maxima again, so the saved indices are never read
                    idx = Slot(); idx.on_host = True; idx.const = True; idx.host = torch.zeros(s.shape, dtype=torch.int64)
                holder = Slot(); holder.items = [s, idx]; env[node.name] = holder; count["device"] += 1; done = True

        elif tgt.startswith("aten.upsample_nearest2d") and shp is not None and is_dev_tensor(a[0]) and env[a[0].name].on_dev:
            xs = env[a[0].name].shape
            if shp[2] % xs[2] == 0 and shp[3] % xs[3] == 0 and shp[2] // xs[2] == shp[3] // xs[3]:
                out = new_dev(node)
                launches.append(drv.call("tt_upsample", out.dev.size, env[a[0].name].dev, out.dev, xs[0] * xs[1], xs[2], xs[3], shp[2] // xs[2])); done = True

        if done: continue
        # everything else: PyTorch on the CPU
        count["host"] += 1; host_kinds[tgt] = host_kinds.get(tgt, 0) + 1
        used = []
        def collect(v):
            if isinstance(v, Node):
                s = env[v.name]
                if s.items is not None:
                    for it in s.items:
                        if it is not None: need_host(it)
                else: need_host(s)
                used.append(v)
            elif isinstance(v, (list, tuple)):
                for t in v: collect(t)
            elif isinstance(v, dict):
                for t in v.values(): collect(t)
        collect(node.args); collect(node.kwargs)
        out = Slot(); out.on_host = True; out.shape = shp; env[node.name] = out
        if all(env[v.name].const and env[v.name].items is None for v in used) and (used or tgt in PURE_SOURCES): out.const = True
        def val(v):
            if isinstance(v, Node):
                s = env[v.name]
                return tuple(it.host if it is not None else None for it in s.items) if s.items is not None else s.host
            if isinstance(v, (list, tuple)): return type(v)(val(t) for t in v)
            if isinstance(v, dict): return {k: val(t) for k, t in v.items()}
            return v
        if out.const:                    # computed once, here
            out.host = node.target(*val(node.args), **val(node.kwargs))
            if isinstance(out.host, torch.Tensor) and out.host.dtype == torch.float32: out.shape = tuple(out.host.shape)
            count["host"] -= 1; host_kinds[tgt] -= 1
            continue
        flush()
        def host_op(node=node, out=out):
            out.host = node.target(*val(node.args), **val(node.kwargs))
        steps.label = "host " + tgt; steps.append(host_op)

    # the convolution kernels of this graph are compiled together (their PTX is cached on disk)
    if conv_src: drv.compile("".join(conv_src), conv_names)
    out_node = next(n for n in nodes if n.op == "output")
    packs = []
    def want(v):
        if isinstance(v, Node):
            s = env[v.name]
            if s.items is not None or s.on_host: return
            if PACK and role in ("fw", "bw") and s.on_dev and s.shape is not None and (role == "bw" or s.dev.size <= 4096):
                if all(s is not q for q in packs): packs.append(s)        # copied to the host together, see below
                return
            if role == "fw":
                # decided at run time: a value that only the gradient graph reads stays in device memory
                flush(); d = s.dev
                def down(s=s, d=d):
                    if s.resident:
                        if s.ph is None: s.ph = torch.empty(s.shape)
                        s.host = s.ph
                    else: s.host = drv.download(d)
                steps.label = "download (output)"; steps.append(down); s.on_host = True
            else: need_host(s)
        elif isinstance(v, (list, tuple)):
            for t in v: want(t)
    struct = out_node.args[0]
    if role == "fw":
        _fw_last = {"outs": [env[v.name] if isinstance(v, Node) else None for v in (struct if isinstance(struct, (list, tuple)) else [struct])],
                    "pdev": {id(env[k]): d for k, d in pdev.items()}}
    # Lazy outputs: when the model returns a tuple that mixes tensors and containers (YOLO returns the detections and
    # a list of feature maps), each top-level element is copied to the host only when the caller reads it.
    lazy = LAZY and isinstance(struct, tuple) and any(isinstance(v, (list, tuple)) for v in struct) and lazy_ok
    if lazy:
        for v in struct:
            if isinstance(v, Node) and env[v.name].on_host: want(v)
    else: want(struct)
    if packs:
        # Many small outputs (running statistics, the gradients of all parameters) are gathered into one buffer on the
        # device and copied to the host in one transfer, where each output is a view of the copy.
        total = sum(s.dev.size for s in packs); arena = drv.alloc((total,)); off = 0; where = []
        for s in packs:
            n = s.dev.size
            launches.append(drv.call("tt_scatter", n, s.dev, Dev(arena.ptr + 4 * off, (n,)), 1, n, n, 0)); where.append((s, off, n)); off += n
        flush()
        def unpack(where=where, arena=arena):
            a = drv.download(arena)
            for s, off, n in where: s.host = a[off:off + n].view(s.shape)
        steps.label = "download (packed outputs)"; steps.append(unpack)
        for s in packs: s.on_host = True
    flush()
    phs = [env[n.name] for n in nodes if n.op == "placeholder"]

    def build(v):
        if isinstance(v, Node): return env[v.name].host
        if isinstance(v, (list, tuple)): return type(v)(build(t) for t in v)
        return v
    def fetch(v):
        """the host value of an output, downloading device values that were not planned for download"""
        if isinstance(v, Node):
            s = env[v.name]
            return s.host if s.on_host else drv.download(s.dev)
        if isinstance(v, (list, tuple)): return type(v)(fetch(t) for t in v)
        return v
    last = {"ref": None}
    if VERBOSE:
        print(f"telluda_torch: graph of {len(nodes)} nodes on {drv.device}: {count['device']} operations on the GPU, {count['fused']} fused into them, "
              f"{count['host']} on the CPU {dict(sorted(host_kinds.items(), key=lambda kv: -kv[1])[:KINDS])}; {len(conv_names)} convolution kernels")

    def run(*inputs):
        for s, t in zip(phs, inputs): s.host = t
        if PROFILE:
            import time
            t0 = time.perf_counter()
            for f in folds: f()
            profile["weights (fold and upload)"] = profile.get("weights (fold and upload)", 0.0) + time.perf_counter() - t0
        else:
            for f in folds: f()         # weights that changed since the last call are folded and uploaded first
        if lazy:
            prev = last["ref"]() if last["ref"] is not None else None
            if prev is not None: prev.resolve()          # an earlier result is still held: fetch it before its buffers are reused
        for st_ in steps: st_()
        if not lazy: return build(struct)
        out = LazyTuple([(lambda v=v: fetch(v)) for v in struct])
        last["ref"] = weakref.ref(out._p)
        return out
    return run


@register_backend
def telluda(gm, example_inputs):
    return aot_autograd(fw_compiler=compile_fx)(gm, example_inputs)


class Compiled:
    """A model behind the Telluda backend. The graph is captured by running the model once per input shape
    (as torch.jit.trace does), so data-dependent Python control flow is frozen at its first outcome."""

    def __init__(self, model):
        self.model, self.cache = model, {}

    def __call__(self, *args):
        key = (tuple(tuple(a.shape) if isinstance(a, torch.Tensor) else a for a in args), self.model.training, torch.is_grad_enabled())
        f = self.cache.get(key)
        if f is None: f = self.cache[key] = self.trace(args)
        return f(*args)

    def trace(self, args):
        m = self.model
        if torch.is_grad_enabled():
            # with gradients: PyTorch builds the forward and the backward graph, and both run through the backend
            from functorch.compile import aot_module
            from functools import partial
            return aot_module(m, fw_compiler=partial(compile_fx, role="fw"), bw_compiler=partial(compile_fx, role="bw"))
        # without gradients: the model is run once on the real inputs with recording tensors; parameters and buffers
        # are inputs of the graph, so later changes to them are seen
        from torch.fx.experimental.proxy_tensor import make_fx
        from torch.func import functionalize, functional_call
        names = [n for n, _ in m.named_parameters()] + [n for n, _ in m.named_buffers()]
        def fn(*flat): return functional_call(m, dict(zip(names, flat[:len(names)])), flat[len(names):])
        held = [p for _, p in m.named_parameters()] + [b for _, b in m.named_buffers()]   # the tensor objects, collected once
        state = lambda: held
        m(*args)        # one plain run first: modules that cache shape-dependent tensors (anchors) fill their caches
        gm = make_fx(functionalize(fn, remove="mutations_and_views"), tracing_mode="real")(*state(), *args)
        run = compile_fx(gm, None, lazy_ok=True)      # nothing but the caller reads these outputs
        return lambda *a: run(*state(), *a)

    def __getattr__(self, name):            # everything else (parameters, train, eval, ...) is the model's own
        return getattr(self.model, name)


def compile(model):
    """run `model` on the GPU through Telluda; the model object itself is not changed"""
    return Compiled(model)
