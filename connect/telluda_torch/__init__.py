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
BASE_NAMES = ["tt_unary", "tt_binary", "tt_maxpool", "tt_upsample", "tt_scatter", "tt_gather", "tt_scalar", "tt_bcast", "tt_permute", "tt_softmax", "tt_conv"]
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
                    float ww = wv[j];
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
    __slots__ = ("dev", "host", "on_dev", "on_host", "items", "shape", "const")

    def __init__(self):
        self.dev = self.host = self.items = self.shape = None
        self.on_dev = self.on_host = False
        self.const = False                    # a value that does not depend on the inputs of the graph


def _shape(node):
    v = node.meta.get("val")
    return tuple(v.shape) if isinstance(v, torch.Tensor) and v.dtype == torch.float32 else None


UNARY = {"aten.sigmoid.default": 0, "aten.silu.default": 1, "aten.relu.default": 2}
BINARY = {"aten.add.Tensor": 0, "aten.sub.Tensor": 1, "aten.mul.Tensor": 2, "aten.div.Tensor": 3}
VIEWS = {"aten.view.default", "aten._unsafe_view.default", "aten.reshape.default", "aten.unsqueeze.default", "aten.squeeze.dim", "aten.flatten.using_ints",
         "aten.view_copy.default", "aten.unsqueeze_copy.default", "aten.squeeze_copy.dim"}
SPLITS = {"aten.split.Tensor", "aten.split_with_sizes.default", "aten.split_copy.Tensor", "aten.split_with_sizes_copy.default"}
BN = "aten._native_batch_norm_legit_no_training.default"


def compile_fx(gm, example_inputs, lazy_ok=False):
    """turn one graph into a callable: device kernels where they exist, PyTorch on the CPU elsewhere"""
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

    skip = {}
    for node in nodes:
        if node.name in skip:
            env[node.name] = skip[node.name]; count["fused"] += 1
            continue
        if node.op == "placeholder":
            s = Slot(); s.on_host = True; s.shape = _shape(node); env[node.name] = s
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
                geo = dict(N=N, C=Cc, H=H, W=W, K=K, OH=OH, OW=OW, kh=kh, kw=kw, s=st[0], p=pd[0], act=actc)
                name = "tc_" + hashlib.sha1(repr(sorted(geo.items())).encode()).hexdigest()[:12]
                if name not in conv_names: conv_names.append(name); conv_src.append(CONV % dict(geo, name=name))
                x = need_dev(env[a[0].name])
                out = new_dev(node, act or (last if bn is not None else node))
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

        elif tgt in BINARY and shp is not None and is_dev_tensor(a[0]) and env[a[0].name].on_dev and isinstance(a[1], (int, float)) and not node.kwargs:
            x = env[a[0].name].dev; out = new_dev(node)
            launches.append(drv.call("tt_scalar", out.dev.size, x, out.dev, out.dev.size, BINARY[tgt], float(a[1]), 0)); done = True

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
            users = live(node)
            if len(xs) == 4 and k[0] == k[1] and st[0] == st[1] and pd[0] == pd[1] and list(dl) == [1, 1] and not ceil \
                    and all(u.target is operator.getitem and u.args[1] == 0 for u in users):
                OH, OW = (xs[2] + 2 * pd[0] - k[0]) // st[0] + 1, (xs[3] + 2 * pd[0] - k[0]) // st[0] + 1
                s = Slot(); s.shape = (xs[0], xs[1], OH, OW); s.on_dev = True
                s.dev = buf_for(users[0].name if len(users) == 1 else node.name, s.shape)
                launches.append(drv.call("tt_maxpool", s.dev.size, env[a[0].name].dev, s.dev, xs[0] * xs[1], xs[2], xs[3], k[0], st[0], pd[0], OH, OW))
                holder = Slot(); holder.items = [s, None]; env[node.name] = holder; count["device"] += 1; done = True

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
        if used and all(env[v.name].const and env[v.name].items is None for v in used): out.const = True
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
    def want(v):
        if isinstance(v, Node):
            s = env[v.name]
            if s.items is None: need_host(s)
        elif isinstance(v, (list, tuple)):
            for t in v: want(t)
    struct = out_node.args[0]
    # Lazy outputs: when the model returns a tuple that mixes tensors and containers (YOLO returns the detections and
    # a list of feature maps), each top-level element is copied to the host only when the caller reads it.
    lazy = LAZY and isinstance(struct, tuple) and any(isinstance(v, (list, tuple)) for v in struct) and lazy_ok
    if lazy:
        for v in struct:
            if isinstance(v, Node) and env[v.name].on_host: want(v)
    else: want(struct)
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
              f"{count['host']} on the CPU {dict(sorted(host_kinds.items(), key=lambda kv: -kv[1])[:8])}; {len(conv_names)} convolution kernels")

    def run(*inputs):
        for s, t in zip(phs, inputs): s.host = t
        for f in folds: f()             # weights that changed since the last call are folded and uploaded first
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
            return aot_module(m, fw_compiler=compile_fx, bw_compiler=compile_fx)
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
