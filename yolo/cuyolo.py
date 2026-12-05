"""YOLOv8 inference on the CUDA driver API (no PyTorch at run time).

The network is read from an ONNX file; every operation is a CUDA C kernel from kernels.cu, compiled by
NVRTC and launched with cuLaunchKernel. On a Mac the two libraries are telluda, which runs the kernels on
the Metal GPU or on host cores; on an NVIDIA system they are libcuda and libnvrtc (CUYOLO_CUDA, CUYOLO_NVRTC).
"""
import ctypes as C, os, time, numpy as np, onnx
from onnx import numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT = os.path.join(HERE, "..", "target", "release", "libtelluda.dylib")


class Dev:
    """a tensor in device memory"""
    def __init__(self, ptr, shape):
        self.ptr, self.shape = ptr, tuple(int(s) for s in shape)
    @property
    def size(self): return int(np.prod(self.shape))


class Cuda:
    def __init__(self):
        self.cu = C.CDLL(os.environ.get("CUYOLO_CUDA", DEFAULT))
        self.rtc = C.CDLL(os.environ.get("CUYOLO_NVRTC", DEFAULT))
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
        self.funcs, self.launches = {}, 0

    def ck(self, r, what):
        if r != 0: raise RuntimeError(f"{what} failed with CUDA error {r}")

    def compile(self, src, names, cache=None):
        if cache and os.path.exists(cache):
            ptx = C.create_string_buffer(open(cache, "rb").read())
            return self.load(ptx, names)
        prog = C.c_void_p()
        self.ck(self.rtc.nvrtcCreateProgram(C.byref(prog), src.encode(), b"kernels.cu", 0, None, None), "nvrtcCreateProgram")
        if self.rtc.nvrtcCompileProgram(prog, 0, None) != 0:
            n = C.c_size_t(); self.rtc.nvrtcGetProgramLogSize(prog, C.byref(n))
            log = C.create_string_buffer(n.value); self.rtc.nvrtcGetProgramLog(prog, log)
            raise RuntimeError("NVRTC: " + log.value.decode())
        n = C.c_size_t(); self.rtc.nvrtcGetPTXSize(prog, C.byref(n))
        ptx = C.create_string_buffer(n.value); self.rtc.nvrtcGetPTX(prog, ptx)
        if cache: open(cache, "wb").write(ptx.raw)
        self.load(ptx, names)

    def load(self, ptx, names):
        mod = C.c_void_p()
        self.ck(self.cu.cuModuleLoadData(C.byref(mod), ptx), "cuModuleLoadData")
        for nm in names:
            f = C.c_void_p()
            self.ck(self.cu.cuModuleGetFunction(C.byref(f), mod, nm.encode()), "cuModuleGetFunction " + nm)
            self.funcs[nm] = f

    def alloc(self, shape):
        p = C.c_ulonglong()
        # 32 values of guard band on each side: the row-tiled convolution reads (and masks) a few values past a row end
        self.ck(self.cu.cuMemAlloc_v2(C.byref(p), max(4 * int(np.prod(shape)), 4) + 256), "cuMemAlloc")
        return Dev(p.value + 128, shape)

    def upload(self, a, into=None):
        a = np.ascontiguousarray(a, dtype=np.float32)
        d = into or self.alloc(a.shape)
        self.ck(self.cu.cuMemcpyHtoD_v2(d.ptr, a.ctypes.data, a.nbytes), "cuMemcpyHtoD")
        return d

    def download(self, d):
        a = np.empty(d.shape, dtype=np.float32)
        self.ck(self.cu.cuMemcpyDtoH_v2(a.ctypes.data, d.ptr, a.nbytes), "cuMemcpyDtoH")
        return a

    def launch(self, name, n, *args, block=256):
        """one thread per element, blocks of `block`; Dev -> pointer, int -> int, float -> float"""
        vals = [C.c_ulonglong(a.ptr) if isinstance(a, Dev) else (C.c_float(a) if isinstance(a, float) else C.c_int(int(a))) for a in args]
        params = (C.c_void_p * len(vals))(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])
        self.ck(self.cu.cuLaunchKernel(self.funcs[name], (int(n) + block - 1) // block, 1, 1, block, 1, 1, 0, None, params, None), "cuLaunchKernel " + name)
        self.launches += 1
        if self.tape is not None: self.tape.append((self.funcs[name], (int(n) + block - 1) // block, 1, block, 1, params, vals))

    def launch2d(self, name, gx, gy, bx, by, *args):
        """a two-dimensional grid of blocks of bx x by threads"""
        vals = [C.c_ulonglong(a.ptr) if isinstance(a, Dev) else (C.c_float(a) if isinstance(a, float) else C.c_int(int(a))) for a in args]
        params = (C.c_void_p * len(vals))(*[C.cast(C.pointer(v), C.c_void_p) for v in vals])
        self.ck(self.cu.cuLaunchKernel(self.funcs[name], int(gx), int(gy), 1, bx, by, 1, 0, None, params, None), "cuLaunchKernel " + name)
        self.launches += 1
        if self.tape is not None: self.tape.append((self.funcs[name], int(gx), int(gy), bx, by, params, vals))

    def replay(self, tape):
        """launch a recorded list again (same kernels, grids and arguments)"""
        f = self.cu.cuLaunchKernel
        for fn, gx, gy, bx, by, params, _ in tape:
            if f(fn, gx, gy, 1, bx, by, 1, 0, None, params, None) != 0: self.ck(1, "cuLaunchKernel (replay)")
        self.launches += len(tape)

    tape = None

    def sync(self): self.ck(self.cu.cuCtxSynchronize(), "cuCtxSynchronize")

    def router_stats(self):
        if not hasattr(self.cu, "telludaRouterStats"): return ""
        b = C.create_string_buffer(8192); self.cu.telludaRouterStats(b, 8192); return b.value.decode()


SPECIAL = os.environ.get("CUYOLO_SPECIAL", "1") == "1"   # constant-size 1x1 and 3x3 kernels
NOCOPY = os.environ.get("CUYOLO_NOCOPY", "1") == "1"     # concatenation without copies
REPLAY = os.environ.get("CUYOLO_REPLAY", "1") == "1"     # replay the recorded launch list once the network is settled
TACTICS = ["direct", "direct4", "direct8", "direct16", "tiled"]
CONV = os.environ.get("CUYOLO_CONV", "auto")       # "auto" (fastest per layer, measured), or one of TACTICS
# One kernel per convolution layer with the layer's sizes as compile-time constants (four output channels
# per thread). The compiler then unrolls the kernel-size loops and folds the index arithmetic.
SPEC = """
extern "C" __global__ void conv_s%(id)d(const float* x, const float* w, const float* b, float* y) {
    const int C = %(C)d, H = %(H)d, W = %(W)d, K = %(K)d, OH = %(OH)d, OW = %(OW)d, KH = %(kh)d, KW = %(kw)d, S = %(s)d, PAD = %(p)d;
    const int P = OH * OW, KHW = KH * KW, J = C * KHW;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= ((K + 3) / 4) * P) return;
    int ox = idx %% OW, oy = (idx / OW) %% OH, k0 = (idx / P) * 4;
    int k1 = k0 + 1 < K ? k0 + 1 : k0, k2 = k0 + 2 < K ? k0 + 2 : k0, k3 = k0 + 3 < K ? k0 + 3 : k0;
    const float *w0 = w + k0 * J, *w1 = w + k1 * J, *w2 = w + k2 * J, *w3 = w + k3 * J;
    float a0 = b[k0], a1 = b[k1], a2 = b[k2], a3 = b[k3];
    int iyb = oy * S - PAD, ixb = ox * S - PAD;
    for (int c = 0; c < C; c++) {
        const float* xc = x + c * (H * W);
        int jc = c * KHW;
        for (int ky = 0; ky < KH; ky++) {
            int iy = iyb + ky;
            if (iy < 0 || iy >= H) continue;
            for (int kx = 0; kx < KW; kx++) {
                int ix = ixb + kx;
                if (ix < 0 || ix >= W) continue;
                float v = xc[iy * W + ix];
                int j = jc + ky * KW + kx;
                a0 += v * w0[j]; a1 += v * w1[j]; a2 += v * w2[j]; a3 += v * w3[j];
            }
        }
    }
    if (%(act)d) { a0 = a0 / (1.0f + expf(-a0)); a1 = a1 / (1.0f + expf(-a1)); a2 = a2 / (1.0f + expf(-a2)); a3 = a3 / (1.0f + expf(-a3)); }
    int p = oy * OW + ox;
    y[k0 * P + p] = a0;
    if (k0 + 1 < K) y[(k0 + 1) * P + p] = a1;
    if (k0 + 2 < K) y[(k0 + 2) * P + p] = a2;
    if (k0 + 3 < K) y[(k0 + 3) * P + p] = a3;
}
"""
# Row-tiled kernel (one per layer, sizes as constants). A thread owns %(G)d output channels by 4 pixels of one output
# row. For each input channel and kernel row it reads the input row segment once and reuses it for every kernel
# column, pixel and output channel, so one input value is loaded per (4 * G * KW) / R products. Threads are
# ordered channel-major: a wave of threads shares its weights and reads consecutive input addresses. The weights
# are repacked on the host as [K/4][C][kh][kw][4]. Row ends are masked, so the reads may touch up to R values
# outside the tensor (the buffers carry a guard band).
ROW = """
extern "C" __global__ void conv_r%(G)d_%(id)d(const float* x, const float* w, const float* b, float* y) {
    const int C = %(C)d, H = %(H)d, W = %(W)d, K = %(K)d, OH = %(OH)d, OW = %(OW)d, KH = %(kh)d, KW = %(kw)d, S = %(s)d, PAD = %(p)d;
    const int G = %(G)d, NT = (OW + 3) / 4, Q = OH * NT, R = 3 * S + KW, P = OH * OW, J = C * KH * KW * 4;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= (K / G) * Q) return;
    int q = idx %% Q, k0 = (idx / Q) * G, oy = q / NT, ox = (q %% NT) * 4;
    if (ox > OW - 4) ox = OW - 4;
    float a[4][G];
    for (int i = 0; i < 4; i++) for (int j = 0; j < G; j++) a[i][j] = b[k0 + j];
    int iyb = oy * S - PAD, ixb = ox * S - PAD;
    bool ok[R];
    for (int i = 0; i < R; i++) ok[i] = ixb + i >= 0 && ixb + i < W;
    const float* wk = w + (k0 / 4) * J;
    for (int c = 0; c < C; c++) {
        for (int ky = 0; ky < KH; ky++) {
            int iy = iyb + ky;
            if (iy < 0 || iy >= H) continue;
            const float* xr = x + (c * H + iy) * W + ixb;
            float r[R];
            for (int i = 0; i < R; i++) { float v = xr[i]; r[i] = ok[i] ? v : 0.0f; }
            for (int kx = 0; kx < KW; kx++) {
                const float* wv = wk + ((c * KH + ky) * KW + kx) * 4;
                for (int g = 0; g < G / 4; g++)
                    for (int j = 0; j < 4; j++) {
                        float ww = wv[g * J + j];
                        for (int i = 0; i < 4; i++) a[i][g * 4 + j] += r[kx + i * S] * ww;
                    }
            }
        }
    }
    for (int j = 0; j < G; j++)
        for (int i = 0; i < 4; i++) {
            float v = a[i][j];
            if (%(act)d) v = v / (1.0f + expf(-v));
            y[(k0 + j) * P + oy * OW + ox + i] = v;
        }
}
"""
ROWS = [4, 8]
KERNELS = ["conv2d", "conv2d_k4", "conv2d_k8", "conv2d_k16", "conv2d_t", "conv2d_t1", "conv2d_t3", "sigmoid", "binary", "maxpool", "upsample", "scatter_axis", "gather_axis", "transpose4", "softmax"]


class Net:
    def __init__(self, path, cuda=None):
        self.cuda = cuda or Cuda()
        self.cuda.compile(open(os.path.join(HERE, "kernels.cu")).read(), KERNELS)
        g = onnx.load(path).graph
        self.nodes = list(g.node)
        self.inp, self.out = g.input[0].name, g.output[0].name
        self.const = {t.name: numpy_helper.to_array(t) for t in g.initializer}
        for n in self.nodes:
            if n.op_type == "Constant": self.const[n.output[0]] = numpy_helper.to_array(n.attribute[0].t)
        # fuse Conv -> Sigmoid -> Mul (SiLU) into the convolution kernel
        users = {}
        for n in self.nodes:
            for i in n.input: users.setdefault(i, []).append(n)
        self.fused, self.skip = {}, set()
        for n in self.nodes:
            if n.op_type != "Conv": continue
            u = users.get(n.output[0], [])
            if len(u) == 2 and {x.op_type for x in u} == {"Sigmoid", "Mul"}:
                sg = next(x for x in u if x.op_type == "Sigmoid"); ml = next(x for x in u if x.op_type == "Mul")
                if set(ml.input) == {n.output[0], sg.output[0]} and len(users.get(sg.output[0], [])) == 1:
                    self.fused[n.output[0]] = ml.output[0]; self.skip |= {id(sg), id(ml)}
        self.dev_const, self.bufs = {}, {}
        # per-layer choice of convolution kernel, measured on this device and cached next to the model
        self.plan, self.timing, self.plan_dirty = {}, {}, False
        self.conv_shape, self.spec, self.row, self.wrow = {}, {}, {}, {}
        self.tape = self.tape_out = None
        self.plan_path = os.path.splitext(path)[0] + ".plan.json"
        if CONV == "auto" and os.path.exists(self.plan_path) and not os.environ.get("CUYOLO_RETUNE"):
            import json
            d = json.load(open(self.plan_path))
            if d.get("device") == self.cuda.device: self.plan, self.timing = d["plan"], d.get("timing_ms", {})
        # filled after the first inference: tensor name -> (name of the concatenated tensor, element offset)
        self.place, self.owned, self.shapes = {}, set(), {}

    def build_spec(self):
        """engine building: compile shape-specialised kernels per convolution layer (PTX cached on disk)"""
        import hashlib
        names = sorted(self.conv_shape)
        src = "".join(SPEC % dict(self.conv_shape[n], id=i) for i, n in enumerate(names))
        fn = [f"conv_s{i}" for i in range(len(names))]
        self.row = {}
        for i, n in enumerate(names):
            s = self.conv_shape[n]
            for G in ROWS:
                if s["K"] % G == 0 and s["OW"] >= 4:
                    src += ROW % dict(s, id=i, G=G); fn.append(f"conv_r{G}_{i}"); self.row[(n, G)] = f"conv_r{G}_{i}"
        self.cuda.compile(src, fn, cache=os.path.join(HERE, ".ptx_" + hashlib.sha1(src.encode()).hexdigest()[:16]))
        self.spec = {n: f"conv_s{i}" for i, n in enumerate(names)}

    def conv(self, tactic, a, oname=None):
        """launch one convolution with the given implementation; `a` are the kernel arguments"""
        cu = self.cuda
        K, OH, OW, kh, kw = a[7], a[8], a[9], a[10], a[11]
        if tactic.startswith("row"):
            G = int(tactic[3:])
            if (oname, G) in self.row:
                return cu.launch(self.row[(oname, G)], (K // G) * OH * ((OW + 3) // 4), a[0], self.wrow[oname], a[2], a[3], block=64)
            tactic = "direct4"
        if tactic == "spec" and oname in self.spec: return cu.launch(self.spec[oname], ((K + 3) // 4) * OH * OW, *a[:4])
        if tactic == "spec": tactic = "direct4"            # first pass of a process: the specialised kernels are built after it
        if tactic == "direct": cu.launch("conv2d", K * OH * OW, *a)
        elif tactic == "direct4": cu.launch("conv2d_k4", ((K + 3) // 4) * OH * OW, *a)
        elif tactic == "direct8": cu.launch("conv2d_k8", ((K + 7) // 8) * OH * OW, *a)
        elif tactic == "direct16": cu.launch("conv2d_k16", ((K + 15) // 16) * OH * OW, *a)
        else: cu.launch2d({(1, 1): "conv2d_t1", (3, 3): "conv2d_t3"}.get((kh, kw), "conv2d_t") if SPECIAL else "conv2d_t", (OH * OW + 15) // 16, (K + 15) // 16, 16, 16, *a)

    def save_plan(self):
        if self.plan_dirty:
            import json
            json.dump({"device": self.cuda.device, "plan": self.plan, "timing_ms": self.timing}, open(self.plan_path, "w"), indent=1)
            self.plan_dirty = False

    def cdev(self, name, shape=None):
        """a constant on the device, broadcast to `shape` on the host first"""
        key = (name, shape)
        if key not in self.dev_const:
            a = self.const[name].astype(np.float32)
            self.dev_const[key] = self.cuda.upload(np.broadcast_to(a, shape) if shape else a)
        return self.dev_const[key]

    def buf(self, name, shape):
        self.owned.add(name)
        if name in self.place:                         # lives inside the buffer of a later concatenation
            host, off = self.place[name]
            base = self.buf(host, self.shapes[host])
            return Dev(base.ptr + 4 * off, shape)
        if name not in self.bufs or self.bufs[name].shape != tuple(shape): self.bufs[name] = self.cuda.alloc(shape)
        return self.bufs[name]

    def __call__(self, image):
        cu, T = self.cuda, {}
        self.bufs.setdefault("__in", cu.alloc(image.shape))
        T[self.inp] = cu.upload(image, self.bufs["__in"])
        if self.tape is not None:                      # engine replay: the launches of a settled network are fixed
            cu.replay(self.tape)
            return cu.download(self.tape_out)
        # record this pass when nothing can change any more: shapes, in-place concatenation and tactics are settled
        settled = REPLAY and bool(self.shapes) and bool(self.spec) and (CONV != "auto" or all(n in self.plan for n in self.conv_shape))
        if settled: cu.tape = []
        at = lambda n: {a.name: (list(a.ints) if a.ints else a.i) for a in n.attribute}
        for n in self.nodes:
            if id(n) in self.skip or n.op_type == "Constant": continue
            op, a, o = n.op_type, at(n), n.output[0]
            if op == "Conv":
                x, w = T[n.input[0]], self.const[n.input[1]]
                K, Cc, kh, kw = w.shape
                s, p = a["strides"][0], a["pads"][0]
                _, _, H, W = x.shape
                OH, OW = (H + 2 * p - kh) // s + 1, (W + 2 * p - kw) // s + 1
                act = o in self.fused
                oname = self.fused.get(o, o)
                y = self.buf(oname, (1, K, OH, OW))
                if len(n.input) < 3:                              # a convolution without bias gets a zero bias
                    self.const.setdefault(n.input[1] + ".zero_bias", np.zeros(K, np.float32))
                bias = n.input[2] if len(n.input) > 2 else n.input[1] + ".zero_bias"
                cargs = (x, self.cdev(n.input[1]), self.cdev(bias), y, Cc, H, W, K, OH, OW, kh, kw, s, p, 1 if act else 0)
                if K % 4 == 0 and oname not in self.wrow:   # weights for the row-tiled kernels: [K/4][C][kh][kw][4]
                    self.const[n.input[1] + ".r4"] = np.ascontiguousarray(w.reshape(K // 4, 4, Cc, kh, kw).transpose(0, 2, 3, 4, 1))
                    self.wrow[oname] = self.cdev(n.input[1] + ".r4")
                self.conv_shape[oname] = dict(C=Cc, H=H, W=W, K=K, OH=OH, OW=OW, kh=kh, kw=kw, s=s, p=p, act=1 if act else 0)
                tactic = CONV if CONV not in ("auto", "spec") else self.plan.get(oname)
                if CONV == "spec": tactic = "spec" if self.spec else "direct4"
                if CONV == "auto" and tactic is None and not self.spec:
                    tactic = "direct4"                      # first pass: shapes are still being collected
                elif CONV == "auto" and tactic is None:
                    # tactic selection: time every implementation of this layer on the device, keep the fastest
                    best = None
                    for tc in TACTICS + ["spec"] + [f"row{G}" for G in ROWS if (oname, G) in self.row]:
                        self.conv(tc, cargs, oname); cu.sync()
                        dt = 1e9                           # best of five batches of four: robust against a busy machine
                        for _ in range(5):
                            t0 = time.perf_counter()
                            for _ in range(4): self.conv(tc, cargs, oname)
                            cu.sync(); dt = min(dt, (time.perf_counter() - t0) / 4)
                        self.timing.setdefault(oname, {})[tc] = round(dt * 1e3, 3)
                        if best is None or dt < best[0]: best = (dt, tc)
                    tactic = self.plan[oname] = best[1]; self.plan_dirty = True
                self.conv(tactic, cargs, oname)
                T[oname] = y
            elif op == "Sigmoid":
                x = T[n.input[0]]; y = self.buf(o, x.shape)
                cu.launch("sigmoid", x.size, x, y, x.size); T[o] = y
            elif op in ("Add", "Sub", "Mul", "Div"):
                ia, ib = n.input
                shape = T[ia].shape if ia in T else T[ib].shape
                if ia in T and ib in T: assert T[ia].shape == T[ib].shape, (o, T[ia].shape, T[ib].shape)
                xa = T[ia] if ia in T else self.cdev(ia, shape)
                xb = T[ib] if ib in T else self.cdev(ib, shape)
                y = self.buf(o, shape)
                cu.launch("binary", y.size, xa, xb, y, y.size, ["Add", "Sub", "Mul", "Div"].index(op)); T[o] = y
            elif op == "MaxPool":
                x = T[n.input[0]]; _, Cc, H, W = x.shape
                k, s, p = a["kernel_shape"][0], a["strides"][0], a["pads"][0]
                OH, OW = (H + 2 * p - k) // s + 1, (W + 2 * p - k) // s + 1
                y = self.buf(o, (1, Cc, OH, OW))
                cu.launch("maxpool", y.size, x, y, Cc, H, W, k, s, p, OH, OW); T[o] = y
            elif op == "Resize":
                x = T[n.input[0]]; _, Cc, H, W = x.shape
                s = int(self.const[n.input[2]][2])
                y = self.buf(o, (1, Cc, H * s, W * s))
                cu.launch("upsample", y.size, x, y, Cc, H, W, s); T[o] = y
            elif op == "Concat":
                xs = [T[i] if i in T else self.cdev(i) for i in n.input]
                ax = a["axis"] % len(xs[0].shape)
                shape = list(xs[0].shape); shape[ax] = sum(x.shape[ax] for x in xs)
                y = self.buf(o, shape)
                outer, tail = int(np.prod(shape[:ax])), int(np.prod(shape[ax + 1:]))
                off = 0
                for i, x in zip(n.input, xs):
                    si = x.shape[ax] * tail
                    if self.place.get(i, (None,))[0] != o:    # already written in place otherwise
                        cu.launch("scatter_axis", x.size, x, y, outer, si, shape[ax] * tail, off)
                    off += si
                T[o] = y
            elif op in ("Split", "Slice"):
                x = T[n.input[0]]
                if op == "Split":
                    ax = a["axis"] % len(x.shape); parts = []; st = 0
                    for ln in a["split"]: parts.append((st, ln)); st += ln
                else:
                    ax = int(self.const[n.input[3]][0]) % len(x.shape)
                    st = int(self.const[n.input[1]][0]); en = min(int(self.const[n.input[2]][0]), x.shape[ax])
                    parts = [(st, en - st)]
                outer, tail = int(np.prod(x.shape[:ax])), int(np.prod(x.shape[ax + 1:]))
                for name, (st, ln) in zip(n.output, parts):
                    shape = list(x.shape); shape[ax] = ln
                    if outer == 1:                         # contiguous range: a view, no copy
                        T[name] = Dev(x.ptr + 4 * st * tail, shape); continue
                    y = self.buf(name, shape)
                    cu.launch("gather_axis", y.size, x, y, outer, x.shape[ax] * tail, ln * tail, st * tail); T[name] = y
            elif op == "Reshape":
                x = T[n.input[0]]
                tgt = [int(v) for v in self.const[n.input[1]]]
                tgt = [x.shape[i] if v == 0 else v for i, v in enumerate(tgt)]
                if -1 in tgt: tgt[tgt.index(-1)] = x.size // int(np.prod([v for v in tgt if v != -1]))
                T[o] = Dev(x.ptr, tgt)                      # same memory, new shape
            elif op == "Transpose":
                x = T[n.input[0]]; p = a["perm"]
                y = self.buf(o, [x.shape[k] for k in p])
                cu.launch("transpose4", y.size, x, y, *x.shape, *p); T[o] = y
            elif op == "Softmax":
                x = T[n.input[0]]; ax = a["axis"] % len(x.shape)
                outer, inner = int(np.prod(x.shape[:ax])), int(np.prod(x.shape[ax + 1:]))
                y = self.buf(o, x.shape)
                cu.launch("softmax", outer * inner, x, y, outer, x.shape[ax], inner); T[o] = y
            else:
                raise NotImplementedError(op)
        if CONV in ("auto", "spec") and not self.spec: self.build_spec()
        if NOCOPY and not self.shapes:
            # plan for the following inferences: an input of a concatenation that owns its buffer and is not
            # yet placed is produced directly at its offset in the concatenated buffer (one leading block only)
            self.shapes = {k: v.shape for k, v in T.items()}
            for n in self.nodes:
                if n.op_type != "Concat": continue
                o = n.output[0]; shape = self.shapes[o]; ax = at(n)["axis"] % len(shape)
                if int(np.prod(shape[:ax])) != 1: continue
                tail, off = int(np.prod(shape[ax + 1:])), 0
                for i in n.input:
                    if i in self.owned and i not in self.place and i in self.shapes and list(n.input).count(i) == 1:
                        self.place[i] = (o, off)
                    off += (self.shapes[i][ax] if i in self.shapes else self.const[i].shape[ax]) * tail
            self.bufs = {k: v for k, v in self.bufs.items() if k not in self.place}
        if settled: self.tape, self.tape_out, cu.tape = cu.tape, T[self.out], None
        return cu.download(T[self.out])


def letterbox(path, size=640):
    import cv2
    im = cv2.imread(path); h, w = im.shape[:2]; r = min(size / h, size / w)
    nh, nw = round(h * r), round(w * r)
    im = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_LINEAR)
    out = np.full((size, size, 3), 114, np.uint8); top, left = (size - nh) // 2, (size - nw) // 2
    out[top:top + nh, left:left + nw] = im
    return np.ascontiguousarray(out[:, :, ::-1].transpose(2, 0, 1)[None].astype(np.float32) / 255.0)


def detections(out, conf=0.25, iou=0.45):
    """(x1, y1, x2, y2, score, class) after class-wise non-maximum suppression, on the host"""
    p = out[0].T; sc = p[:, 4:].max(1); cl = p[:, 4:].argmax(1); keep = sc > conf
    b, sc, cl = p[keep, :4], sc[keep], cl[keep]
    box = np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)
    res = []
    for i in np.argsort(-sc):
        ok = True
        for j in res:
            if cl[i] != cl[j]: continue
            xx1, yy1 = max(box[i, 0], box[j, 0]), max(box[i, 1], box[j, 1]); xx2, yy2 = min(box[i, 2], box[j, 2]), min(box[i, 3], box[j, 3])
            inter = max(0, xx2 - xx1) * max(0, yy2 - yy1)
            if inter / ((box[i, 2] - box[i, 0]) * (box[i, 3] - box[i, 1]) + (box[j, 2] - box[j, 0]) * (box[j, 3] - box[j, 1]) - inter) > iou: ok = False; break
        if ok: res.append(i)
    return [(*box[i].round(1).tolist(), round(float(sc[i]), 4), int(cl[i])) for i in res]


if __name__ == "__main__":
    import sys
    reps = int(sys.argv[1]) if len(sys.argv) > 1 else 5
    x = letterbox(os.path.join(HERE, "bus.jpg"))
    t = time.time(); net = Net(os.path.join(HERE, "yolov8n.onnx")); t_load = time.time() - t
    print(f"convolution kernel: {CONV}")
    print(f"device: {net.cuda.device}; kernels compiled and model loaded in {t_load:.2f} s; {len(net.fused)} convolutions fused with SiLU")
    t = time.time(); y = net(x); first = time.time() - t
    t = time.time(); y = net(x); tune = time.time() - t      # in "auto" this pass times every tactic per layer
    net.save_plan()
    print(f"second pass (tactic timing when untuned) {tune * 1e3:.0f} ms")
    if CONV == "auto":
        import collections
        print("tactics chosen per convolution layer:", dict(collections.Counter(net.plan.values())))
    n0 = net.cuda.launches; ts = []
    for _ in range(reps):
        t = time.time(); y = net(x); ts.append(time.time() - t)
    print(f"first inference {first * 1e3:.1f} ms, then median {np.median(ts) * 1e3:.1f} ms (min {min(ts) * 1e3:.1f}, max {max(ts) * 1e3:.1f}) over {reps} runs, {(net.cuda.launches - n0) // reps} kernel launches per image")
    np.save(os.path.join(HERE, "out_telluda.npy"), y)
    import onnxruntime as ort
    s = ort.InferenceSession(os.path.join(HERE, "yolov8n.onnx"), providers=["CPUExecutionProvider"])
    ref = s.run(None, {"images": x})[0]
    rt = []
    for _ in range(reps):
        t = time.time(); s.run(None, {"images": x}); rt.append(time.time() - t)
    d = np.abs(y - ref)
    print(f"against ONNX Runtime (CPU, median {np.median(rt) * 1e3:.1f} ms): max abs difference {d.max():.3e}, max |reference| {np.abs(ref).max():.1f}, mean abs difference {d.mean():.3e}")
    da, db = detections(y), detections(ref)
    print(f"detections: {len(da)} here, {len(db)} in the reference; identical classes and boxes within 0.5 px: {len(da) == len(db) and all(a[5] == b[5] and max(abs(a[k] - b[k]) for k in range(4)) <= 0.5 for a, b in zip(da, db))}")
    for a in da: print("  ", a)
    st = net.cuda.router_stats()
    if os.environ.get("CUYOLO_STATS") and st: print(st)
