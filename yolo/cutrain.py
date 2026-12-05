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
ROW_BWD = os.environ.get("CUTRAIN_ROW_BWD", "0") == "1"    # row-tiled gradient kernels (correct, measured slower: 461 against 205 ms)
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
    int NT = W / 4, Q = H * NT, C4 = C / 4, P = OH * OW, J = C * KH * KW;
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
        for (int i = 0; i < 4; i++) dx[(((long long)n * C + c0 + j) * H + iy) * W + ix + i] += acc[i][j];
}
"""
ROW_KS = [(1, 1), (3, 1), (3, 2)]
ROW_ALL = "".join(ROW_SRC % dict(KW=k, S=s) for k, s in ROW_KS) + "".join(ROW_X % dict(KW=k) for k in (1, 3))
ROW_NAMES = [f"{b}{k}{s}" for k, s in ROW_KS for b in ("conv_fwd_r", "conv_bwd_wr")] + ["conv_bwd_xr1", "conv_bwd_xr3"]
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
                S = max(1, min(R, SPREAD // nth))
                if S == 1: cu.launch(kern, nth, x.d, dz, p["gw"], *wgeo, 1)
                else:
                    part = self.buf(("pw", key), (K * J, S))
                    cu.launch(kern, nth * S, x.d, dz, part, *wgeo, S)
                    cu.launch("reduce_s", K * J, part, p["gw"], K * J, S)
                Sb = max(1, min(R, SPREAD // K))
                pb = self.buf(("pb", key), (K, Sb))
                cu.launch("conv_bwd_bp", K * Sb, dz, pb, N, K, OH, OW, Sb)
                cu.launch("reduce_s", K, pb, p["gb"], K, Sb)
                if not x.leaf:
                    if ROW_BWD and s == 1 and kh == kw and kw in (1, 3) and C % 4 == 0 and W % 4 == 0:
                        cu.launch(f"conv_bwd_xr{kw}", N * (C // 4) * H * (W // 4), dz, p["w"], x.g, N, C, H, W, K, OH, OW, pad, block=64)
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
        self.tape, self.vars = [], []
        x = Var(self.cu.upload(img, self.buf("in", img.shape) if "in" in self.bufs and self.bufs["in"].shape == img.shape else None)); x.leaf = True
        self.bufs["in"] = x.d
        saved = []
        for m in self.net.model:
            if m.f != -1: x = saved[m.f] if isinstance(m.f, int) else [x if j == -1 else saved[j] for j in m.f]
            x = self.module(m, x)
            saved.append(x if m.i in self.net.save else None)
        self.outs = x
        return x

    def backward(self, grads):
        """grads: gradients of the loss with respect to the head outputs (numpy)"""
        for v in self.vars: self.cu.launch("zero", v.size, v.g, v.size)
        for o, g in zip(self.outs, grads): self.cu.upload(g, o.g)
        for back in reversed(self.tape): back()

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
