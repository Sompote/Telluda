"""Figure 1: the Telluda architecture as a 3D stack of four layers."""
from fig3d import *

fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.set_aspect("equal"); ax.axis("off")
LX, LY, TH = 15.9, 6.8, 0.62
X0, BW, GAPX = 2.7, 3.05, 0.2               # blocks start right of a free channel that carries the arrows
layers = [(0.0, "#d6d6d6", "4   Hardware, through Apple Metal and host threads"),
          (4.15, "#c2d8f5", "3   Telluda core"),
          (9.35, "#c2d8f5", "2   Connection points: CUDA interfaces and a PyTorch backend"),
          (13.5, "#d6d6d6", "1   Host programs, unmodified")]
for z, col, name in layers:
    box(ax, 0, 0, z, LX, LY, TH, col, zo=1)
    u, v = P(0, 0, z)
    ax.text(u + 0.3, v + TH / 2, name, ha="left", va="center", fontsize=8.2, fontweight="bold", color=INK, zorder=4)
top = lambda i: layers[i][0] + TH
G, Wc = "#f4f4f4", "#e6f0fd"
xk = lambda k: X0 + (BW + GAPX) * k
wide = 2 * BW + GAPX
for k, (lab, sub, sym) in enumerate((("Granum", "discrete elements", sym_spheres), ("Tellus3D", "3D finite elements", sym_mesh()),
                                     ("PyTorch", "YOLOv8, unmodified", sym_bbox), ("CUDA programs", "own kernels", sym_code))):
    block(ax, xk(k), 2.4, top(3), BW, G, lab, sub, sym)
for k, (lab, sub) in enumerate((("Driver API", "launch, memory, runtime"), ("cuDSS", "sparse direct solver"), ("PyTorch backend", "graph to kernels"), ("NVRTC", "CUDA C to PTX"))):
    block(ax, xk(k), 2.4, top(2), BW, Wc, lab, sub, sym_plug)
block(ax, xk(0), 0.35, top(1), wide, Wc, "Linear device memory", "pointer = offset; GPU copy + host mirror", sym_memory, BD=1.2)
block(ax, xk(2), 0.35, top(1), wide, Wc, "Job router", "idle cores, measured kernel speeds", sym_fork(), BD=1.2)
for k, (lab, sub, sym) in enumerate((("PTX translator", "PTX to Metal source", sym_arrow), ("Structuring", "branches to loops", sym_loop),
                                     ("softfloat64", "exact IEEE doubles", sym_bits), ("Sparse Cholesky", "supernodal, FP32", sym_tri))):
    block(ax, xk(k), 4.6, top(1), BW, Wc, lab, sub, sym)
block(ax, xk(0), 2.4, top(0), wide, G, "Metal GPU", "AMD or Intel graphics", sym_gpu(BLUE))
block(ax, xk(2), 2.4, top(0), wide, G, "Host CPU cores", "same kernel source as C++", sym_cpu(ORANGE))

def down(x, z0, z1, col=INK, label=None, dy=0.0):
    a, b = P(x, 0, z0), P(x, 0, z1)
    arrow(ax, a, b, col)
    if label: ax.text(a[0] + 0.2, (a[1] + b[1]) / 2 + dy, label, fontsize=6.0, color=MUTED, va="center", ha="left", zorder=9, linespacing=1.25)
down(0.55, layers[3][0] - 0.1, top(2) + 0.12, label="CUDA calls,\nmatrices,\ntensor graphs")
down(0.55, layers[2][0] - 0.1, top(1) + 0.12, label="PTX,\ndevice pointers,\nlaunches")
down(0.4, layers[1][0] - 0.1, top(0) + 0.12, BLUE, "pipeline\ndispatch", 0.85)
down(1.5, layers[1][0] - 0.1, top(0) + 0.12, ORANGE, "worker\nthreads", -0.85)
ax.autoscale_view()
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
ax.set_xlim(x0 - 0.2, x1 + 0.2); ax.set_ylim(y0 - 0.2, y1 + 0.2)
fig.savefig("fig_arch.pdf", bbox_inches="tight"); fig.savefig("fig_arch.png", dpi=170, bbox_inches="tight")

# ---- Figure 2: the path of one kernel, as blocks on one floor ----------------------------------
fig, ax = plt.subplots(figsize=(7.2, 4.1))
ax.set_aspect("equal"); ax.axis("off")
box(ax, 0, 0, 0, 23.3, 11.4, 0.5, "#d6d6d6", zo=1)
z, YB, YF = 0.5, 8.0, 1.0                   # back row: host side and runtime; front row: the path of the kernel
kw = dict(BD=2.0, fs=6.2, fss=5.0)
block(ax, 0.6, YB, z, 4.0, G, "Host program", "unmodified", sym_code, **kw)
block(ax, 6.4, YB, z, 9.8, Wc, "Telluda runtime and job router", "GPU copy and host mirror; idle cores; kernel speeds", sym_fork(), **kw)
block(ax, 18.0, YB, z, 4.6, G, "Metal GPU", "compute pipelines", sym_gpu(BLUE), **kw)
block(ax, 0.6, YF, z, 4.0, G, "CUDA C kernels", "given to NVRTC", sym_code, **kw)
block(ax, 6.4, YF, z, 4.0, Wc, "clang (NVPTX)", "CUDA C to PTX", sym_arrow, **kw)
block(ax, 12.2, YF, z, 4.0, Wc, "PTX translator", "emits one source", sym_loop, **kw)
block(ax, 18.0, YF, z, 4.6, G, "Host CPU cores", "same source as C++", sym_cpu(ORANGE), **kw)
mid = z + 1.25 * 0.5
def flow(x0, x1, y, col=INK, label=None):
    a, b = P(x0, y, mid), P(x1, y, mid)
    arrow(ax, a, b, col, 1.3, 9)
    if label: ax.text((a[0] + b[0]) / 2, a[1] + 0.48, label, fontsize=5.8, color=MUTED, ha="center", va="center", zorder=10)
flow(4.7, 6.3, YB, label="calls")
flow(4.7, 6.3, YF, label="source")
flow(10.5, 12.1, YF, label="PTX")
flow(16.3, 17.9, YB, BLUE, "launch")
flow(16.3, 17.9, YF, ORANGE, "source")
def on_floor(x0, y0, x1, y1, col, label, dx=0.3, dy=0.0):
    a, b = P(x0, y0, z), P(x1, y1, z)
    arrow(ax, a, b, col, 1.3, 2.5)
    ax.text((a[0] + b[0]) / 2 + dx, (a[1] + b[1]) / 2 + dy, label, fontsize=5.8, color=MUTED, ha="left", va="center", zorder=10)
on_floor(14.2, YF + 2.1, 14.2, YB - 0.1, INK, "kernel table")          # from the translator up to the runtime
on_floor(16.0, YB - 0.1, 18.6, YF + 2.1, ORANGE, "launch", 0.55, 0.2)   # from the runtime to the host cores
ax.autoscale_view()
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
ax.set_xlim(x0 - 0.2, x1 + 0.2); ax.set_ylim(y0 - 0.2, y1 + 0.2)
fig.savefig("fig1_pipeline.pdf", bbox_inches="tight"); fig.savefig("fig1_pipeline.png", dpi=170, bbox_inches="tight")
