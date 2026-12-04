"""Figure 1: the Telluda architecture as a 3D stack of four layers (oblique projection).
Labels are on the upright front faces of the blocks and a symbol of each part is on its top face."""
import math
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
INK, MUTED = "#191919", "#555555"
KD, ANG = 0.62, math.radians(38)            # depth scale and angle of the receding axis
YU, YV = KD * math.cos(ANG), KD * math.sin(ANG)

def P(x, y, z):                             # x to the right, y receding to the upper right, z up
    return (x + y * YU, z + y * YV)

def tone(hexcol, f):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(v * f))) for v in (r, g, b))

fig, ax = plt.subplots(figsize=(7.2, 6.6))
ax.set_aspect("equal"); ax.axis("off")

def box(x, y, z, dx, dy, dz, col, zo=1):
    top = [P(x, y, z + dz), P(x + dx, y, z + dz), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)]
    front = [P(x, y, z), P(x + dx, y, z), P(x + dx, y, z + dz), P(x, y, z + dz)]
    side = [P(x + dx, y, z), P(x + dx, y + dy, z), P(x + dx, y + dy, z + dz), P(x + dx, y, z + dz)]
    for pts, f in ((side, 0.74), (top, 0.92), (front, 1.0)):
        ax.add_patch(Polygon(pts, closed=True, fc=tone(col, f), ec=tone(col, 0.5), lw=0.6, zorder=zo))

# ---- symbols in unit coordinates, mapped onto the top face of a block by m(a, b) ----
def poly(m, z, pts, col=INK, lw=0.8, fc="none", closed=True, zo=6):
    ax.add_patch(Polygon([P(*m(a, b), z) for a, b in pts], closed=closed, fc=fc, ec=col, lw=lw, zorder=zo))
def disc(m, z, cx, cy, r, col=INK, fc="#ffffff"):
    poly(m, z, [(cx + r * math.cos(t * math.pi / 12), cy + r * math.sin(t * math.pi / 12)) for t in range(24)], col, fc=fc)
def rect(m, z, a0, b0, a1, b1, col=INK, fc="#ffffff", lw=0.8):
    poly(m, z, [(a0, b0), (a1, b0), (a1, b1), (a0, b1)], col, lw, fc)

def sym_spheres(m, z):                      # particles
    for cx, cy, r in ((0.27, 0.32, 0.23), (0.7, 0.38, 0.21), (0.47, 0.74, 0.2)): disc(m, z, cx, cy, r)
def sym_mesh(m, z):                         # finite elements
    a, b, c, d, e = (0.05, 0.08), (0.95, 0.08), (0.95, 0.92), (0.05, 0.92), (0.5, 0.5)
    for tri in ((a, b, e), (b, c, e), (c, d, e), (d, a, e)): poly(m, z, tri, fc="#ffffff")
def sym_bbox(m, z):                         # detection boxes
    rect(m, z, 0.03, 0.06, 0.97, 0.94)
    rect(m, z, 0.12, 0.18, 0.55, 0.8, ORANGE, "none", 1.2); rect(m, z, 0.48, 0.3, 0.88, 0.62, BLUE, "none", 1.2)
def sym_code(m, z):                         # kernel source
    rect(m, z, 0.03, 0.06, 0.97, 0.94)
    for k, w in enumerate((0.62, 0.4, 0.7, 0.3)): poly(m, z, [(0.14, 0.78 - 0.19 * k), (0.14 + w, 0.78 - 0.19 * k)], MUTED, 1.0, closed=False)
def sym_chip(col):
    def f(m, z):                            # a processor with pins
        rect(m, z, 0.16, 0.16, 0.84, 0.84, fc=col)
        for k in range(4):
            t = 0.26 + 0.16 * k
            for seg in (((t, 0.0), (t, 0.16)), ((t, 0.84), (t, 1.0)), ((0.0, t), (0.16, t)), ((0.84, t), (1.0, t))): poly(m, z, seg, lw=0.8, closed=False)
    return f
def sym_memory(m, z):                       # one buffer; a pointer is an offset into it
    for k in range(8): rect(m, z, 0.02 + 0.12 * k, 0.3, 0.14 + 0.12 * k, 0.7, fc=ORANGE if k == 5 else "#ffffff")
def sym_fork(m, z):                         # one launch, two destinations
    poly(m, z, [(0.05, 0.5), (0.45, 0.5)], lw=1.4, closed=False)
    poly(m, z, [(0.45, 0.5), (0.95, 0.88)], BLUE, 1.4, closed=False); poly(m, z, [(0.45, 0.5), (0.95, 0.12)], ORANGE, 1.4, closed=False)
    disc(m, z, 0.45, 0.5, 0.07, fc=INK)
def sym_loop(m, z):                         # branches rebuilt into a loop
    poly(m, z, [(0.5 + 0.36 * math.cos(t * math.pi / 10), 0.5 + 0.36 * math.sin(t * math.pi / 10)) for t in range(3, 21)], lw=1.4, closed=False)
    poly(m, z, [(0.8, 0.8), (0.9, 0.5), (0.62, 0.6)], fc=INK)
def sym_tri(m, z):                          # sparse triangular factor
    for i in range(5):
        for j in range(i + 1):
            if (i, j) not in ((3, 1), (4, 0), (4, 2), (2, 0)): disc(m, z, 0.14 + 0.18 * j, 0.86 - 0.18 * i, 0.06, fc=INK)
def sym_bits(m, z):                         # a 64-bit word: sign, exponent, mantissa
    x0 = 0.03
    for w, c in ((0.09, ORANGE), (0.28, AQUA), (0.57, "#ffffff")): rect(m, z, x0, 0.3, x0 + w, 0.7, fc=c); x0 += w
def sym_arrow(m, z):                        # translation
    poly(m, z, [(0.06, 0.5), (0.7, 0.5)], lw=1.5, closed=False); poly(m, z, [(0.95, 0.5), (0.66, 0.72), (0.66, 0.28)], fc=INK)
def sym_plug(m, z):                         # an interface: a socket
    rect(m, z, 0.1, 0.25, 0.9, 0.75)
    for k in range(4): disc(m, z, 0.22 + 0.19 * k, 0.5, 0.055, fc=INK)

BH, BD = 1.25, 1.9                          # height and depth of a block
def block(x, y, z, dx, col, label, sub, sym, BD=BD):
    box(x, y, z, dx, BD, BH, col, zo=3)
    u, v = P(x, y, z)
    ax.text(u + dx / 2, v + BH * 0.66, label, ha="center", va="center", fontsize=6.3, fontweight="bold", color=INK, zorder=7)
    ax.text(u + dx / 2, v + BH * 0.27, sub, ha="center", va="center", fontsize=5.3, color=MUTED, zorder=7)
    w = 1.5                                 # the symbol, centred on the top face
    sym(lambda a, b: (x + dx / 2 - w / 2 + a * w, y + 0.2 + b * (BD - 0.4)), z + BH)

LX, LY, TH = 15.9, 6.8, 0.62
X0, BW, GAPX = 2.7, 3.05, 0.2               # blocks start right of a free channel that carries the arrows
layers = [(0.0, "#d6d6d6", "4   Hardware, through Apple Metal and host threads"),
          (4.15, "#c2d8f5", "3   Telluda core"),
          (9.35, "#c2d8f5", "2   CUDA interfaces that Telluda exports"),
          (13.5, "#d6d6d6", "1   Host programs, unmodified")]
for z, col, name in layers:
    box(0, 0, z, LX, LY, TH, col, zo=1)
    u, v = P(0, 0, z)
    ax.text(u + 0.3, v + TH / 2, name, ha="left", va="center", fontsize=8.2, fontweight="bold", color=INK, zorder=4)
top = lambda i: layers[i][0] + TH
G, Wc = "#f4f4f4", "#e6f0fd"
xk = lambda k: X0 + (BW + GAPX) * k
wide = 2 * BW + GAPX
# 1 host programs
for k, (lab, sub, sym) in enumerate((("Granum", "discrete elements", sym_spheres), ("Tellus3D", "3D finite elements", sym_mesh),
                                     ("YOLOv8", "inference, training", sym_bbox), ("CUDA programs", "own kernels", sym_code))):
    block(xk(k), 2.4, top(3), BW, G, lab, sub, sym)
# 2 interfaces
for k, (lab, sub) in enumerate((("Driver API", "launch, memory"), ("NVRTC", "CUDA C to PTX"),
                                ("CUDA runtime", "malloc, memcpy"), ("cuDSS", "sparse direct solver"))):
    block(xk(k), 2.4, top(2), BW, Wc, lab, sub, sym_plug)
# 3 core: memory and router in front, the four engines behind
block(xk(0), 0.35, top(1), wide, Wc, "Linear device memory", "pointer = offset; GPU copy + host mirror", sym_memory, BD=1.2)
block(xk(2), 0.35, top(1), wide, Wc, "Job router", "idle cores, measured kernel speeds", sym_fork, BD=1.2)
for k, (lab, sub, sym) in enumerate((("PTX translator", "PTX to Metal source", sym_arrow), ("Structuring", "branches to loops", sym_loop),
                                     ("softfloat64", "exact IEEE doubles", sym_bits), ("Sparse Cholesky", "supernodal, FP32", sym_tri))):
    block(xk(k), 4.6, top(1), BW, Wc, lab, sub, sym)
# 4 hardware
block(xk(0), 2.4, top(0), wide, G, "Metal GPU", "AMD or Intel graphics", sym_chip(BLUE))
block(xk(2), 2.4, top(0), wide, G, "Host CPU cores", "same kernel source as C++", sym_chip(ORANGE))

def arrow(x, z0, z1, col=INK, label=None, dy=0.0):
    a, b = P(x, 0, z0), P(x, 0, z1)
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=1.4, color=col, zorder=8, shrinkA=0, shrinkB=0))
    if label: ax.text(a[0] + 0.2, (a[1] + b[1]) / 2 + dy, label, fontsize=6.0, color=MUTED, va="center", ha="left", zorder=9, linespacing=1.25)
# what passes from one layer to the next, drawn in the free channel in front of the stack
arrow(0.55, layers[3][0] - 0.1, top(2) + 0.12, label="CUDA calls,\nkernel source,\nmatrices")
arrow(0.55, layers[2][0] - 0.1, top(1) + 0.12, label="PTX,\ndevice pointers,\nlaunches")
arrow(0.4, layers[1][0] - 0.1, top(0) + 0.12, BLUE, "pipeline\ndispatch", 0.85)
arrow(1.5, layers[1][0] - 0.1, top(0) + 0.12, ORANGE, "worker\nthreads", -0.85)

ax.autoscale_view()
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
ax.set_xlim(x0 - 0.2, x1 + 0.2); ax.set_ylim(y0 - 0.2, y1 + 0.2)
fig.savefig("fig_arch.pdf", bbox_inches="tight"); fig.savefig("fig_arch.png", dpi=170, bbox_inches="tight")
