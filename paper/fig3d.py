"""Shared figure style: oblique 3D blocks with symbols for diagrams, and the same depth and symbols for charts.
In the charts the depth is decoration only: the front face of a bar or ribbon is exactly at its value."""
import math
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon, FancyArrowPatch

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"      # validated categorical order
INK, MUTED, GRID = "#191919", "#555555", "#e6e6e6"
KD, ANG = 0.62, math.radians(38)                           # depth scale and angle of the receding axis
YU, YV = KD * math.cos(ANG), KD * math.sin(ANG)
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})

def tone(hexcol, f):
    r, g, b = (int(hexcol[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % tuple(max(0, min(255, int(v * f))) for v in (r, g, b))

# ---------------------------------------------------------------- scenes (diagrams)
def P(x, y, z):                                            # x to the right, y receding to the upper right, z up
    return (x + y * YU, z + y * YV)

def box(ax, x, y, z, dx, dy, dz, col, zo=1):
    top = [P(x, y, z + dz), P(x + dx, y, z + dz), P(x + dx, y + dy, z + dz), P(x, y + dy, z + dz)]
    front = [P(x, y, z), P(x + dx, y, z), P(x + dx, y, z + dz), P(x, y, z + dz)]
    side = [P(x + dx, y, z), P(x + dx, y + dy, z), P(x + dx, y + dy, z + dz), P(x + dx, y, z + dz)]
    for pts, f in ((side, 0.74), (top, 0.92), (front, 1.0)):
        ax.add_patch(Polygon(pts, closed=True, fc=tone(col, f), ec=tone(col, 0.5), lw=0.6, zorder=zo))

# ---------------------------------------------------------------- symbols, in unit coordinates
# a symbol calls emit(points, edge colour, line width, face colour, closed)
def _disc(e, cx, cy, r, col=INK, fc="#ffffff"):
    e([(cx + r * math.cos(t * math.pi / 12), cy + r * math.sin(t * math.pi / 12)) for t in range(24)], col, 0.8, fc, True)
def _rect(e, a0, b0, a1, b1, col=INK, fc="#ffffff", lw=0.8):
    e([(a0, b0), (a1, b0), (a1, b1), (a0, b1)], col, lw, fc, True)
def _seg(e, pts, col=INK, lw=0.8):
    e(pts, col, lw, "none", False)

def sym_spheres(e):                                        # particles
    for cx, cy, r in ((0.27, 0.32, 0.23), (0.7, 0.38, 0.21), (0.47, 0.74, 0.2)): _disc(e, cx, cy, r)
def sym_mesh(col="#ffffff"):
    def f(e):                                              # finite elements, or a matrix from them
        a, b, c, d, m = (0.05, 0.08), (0.95, 0.08), (0.95, 0.92), (0.05, 0.92), (0.5, 0.5)
        for tri in ((a, b, m), (b, c, m), (c, d, m), (d, a, m)): e(list(tri), INK, 0.8, col, True)
    return f
def sym_bbox(e):                                           # detection boxes
    _rect(e, 0.03, 0.06, 0.97, 0.94)
    _rect(e, 0.12, 0.18, 0.55, 0.8, ORANGE, "none", 1.2); _rect(e, 0.48, 0.3, 0.88, 0.62, BLUE, "none", 1.2)
def sym_code(e):                                           # source text
    _rect(e, 0.03, 0.06, 0.97, 0.94)
    for k, w in enumerate((0.62, 0.4, 0.7, 0.3)): _seg(e, [(0.14, 0.78 - 0.19 * k), (0.14 + w, 0.78 - 0.19 * k)], MUTED, 1.0)
def sym_cpu(col):
    def f(e):                                              # a processor: pins on four sides
        _rect(e, 0.16, 0.16, 0.84, 0.84, fc=col)
        for k in range(4):
            t = 0.26 + 0.16 * k
            for s in (((t, 0.0), (t, 0.16)), ((t, 0.84), (t, 1.0)), ((0.0, t), (0.16, t)), ((0.84, t), (1.0, t))): _seg(e, list(s))
    return f
def sym_gpu(col):
    def f(e):                                              # a graphics processor: a card with a fan and an edge connector
        _rect(e, 0.04, 0.2, 0.96, 0.86, fc=col)
        _disc(e, 0.36, 0.53, 0.2, fc="#ffffff"); _disc(e, 0.36, 0.53, 0.06, fc=INK)
        _rect(e, 0.66, 0.36, 0.86, 0.7, fc="#ffffff")
        for k in range(5): _seg(e, [(0.14 + 0.13 * k, 0.2), (0.14 + 0.13 * k, 0.04)])
    return f
def sym_stack(col):
    def f(e):                                              # Telluda: the stack of layers of Fig. 1
        for k in range(3): _rect(e, 0.08, 0.1 + 0.3 * k, 0.92, 0.3 + 0.3 * k, fc=col if k != 1 else "#ffffff")
    return f
def sym_memory(e):                                         # one buffer; a pointer is an offset into it
    for k in range(8): _rect(e, 0.02 + 0.12 * k, 0.3, 0.14 + 0.12 * k, 0.7, fc=ORANGE if k == 5 else "#ffffff")
def sym_fork(col=INK):
    def f(e):                                              # router: one launch, two destinations
        _seg(e, [(0.05, 0.5), (0.45, 0.5)], col, 1.4)
        _seg(e, [(0.45, 0.5), (0.95, 0.88)], BLUE, 1.4); _seg(e, [(0.45, 0.5), (0.95, 0.12)], ORANGE, 1.4)
        _disc(e, 0.45, 0.5, 0.07, fc=INK)
    return f
def sym_loop(e):                                           # branches rebuilt into a loop
    _seg(e, [(0.5 + 0.36 * math.cos(t * math.pi / 10), 0.5 + 0.36 * math.sin(t * math.pi / 10)) for t in range(3, 21)], INK, 1.4)
    e([(0.8, 0.8), (0.9, 0.5), (0.62, 0.6)], INK, 0.8, INK, True)
def sym_tri(e):                                            # sparse triangular factor
    for i in range(5):
        for j in range(i + 1):
            if (i, j) not in ((3, 1), (4, 0), (4, 2), (2, 0)): _disc(e, 0.14 + 0.18 * j, 0.86 - 0.18 * i, 0.06, fc=INK)
def sym_bits(e):                                           # a 64-bit word: sign, exponent, mantissa
    x0 = 0.03
    for w, c in ((0.09, ORANGE), (0.28, AQUA), (0.57, "#ffffff")): _rect(e, x0, 0.3, x0 + w, 0.7, fc=c); x0 += w
def sym_arrow(e):                                          # translation
    _seg(e, [(0.06, 0.5), (0.7, 0.5)], INK, 1.5); e([(0.95, 0.5), (0.66, 0.72), (0.66, 0.28)], INK, 0.8, INK, True)
def sym_plug(e):                                           # an interface: a socket
    _rect(e, 0.1, 0.25, 0.9, 0.75)
    for k in range(4): _disc(e, 0.22 + 0.19 * k, 0.5, 0.055, fc=INK)

def block(ax, x, y, z, dx, col, label, sub, sym, BD=1.9, BH=1.25, fs=6.3, fss=5.3):
    """a block of a scene: label and sub-label on the upright front face, symbol on the top face"""
    box(ax, x, y, z, dx, BD, BH, col, zo=3)
    u, v = P(x, y, z)
    ax.text(u + dx / 2, v + BH * (0.66 if sub else 0.5), label, ha="center", va="center", fontsize=fs, fontweight="bold", color=INK, zorder=7)
    if sub: ax.text(u + dx / 2, v + BH * 0.27, sub, ha="center", va="center", fontsize=fss, color=MUTED, zorder=7)
    w = min(1.5, dx - 0.4)
    def emit(pts, col_, lw, fc, closed):
        q = [P(x + dx / 2 - w / 2 + a * w, y + 0.2 + b * (BD - 0.4), z + BH) for a, b in pts]
        ax.add_patch(Polygon(q, closed=closed, fc=fc, ec=col_, lw=lw, zorder=6))
    if sym: sym(emit)

def arrow(ax, a, b, col=INK, lw=1.4, zo=8):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=11, lw=lw, color=col, zorder=zo, shrinkA=0, shrinkB=0))

# ---------------------------------------------------------------- charts
DEPTH = 0.085                                              # inches of depth given to bars and ribbons

def _shift(ax, pts, k=1.0):
    """data points moved back by the depth, in the same oblique direction as the diagrams"""
    d = ax.figure.dpi * DEPTH * k
    disp = ax.transData.transform(np.asarray(pts, float)) + np.array([d * math.cos(ANG), d * math.sin(ANG)])
    return [tuple(p) for p in ax.transData.inverted().transform(disp)]

def bar3d(ax, x0, x1, base, h, col, zo=3):
    """vertical bar whose front face spans exactly base..h; call after the axis limits are set"""
    f = [(x0, base), (x1, base), (x1, h), (x0, h)]
    b = _shift(ax, f)
    ax.add_patch(Polygon([f[2], f[1], b[1], b[2]], closed=True, fc=tone(col, 0.72), ec=tone(col, 0.5), lw=0.5, zorder=zo))
    ax.add_patch(Polygon([f[3], f[2], b[2], b[3]], closed=True, fc=tone(col, 0.88), ec=tone(col, 0.5), lw=0.5, zorder=zo))
    ax.add_patch(Polygon(f, closed=True, fc=col, ec=tone(col, 0.5), lw=0.5, zorder=zo + 0.1))

def barh3d(ax, y0, y1, base, w, col, zo=3):
    """horizontal bar whose front face spans exactly base..w"""
    f = [(base, y0), (w, y0), (w, y1), (base, y1)]
    b = _shift(ax, f)
    ax.add_patch(Polygon([f[1], b[1], b[2], f[2]], closed=True, fc=tone(col, 0.72), ec=tone(col, 0.5), lw=0.5, zorder=zo))
    ax.add_patch(Polygon([f[3], f[2], b[2], b[3]], closed=True, fc=tone(col, 0.88), ec=tone(col, 0.5), lw=0.5, zorder=zo))
    ax.add_patch(Polygon(f, closed=True, fc=col, ec=tone(col, 0.5), lw=0.5, zorder=zo + 0.1))

def ribbon(ax, xs, ys, col, lw=1.4, zo=3, k=1.0):
    """a line drawn as a ribbon: the front edge is the data, the band behind it is depth only"""
    front = list(zip(xs, ys))
    back = _shift(ax, front, k)
    ax.add_patch(Polygon(front + back[::-1], closed=True, fc=tone(col, 0.86), ec="none", alpha=0.55, zorder=zo))
    ax.plot(xs, ys, color=col, lw=lw, zorder=zo + 0.2, solid_joinstyle="round")

def floor(ax, col="#d6d6d6"):
    """a slab under the plot, like the base of a diagram; call after the limits are set"""
    (x0, x1), (y0, _) = ax.get_xlim(), ax.get_ylim()
    f = [(x0, y0), (x1, y0)]
    b = _shift(ax, f, 1.6)
    ax.add_patch(Polygon([f[0], f[1], b[1], b[0]], closed=True, fc=col, ec=tone(col, 0.6), lw=0.5, zorder=1.5, clip_on=False))

def icon(ax, sym, x, y, size=0.17):
    """a symbol on its oblique tile, with its lower-left corner at (x, y) in axes fractions; size in inches"""
    bb = ax.get_position(); fw, fh = ax.figure.get_size_inches()
    sx, sy = size / (bb.width * fw), size / (bb.height * fh)
    def emit(pts, col, lw, fc, closed):
        q = [(x + (a + b * YU) * sx, y + b * YV * sy * 1.25) for a, b in pts]
        ax.add_patch(Polygon(q, closed=closed, fc=fc, ec=col, lw=lw * 0.7, zorder=20, transform=ax.transAxes, clip_on=False))
    emit([(-0.12, -0.12), (1.12, -0.12), (1.12, 1.12), (-0.12, 1.12)], "#9a9a9a", 0.7, "#f4f4f4", True)   # the tile
    sym(emit)
    return sx * (1.12 + 1.12 * YU)                         # width taken, in axes fractions

def legend3d(ax, entries, x=0.03, y=0.985, dy=0.1, fs=6.8, size=0.17):
    """legend whose keys are symbols: entries are (symbol, label)"""
    for k, (sym, label) in enumerate(entries):
        yy = y - dy * (k + 1)
        w = icon(ax, sym, x, yy, size)
        ax.text(x + w + 0.015, yy + dy * 0.3, label, transform=ax.transAxes, fontsize=fs, color=INK, va="center", ha="left", zorder=21)
