"""Flow chart of the PyTorch backend (telluda_torch) as blocks on one floor, in the 3D style of fig3d.py.
Back row: from the user's model to a plan (once). Middle row: the four outcomes for one operation.
Front row: what runs at every call."""
from fig3d import *

fig, ax = plt.subplots(figsize=(7.6, 3.6))
ax.set_aspect("equal"); ax.axis("off")
G, Wc = "#f4f4f4", "#e6f0fd"
W, X = 6.0, [0.8, 8.0, 15.2, 22.4]                # block width and the four columns
YF, YM, YB = 1.0, 9.6, 18.2
box(ax, 0, 0, 0, 29.2, 21.4, 0.5, "#d6d6d6", zo=1)
z = 0.5
kw = dict(BD=2.0, fs=6.6, fss=5.2)
# back row: once per graph
block(ax, X[0], YB, z, W, G, "PyTorch model", "unmodified", sym_bbox, **kw)
block(ax, X[1], YB, z, W, Wc, "Graph capture", "forward, gradient graph", sym_code, **kw)
block(ax, X[2], YB, z, W, Wc, "Planner", "each operation, once", sym_fork(), **kw)
block(ax, X[3], YB, z, W, G, "PyTorch", "loss, optimiser", sym_cpu(ORANGE), **kw)
# middle row: the four outcomes for an operation
block(ax, X[0], YM, z, W, Wc, "Kernel", "conv, norm, pooling", sym_stack(BLUE), **kw)
block(ax, X[1], YM, z, W, Wc, "Fused pattern", "several ops, one kernel", sym_loop, **kw)
block(ax, X[2], YM, z, W, Wc, "Constant", "uploaded once", sym_bits, **kw)
block(ax, X[3], YM, z, W, G, "No kernel", "PyTorch on the CPU", sym_cpu(ORANGE), **kw)
# front row: every call
block(ax, X[0], YF, z, W, Wc, "Launch list", "changed weights first", sym_plug, **kw)
block(ax, X[1], YF, z, W, G, "Metal GPU", "CUDA driver interface", sym_gpu(BLUE), **kw)
block(ax, X[2], YF, z, W, Wc, "Saved values", "stay on the GPU", sym_memory, **kw)
block(ax, X[3], YF, z, W, Wc, "Outputs", "lazy, or one copy", sym_arrow, **kw)
mid = z + 1.25 * 0.5
def flow(k, y, col=INK, label=None):
    a, b = P(X[k] + W + 0.08, y, mid), P(X[k + 1] - 0.08, y, mid)
    arrow(ax, a, b, col, 1.3, 9)
    if label: ax.text((a[0] + b[0]) / 2, a[1] + 0.8, label, fontsize=5.6, color=MUTED, ha="center", va="center", zorder=10, linespacing=1.15)
def down(k0, y0, k1, y1, col=INK, label=None, dx=0.35, frac=0.5, off=0.0):
    a, b = P(X[k0] + W / 2 + off, y0 - 0.15, z), P(X[k1] + W / 2 + off, y1 + 2.15, z)
    arrow(ax, a, b, col, 1.3, 2.5)
    if label: ax.text(a[0] + (b[0] - a[0]) * frac + dx, a[1] + (b[1] - a[1]) * frac, label, fontsize=5.6, color=MUTED, ha="left", va="center", zorder=10, linespacing=1.15)
flow(0, YB, label="one line")
flow(1, YB, label="operations")
for k in range(4): down(2, YB, k, YM, INK)
down(0, YM, 0, YF, BLUE, "launches")
down(1, YM, 0, YF, BLUE, None, off=1.2)
down(2, YM, 1, YF, BLUE, "upload", -2.6, 0.62, off=0.6)
flow(0, YF, BLUE)
flow(1, YF, BLUE)
flow(2, YF, BLUE)
ax.text(*[v for v in (P(X[2] + W / 2, YF, z)[0], P(X[2] + W / 2, YF, z)[1] - 0.5)], "in training the gradient graph\nreads them where they are", fontsize=5.4, color=MUTED, ha="center", va="top", zorder=10, linespacing=1.2)
# results go back to PyTorch; operations without a kernel are computed there
a, b = P(X[3] + W / 2 + 1.6, YF + 2.15, z), P(X[3] + W / 2 + 1.6, YB - 0.15, z)
arrow(ax, a, b, ORANGE, 1.3, 2.4)
ax.text(a[0] + (b[0] - a[0]) * 0.2 + 0.45, a[1] + (b[1] - a[1]) * 0.2, "results", fontsize=5.6, color=MUTED, ha="left", va="center", zorder=10)
a, b = P(X[3] + W / 2 - 1.2, YM + 2.15, z), P(X[3] + W / 2 - 1.2, YB - 0.15, z)
ax.add_patch(FancyArrowPatch(a, b, arrowstyle="<|-|>", mutation_scale=11, lw=1.3, color=ORANGE, zorder=2.4, shrinkA=0, shrinkB=0))
# row titles on the left edge of the floor
for y, name in ((YB, "once\nper graph"), (YM, "placement of\none operation"), (YF, "every\ncall")):
    u, v = P(-0.35, y + 1.0, z)
    ax.text(u, v, name, fontsize=6.0, color=INK, ha="right", va="center", zorder=10, fontstyle="italic")
ax.autoscale_view()
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
ax.set_xlim(x0 - 0.2, x1 + 0.2); ax.set_ylim(y0 - 1.4, y1 + 0.3)
fig.savefig("fig_connflow.pdf", bbox_inches="tight"); fig.savefig("fig_connflow.png", dpi=170, bbox_inches="tight")
