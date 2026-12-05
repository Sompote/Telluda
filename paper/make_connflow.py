"""Flow chart of the PyTorch backend (telluda_torch) as three stacked layers, in the style of the architecture
figure (make_arch.py): large blocks with their text on the front face, the flow between layers in a free channel
on the left, the return to PyTorch in a channel on the right. No text is placed over a block."""
from fig3d import *

fig, ax = plt.subplots(figsize=(7.2, 5.9))
ax.set_aspect("equal"); ax.axis("off")
LX, LY, TH = 20.0, 6.4, 0.62
X0, BW, GAPX = 2.7, 3.6, 0.25
layers = [(0.0, "#c2d8f5", "3   Every call: the plan runs on the GPU"),
          (4.6, "#c2d8f5", "2   Placement: each operation gets one of four outcomes"),
          (9.2, "#d6d6d6", "1   Once per graph: capture and plan")]
for z, col, name in layers:
    box(ax, 0, 0, z, LX, LY, TH, col, zo=1)
    u, v = P(0, 0, z)
    ax.text(u + 0.3, v + TH / 2, name, ha="left", va="center", fontsize=8.2, fontweight="bold", color=INK, zorder=4)
top = lambda i: layers[i][0] + TH
G, Wc = "#f4f4f4", "#e6f0fd"
xk = lambda k: X0 + (BW + GAPX) * k
YBLK = 2.6
rows = [  # layer index, blocks
    (2, [("PyTorch model", "unmodified", sym_bbox, G), ("Graph capture", "forward and gradient", sym_code, Wc),
         ("Planner", "each operation, once", sym_fork(), Wc), ("PyTorch", "loss, optimiser", sym_cpu(ORANGE), G)]),
    (1, [("Kernel", "conv, norm, pooling", sym_stack(BLUE), Wc), ("Fused pattern", "many ops, one kernel", sym_loop, Wc),
         ("Constant", "uploaded once", sym_bits, Wc), ("No kernel", "PyTorch on the CPU", sym_cpu(ORANGE), G)]),
    (0, [("Launch list", "new weights first", sym_plug, Wc), ("Metal GPU", "CUDA driver API", sym_gpu(BLUE), G),
         ("Saved values", "stay on the GPU", sym_memory, Wc), ("Outputs", "lazy, or one copy", sym_arrow, Wc)])]
for li, blocks in rows:
    for k, (lab, sub, sym, col) in enumerate(blocks):
        block(ax, xk(k), YBLK, top(li), BW, col, lab, sub, sym, fs=7.0, fss=5.6)

def along(li, k0, k1, col, label):
    """the order of the blocks of a layer: an arrow on the free strip of floor in front of them, with its label"""
    a, b = P(xk(k0) + 0.25, 1.15, top(li)), P(xk(k1) + BW - 0.25, 1.15, top(li))
    arrow(ax, a, b, col, 1.5, 5)
along(2, 0, 2, INK, "one added line  →  tensor operations  →  a plan")
along(0, 0, 3, BLUE, "upload  →  launches  →  values for the gradient stay  →  results")

def down(x, z0, z1, col=INK, label=None, dy=0.0, side=1):
    a, b = P(x, 0, z0), P(x, 0, z1)
    arrow(ax, a, b, col)
    if label: ax.text(a[0] + 0.22 * side, (a[1] + b[1]) / 2 + dy, label, fontsize=6.3, color=MUTED, va="center", ha="left" if side > 0 else "right", zorder=9, linespacing=1.25)
down(0.6, layers[2][0] - 0.1, top(1) + 0.12, INK, "every\noperation\nis placed")
down(0.6, layers[1][0] - 0.1, top(0) + 0.12, BLUE, "launches\nand\nuploads")
# the return: results, and the operations left to PyTorch, in a channel on the right
xr = LX - 0.95
a, b = P(xr, 0, top(0) + 0.12), P(xr, 0, layers[2][0] - 0.1)
arrow(ax, a, b, ORANGE)
ax.text(a[0] + 0.3, b[1] - 1.15, "results\nback to\nPyTorch", fontsize=6.3, color=MUTED, va="center", ha="left", zorder=9, linespacing=1.25)
ax.autoscale_view()
x0, x1 = ax.get_xlim(); y0, y1 = ax.get_ylim()
ax.set_xlim(x0 - 0.2, x1 + 0.3); ax.set_ylim(y0 - 0.2, y1 + 0.2)
fig.savefig("fig_connflow.pdf", bbox_inches="tight"); fig.savefig("fig_connflow.png", dpi=170, bbox_inches="tight")
