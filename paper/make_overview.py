"""Overview figure for manu2.tex: three unmodified programs through Telluda against the same programs on the CPU,
in the 3D style of the diagrams (fig3d.py). Bar heights are speed relative to the CPU run of the same program."""
from fig3d import *

def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight"); fig.savefig(name + ".png", dpi=170, bbox_inches="tight"); plt.close(fig)

# program, what is measured, CPU value, Telluda value, ratio, symbol
rows = [("Granum\ndiscrete elements", "23,599 particles", "2.3 M\nsteps/s", "12.8 M steps/s", 5.66, sym_spheres),
        ("Tellus3D\nfinite elements", "333,234 unknowns", "47.6 s", "14.4 s", 3.31, sym_mesh()),
        ("YOLOv8n\ninference", "one image, 640 x 640", "101 ms", "12.3 ms", 8.21, sym_bbox),
        ("YOLOv8n\ntraining", "batch 4, 320 x 320", "476 ms", "198 ms", 2.40, sym_loop)]
fig, ax = plt.subplots(figsize=(7.2, 3.5))
ax.set_xlim(-0.62, 3.62); ax.set_ylim(0, 16)
ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True); floor(ax)
w = 0.3
for k, (name, what, cpu, tel, r, sym) in enumerate(rows):
    bar3d(ax, k - w - 0.02, k - 0.02, 0, 1.0, BLUE)
    bar3d(ax, k + 0.02, k + w + 0.02, 0, r, ORANGE)
    ax.text(k - w / 2 - 0.02, 1.0 + 0.45, cpu, ha="center", va="bottom", fontsize=6.2, color=INK, zorder=6)
    ax.text(k + w / 2 + 0.06, r + 0.45, f"{r:.1f} times\n{tel}", ha="center", va="bottom", fontsize=6.6, color=INK, zorder=6, fontweight="bold", linespacing=1.25)
    # the program's symbol, as in the architecture figure, above its group
    fx = (k - ax.get_xlim()[0]) / (ax.get_xlim()[1] - ax.get_xlim()[0])
    icon(ax, sym, fx - 0.055, 0.865, size=0.36)
    ax.text(fx, 0.835, what, transform=ax.transAxes, ha="center", va="top", fontsize=6.0, color=MUTED, zorder=6)
ax.set_xticks(range(4)); ax.set_xticklabels([r[0] for r in rows], color=INK, fontsize=7.4); ax.tick_params(axis="x", length=0)
ax.set_ylabel("Speed relative to the same program on the CPU")
ax.set_yticks([0, 1, 2, 4, 6, 8, 10]); ax.spines["left"].set_bounds(0, 10.5)
legend3d(ax, [(sym_cpu(BLUE), "the program on the CPU (reference, 1)"), (sym_stack(ORANGE), "the same program through Telluda on the Radeon")], x=0.03, y=0.775, dy=0.085)
save(fig, "fig0_overview")
