"""Data figures for manu.tex in the style of the diagrams (fig3d.py): bars and lines carry depth, legends use
the diagram symbols. The depth is decoration: the front face of every bar and ribbon is exactly at its value.
Data: paper/data."""
import csv, json
from fig3d import *

def save(fig, name):
    fig.savefig(name + ".pdf", bbox_inches="tight"); fig.savefig(name + ".png", dpi=170, bbox_inches="tight"); plt.close(fig)

def yaxis(ax):
    ax.grid(axis="y", color=GRID, lw=0.5, zorder=0); ax.set_axisbelow(True)

# ---- Chung and Ooi test 2: wall force history -------------------------------------------------
def rd(name):
    r = list(csv.DictReader(open(f"data/{name}")))
    return [float(x["t_us"]) for x in r], [float(x["force_kN"]) for x in r]
tc, fc_ = rd("t2_cpu.csv"); tg, fg = rd("t2_cuda.csv")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.7, 3.8), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.16})
a1.set_xlim(-20, 760); a1.set_ylim(0, 14.5); yaxis(a1)
floor(a1)
ribbon(a1, tc, fc_, BLUE, lw=1.8)
a1.plot(tg[::8], fg[::8], ls="none", marker="o", ms=3.6, mfc=ORANGE, mec="white", mew=0.5, zorder=5)
a1.set_ylabel("Wall force (kN)")
legend3d(a1, [(sym_cpu(BLUE), "CPU engine (double precision), line"), (sym_stack(ORANGE), "CUDA engine on Telluda (Radeon), points")], x=0.03, y=1.02, dy=0.12)
diff = [1e3 * (g - c) for g, c in zip(fg, fc_)]
a2.set_xlim(-20, 760); a2.set_ylim(-17, 17); yaxis(a2)
a2.axhline(0, color=MUTED, lw=0.6, zorder=1)
ribbon(a2, tc, diff, ORANGE, lw=0.9, k=0.6)
a2.set_ylabel("GPU minus CPU (N)"); a2.set_xlabel("Time (µs)")
fig.align_ylabels([a1, a2])
save(fig, "fig2_test2")
print("test 2: max |diff| = %.1f N at peak force %.1f N" % (max(abs(d) for d in diff), 1e3 * max(fc_)))

def grouped(ax, groups, series, width=0.24, gap=0.03, fmt="{:.1f}", dyfrac=0.012, fs=6.6):
    """series: list of (values, colour); bars with depth and the value printed above the front face"""
    n = len(series); y1 = ax.get_ylim()[1]
    for k, (vals, col) in enumerate(series):
        for i, v in enumerate(vals):
            xc = i + (k - (n - 1) / 2) * (width + gap)
            bar3d(ax, xc - width / 2, xc + width / 2, 0, v, col)
            ax.text(xc, v + y1 * (dyfrac + 0.03), fmt.format(v), ha="center", va="bottom", fontsize=fs, color=INK, zorder=6)
    ax.set_xticks(range(len(groups))); ax.set_xticklabels(groups, color=INK); ax.tick_params(axis="x", length=0)

# ---- throughput of the three Granum engines ---------------------------------------------------
fig, ax = plt.subplots(figsize=(3.7, 2.9))
ax.set_xlim(-0.6, 1.6); ax.set_ylim(0, 44); yaxis(ax); floor(ax)
grouped(ax, ["2,368 particles", "23,599 particles"], [([2.214, 2.256], BLUE), ([13.198, 22.951], ORANGE), ([7.048, 12.763], AQUA)])
ax.set_ylabel("Million particle-steps per second")
legend3d(ax, [(sym_cpu(BLUE), "CPU engine, 16 threads"), (sym_gpu(ORANGE), "wgpu engine (Radeon)"), (sym_stack(AQUA), "CUDA engine on Telluda (Radeon)")])
save(fig, "fig3_speed")

# ---- router: time per launch on three routes ---------------------------------------------------
fig, ax = plt.subplots(figsize=(3.9, 3.0))
ax.set_xlim(-0.6, 2.6); ax.set_ylim(0, 12.2); yaxis(ax); floor(ax)
grouped(ax, ["saxpy\n(float)", "daxpy\n(double)", "dnorm\n(double, sqrt, divide)"],
        [([0.47, 1.44, 7.72], BLUE), ([2.22, 3.90, 5.41], ORANGE), ([0.77, 1.96, 6.16], AQUA)], fmt="{:.2f}", fs=6.2)
ax.set_ylabel("Time per launch (ms)"); ax.tick_params(axis="x", labelsize=7)
legend3d(ax, [(sym_gpu(BLUE), "GPU route"), (sym_cpu(ORANGE), "CPU route (idle cores)"), (sym_fork(), "Router (auto)")])
save(fig, "fig4_router")

# ---- sparse Cholesky on the Radeon ---------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.9), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.3})
n = [8000, 27000, 64000, 125000, 216000]; rate = [5.93, 18.63, 33.56, 49.38, 39.64]
a1.set_xscale("log"); a1.set_xlim(6000, 480000); a1.set_ylim(0, 150); yaxis(a1); floor(a1)
ribbon(a1, n, rate, BLUE, lw=1.8)
a1.plot(n, rate, ls="none", marker="o", ms=4.6, mfc=BLUE, mec="white", mew=0.8, zorder=5)
a1.plot([333234], [121.0], ls="none", marker="s", ms=6, mfc=ORANGE, mec="white", mew=0.8, zorder=5)
a1.annotate("121", (333234, 121.0), textcoords="offset points", xytext=(-17, -3), fontsize=6.8, color=INK)
a1.set_xlabel("Unknowns"); a1.set_ylabel("Factorisation rate (GFLOP/s)")
legend3d(a1, [(sym_mesh(BLUE), "grid Laplacian, G x G x G"), (sym_mesh(ORANGE), "Tellus3D stiffness matrix")])
cases = ["grid\n27,000", "grid\n125,000", "Tellus3D\n333,234"]
cpu = [0.785, 3.034, 47.6]; gpu = [0.153, 1.896, 14.4]
a2.set_yscale("log"); a2.set_xlim(-0.75, 2.75); a2.set_ylim(0.08, 6000); yaxis(a2); floor(a2)
w = 0.3
for k, (c, g) in enumerate(zip(cpu, gpu)):
    bar3d(a2, k - w - 0.09, k - 0.09, 0.08, c, BLUE); bar3d(a2, k + 0.09, k + w + 0.09, 0.08, g, ORANGE)
    a2.text(k - w / 2 - 0.09, c * 1.45, f"{c:g}", ha="center", va="bottom", fontsize=6.2, color=INK, zorder=6)
    a2.text(k + w / 2 + 0.13, g * 1.45, f"{g:g}", ha="center", va="bottom", fontsize=6.2, color=INK, zorder=6)
a2.set_xticks(range(3)); a2.set_xticklabels(cases, color=INK, fontsize=7); a2.tick_params(axis="x", length=0)
a2.set_ylabel("Factorisation time (s)")
legend3d(a2, [(sym_cpu(BLUE), "Tellus3D CPU Cholesky, 16 threads"), (sym_stack(ORANGE), "Telluda on the Radeon (FP32)")])
save(fig, "fig5_dss")

# ---- YOLOv8n inference ---------------------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.2, 2.7), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
tac = ["direct", "direct16", "direct8", "tiled", "direct4", "specialised", "row tiled, 8 ch", "row tiled, 4 ch", "best per layer"]
val = [76.2, 37.2, 36.8, 46.5, 29.2, 21.2, 17.4, 11.8, 11.2]
order = sorted(range(len(tac)), key=lambda i: -val[i])
a1.set_xlim(0, 96); a1.set_ylim(len(tac) - 0.4, -0.75)
a1.grid(axis="x", color=GRID, lw=0.5, zorder=0); a1.set_axisbelow(True)
for y, i in enumerate(order):
    barh3d(a1, y + 0.3, y - 0.3, 0, val[i], AQUA if tac[i] == "best per layer" else BLUE)
    a1.text(val[i] + 2.6, y - 0.06, f"{val[i]:.1f}", va="center", fontsize=6.8, color=INK, zorder=6)
a1.set_yticks(range(len(tac))); a1.set_yticklabels([tac[i] for i in order], color=INK, fontsize=7); a1.tick_params(axis="y", length=0)
a1.set_xlabel("Sum over the 64 convolution layers, each timed alone (ms)")
eng = ["PyTorch\nCPU", "ONNX RT\nCPU", "PyTorch\nMPS", "Telluda\nrow tiled"]
t = [116.0, 48.3, 39.0, 13.2]; cols = [BLUE, BLUE, BLUE, ORANGE]
a2.set_xlim(-0.6, 3.6); a2.set_ylim(0, 170); yaxis(a2); floor(a2)
for k, v in enumerate(t):
    bar3d(a2, k - 0.3, k + 0.3, 0, v, cols[k])
    a2.text(k, v + 7, f"{v:g}", ha="center", va="bottom", fontsize=6.8, color=INK, zorder=6)
a2.set_xticks(range(4)); a2.set_xticklabels(eng, color=INK, fontsize=6.5); a2.tick_params(axis="x", length=0)
a2.set_ylabel("Time per image (ms)")
legend3d(a2, [(sym_cpu(BLUE), "other engines"), (sym_stack(ORANGE), "Telluda on the Radeon")], x=0.34)
save(fig, "fig6_yolo")

# ---- YOLOv8n fine-tuning, Telluda against PyTorch on the same batches ----------------------------
log = json.load(open("data/yolo_train_log.json"))
h = log["hist"]; st = list(range(1, len(h) + 1))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.8, 3.7), sharex=True, gridspec_kw={"height_ratios": [2.0, 1], "hspace": 0.16})
a1.set_xlim(-2, 103); a1.set_ylim(7.5, 20.5); yaxis(a1); floor(a1)
ribbon(a1, st, [v[1] for v in h], BLUE, lw=2.0)
a1.plot(st, [v[0] for v in h], color=ORANGE, lw=1.0, zorder=5)
a1.set_ylabel("Training loss")
legend3d(a1, [(sym_cpu(BLUE), "PyTorch on the CPU"), (sym_stack(ORANGE), "Telluda on the Radeon")], x=0.42, y=1.02, dy=0.125)
rdiff = [max(abs(v[0] - v[1]) / v[1], 1e-8) for v in h]
a2.set_yscale("log"); a2.set_xlim(-2, 103); a2.set_ylim(5e-9, 1); yaxis(a2)
ribbon(a2, st, rdiff, ORANGE, lw=1.0, k=0.6)
a2.set_ylabel("Relative difference"); a2.set_xlabel("Training step")
fig.align_ylabels([a1, a2])
save(fig, "fig7_train")
