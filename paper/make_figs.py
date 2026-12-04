"""Figures for manu.tex. Data: paper/data (Granum Chung-Ooi run on Telluda, 4 Dec 2026)."""
import csv
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"   # validated categorical order
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": MUTED, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6, "pdf.fonttype": 42})

# ---- Fig. 1: pipeline ----------------------------------------------------------------
fig, ax = plt.subplots(figsize=(7.0, 3.1))
ax.set_xlim(0, 100); ax.set_ylim(0, 44); ax.axis("off")
def box(x, y, w, h, title, lines, fc="#ffffff", ec=MUTED):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.2", fc=fc, ec=ec, lw=0.8))
    ax.text(x + w / 2, y + h - 2.6, title, ha="center", va="center", fontsize=8, fontweight="bold", color=INK)
    for k, l in enumerate(lines):
        ax.text(x + w / 2, y + h - 6.2 - 3.3 * k, l, ha="center", va="center", fontsize=6.8, color=INK)
def arrow(x0, y0, x1, y1, label=None, dy=1.6):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=9, lw=0.9, color=INK))
    if label: ax.text((x0 + x1) / 2, (y0 + y1) / 2 + dy, label, ha="center", va="center", fontsize=6.5, color=MUTED)
box(1, 27, 18, 15, "Host program", ["unmodified CUDA", "driver-API calls"])
box(1, 3, 18, 15, "CUDA C kernels", ["source string passed", "to NVRTC at run time"])
box(26, 3, 20, 15, "clang (NVPTX)", ["CUDA C to PTX, behind", "the NVRTC entry points"], fc="#eef5fd", ec=BLUE)
box(54, 3, 21, 15, "PTX translator", ["parse, structure control", "flow, emit one source"], fc="#eef5fd", ec=BLUE)
box(26, 27, 49, 15, "Telluda runtime and job router", ["device address space: GPU copy and host mirror",
                                                  "idle-core monitor, measured speed per kernel",
                                                  "each launch placed on the GPU or on idle cores"], fc="#eef5fd", ec=BLUE)
box(83, 25, 16, 17, "Metal GPU", ["compute pipelines", "AMD or Intel GPU"])
box(83, 3, 16, 17, "Host cores", ["same source built", "as C++, threads"])
arrow(19.6, 34.5, 25.6, 34.5); arrow(10, 18.6, 10, 26.6)
arrow(19.6, 10.5, 25.6, 10.5); arrow(46.6, 10.5, 53.6, 10.5, "PTX", dy=2.0); arrow(75.6, 10.5, 82.6, 10.5, "source", dy=2.0)
arrow(75.6, 36.5, 82.6, 36.5, "launch", dy=2.0); arrow(75.6, 30.0, 82.6, 18.5); arrow(64.5, 18.6, 64.5, 26.6)
ax.text(65.7, 22.6, "kernel table", fontsize=6.5, color=MUTED, va="center")
ax.text(11.2, 22.6, "source", fontsize=6.5, color=MUTED, va="center")
fig.savefig("fig1_pipeline.pdf", bbox_inches="tight"); fig.savefig("fig1_pipeline.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Fig. 2: Chung-Ooi test 2 force history -------------------------------------------
def rd(name):
    r = list(csv.DictReader(open(f"data/{name}")))
    return [float(x["t_us"]) for x in r], [float(x["force_kN"]) for x in r]
tc, fc_ = rd("t2_cpu.csv"); tg, fg = rd("t2_cuda.csv")
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.4, 3.6), sharex=True, gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
a1.plot(tc, fc_, color=BLUE, lw=2.0, label="CPU engine (double precision)")
a1.plot(tg[::8], fg[::8], ls="none", marker="o", ms=3.4, mfc=ORANGE, mec="white", mew=0.5, label="CUDA engine on Telluda (Radeon)")
a1.set_ylabel("Wall force (kN)"); a1.set_ylim(0, 13); a1.grid(axis="y", color=GRID, lw=0.5); a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=6.8, loc="lower center", handlelength=1.6)
diff = [1e3 * (g - c) for g, c in zip(fg, fc_)]
a2.axhline(0, color=MUTED, lw=0.6)
a2.plot(tc, diff, color=ORANGE, lw=1.0)
a2.set_ylabel("GPU minus CPU (N)"); a2.set_xlabel("Time (µs)"); a2.grid(axis="y", color=GRID, lw=0.5); a2.set_axisbelow(True)
fig.align_ylabels([a1, a2])
fig.savefig("fig2_test2.pdf", bbox_inches="tight"); fig.savefig("fig2_test2.png", dpi=170, bbox_inches="tight"); plt.close(fig)
print("test 2: max |diff| = %.1f N at peak force %.1f N" % (max(abs(d) for d in diff), 1e3 * max(fc_)))

# ---- Fig. 3: throughput ------------------------------------------------------------------
fig, ax = plt.subplots(figsize=(3.4, 2.5))
sizes = ["2,368 particles", "23,599 particles"]
data = {"CPU engine, 16 threads": ([2.214, 2.256], BLUE), "wgpu engine (Radeon)": ([13.198, 22.951], ORANGE), "CUDA engine on Telluda (Radeon)": ([7.048, 12.763], AQUA)}
w = 0.24
for k, (name, (vals, col)) in enumerate(data.items()):
    xs = [i + (k - 1) * (w + 0.03) for i in range(2)]
    ax.bar(xs, vals, width=w, color=col, label=name, edgecolor="white", linewidth=0.8)
    for x, v in zip(xs, vals): ax.text(x, v + 0.4, f"{v:.1f}", ha="center", va="bottom", fontsize=6.8, color=INK)
ax.set_xticks(range(2)); ax.set_xticklabels(sizes, color=INK); ax.set_ylabel("Million particle-steps per second")
ax.set_ylim(0, 26); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.32), handlelength=1.2)
fig.savefig("fig3_speed.pdf", bbox_inches="tight"); fig.savefig("fig3_speed.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Fig. 4: router, time per launch on three routes (one session, 200 launches of 4,000,000 elements) ----
fig, ax = plt.subplots(figsize=(3.6, 2.7))
kern = ["saxpy\n(float)", "daxpy\n(double)", "dnorm\n(double, sqrt, divide)"]
data = {"GPU route": ([0.47, 1.44, 7.72], BLUE), "CPU route (idle cores)": ([2.22, 3.90, 5.41], ORANGE), "Router (auto)": ([0.77, 1.96, 6.16], AQUA)}
w = 0.24
for k, (name, (vals, col)) in enumerate(data.items()):
    xs = [i + (k - 1) * (w + 0.03) for i in range(3)]
    ax.bar(xs, vals, width=w, color=col, label=name, edgecolor="white", linewidth=0.8)
    for x, v in zip(xs, vals): ax.text(x, v + 0.12, f"{v:.2f}", ha="center", va="bottom", fontsize=6.3, color=INK)
ax.set_xticks(range(3)); ax.set_xticklabels(kern, color=INK, fontsize=7); ax.set_ylabel("Time per launch (ms)")
ax.set_ylim(0, 8.6); ax.grid(axis="y", color=GRID, lw=0.5); ax.set_axisbelow(True); ax.tick_params(axis="x", length=0)
ax.legend(frameon=False, fontsize=6.8, loc="upper center", bbox_to_anchor=(0.5, 1.3), handlelength=1.2)
fig.savefig("fig4_router.pdf", bbox_inches="tight"); fig.savefig("fig4_router.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Fig. 5: sparse Cholesky on the Radeon ------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.6), gridspec_kw={"width_ratios": [1.15, 1], "wspace": 0.32})
n = [8000, 27000, 64000, 125000, 216000]
rate = [5.93, 18.63, 33.56, 49.38, 39.64]
a1.plot(n, rate, color=BLUE, lw=2.0, marker="o", ms=5, mec="white", mew=0.8, label="grid Laplacian, G x G x G")
a1.plot([333234], [121.0], ls="none", marker="s", ms=6, mfc=ORANGE, mec="white", mew=0.8, label="Tellus3D stiffness matrix")
a1.annotate("121", (333234, 121.0), textcoords="offset points", xytext=(-16, -3), fontsize=6.8, color=INK)
a1.set_xscale("log"); a1.set_xlabel("Unknowns"); a1.set_ylabel("Factorisation rate (GFLOP/s)")
a1.set_ylim(0, 135); a1.grid(axis="y", color=GRID, lw=0.5); a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=6.8, loc="upper left", handlelength=1.6)
cases = ["grid\n27,000", "grid\n125,000", "Tellus3D\n333,234"]
cpu = [0.785, 3.034, 47.6]; gpu = [0.153, 1.896, 14.4]
w = 0.34
for k, (c, g) in enumerate(zip(cpu, gpu)):
    a2.bar(k - w / 2 - 0.015, c, width=w, color=BLUE, edgecolor="white", linewidth=0.8, label="Tellus3D CPU Cholesky, 16 threads" if k == 0 else None)
    a2.bar(k + w / 2 + 0.015, g, width=w, color=ORANGE, edgecolor="white", linewidth=0.8, label="Telluda on the Radeon (FP32)" if k == 0 else None)
    a2.text(k - w / 2 - 0.015, c * 1.12, f"{c:g}", ha="center", va="bottom", fontsize=6.5, color=INK)
    a2.text(k + w / 2 + 0.015, g * 1.12, f"{g:g}", ha="center", va="bottom", fontsize=6.5, color=INK)
a2.set_yscale("log"); a2.set_ylim(0.08, 1500); a2.set_xticks(range(3)); a2.set_xticklabels(cases, color=INK, fontsize=7)
a2.set_ylabel("Factorisation time (s)"); a2.grid(axis="y", color=GRID, lw=0.5); a2.set_axisbelow(True); a2.tick_params(axis="x", length=0)
a2.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.2)
fig.savefig("fig5_dss.pdf", bbox_inches="tight"); fig.savefig("fig5_dss.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Fig. 6: YOLOv8n inference ---------------------------------------------------------------
fig, (a1, a2) = plt.subplots(1, 2, figsize=(7.0, 2.5), gridspec_kw={"width_ratios": [1.25, 1], "wspace": 0.42})
tac = ["direct", "direct16", "direct8", "tiled", "direct4", "specialised", "best per layer"]
val = [81.0, 39.1, 36.8, 48.8, 31.5, 25.0, 21.1]
order = sorted(range(len(tac)), key=lambda i: -val[i])
ys = list(range(len(tac)))
a1.barh(ys, [val[i] for i in order], height=0.62, color=[AQUA if tac[i] == "best per layer" else BLUE for i in order], edgecolor="white", linewidth=0.8)
for y, i in zip(ys, order): a1.text(val[i] + 1.2, y, f"{val[i]:.1f}", va="center", fontsize=6.8, color=INK)
a1.set_yticks(ys); a1.set_yticklabels([tac[i] for i in order], color=INK, fontsize=7); a1.invert_yaxis()
a1.set_xlabel("Sum over the 64 convolution layers, each timed alone (ms)"); a1.set_xlim(0, 92)
a1.grid(axis="x", color=GRID, lw=0.5); a1.set_axisbelow(True); a1.tick_params(axis="y", length=0)
eng = ["PyTorch\nCPU", "PyTorch\nMPS", "ONNX RT\nCPU", "Telluda\ntuned"]
t = [129.0, 44.7, 35.7, 35.7]
a2.bar(range(4), t, width=0.6, color=[BLUE, BLUE, BLUE, ORANGE], edgecolor="white", linewidth=0.8)
for k, v in enumerate(t): a2.text(k, v + 2.5, f"{v:g}", ha="center", va="bottom", fontsize=6.8, color=INK)
a2.set_xticks(range(4)); a2.set_xticklabels(eng, color=INK, fontsize=6.8); a2.set_ylabel("Time per image (ms)")
a2.set_ylim(0, 145); a2.grid(axis="y", color=GRID, lw=0.5); a2.set_axisbelow(True); a2.tick_params(axis="x", length=0)
fig.savefig("fig6_yolo.pdf", bbox_inches="tight"); fig.savefig("fig6_yolo.png", dpi=170, bbox_inches="tight"); plt.close(fig)

# ---- Fig. 7: YOLOv8n fine-tuning, Telluda against PyTorch on the same batches ----------------
import json
log = json.load(open("data/yolo_train_log.json"))
h = log["hist"]; st = list(range(1, len(h) + 1))
fig, (a1, a2) = plt.subplots(2, 1, figsize=(3.6, 3.5), sharex=True, gridspec_kw={"height_ratios": [2.0, 1], "hspace": 0.14})
a1.plot(st, [v[1] for v in h], color=BLUE, lw=2.0, label="PyTorch on the CPU")
a1.plot(st, [v[0] for v in h], color=ORANGE, lw=1.0, label="Telluda on the Radeon")
a1.set_ylabel("Training loss"); a1.grid(axis="y", color=GRID, lw=0.5); a1.set_axisbelow(True)
a1.legend(frameon=False, fontsize=6.8, loc="upper right", handlelength=1.6)
rd = [max(abs(v[0] - v[1]) / v[1], 1e-8) for v in h]
a2.plot(st, rd, color=ORANGE, lw=1.0)
a2.set_yscale("log"); a2.set_ylim(5e-9, 1); a2.set_ylabel("Relative difference"); a2.set_xlabel("Training step")
a2.grid(axis="y", color=GRID, lw=0.5); a2.set_axisbelow(True)
fig.align_ylabels([a1, a2])
fig.savefig("fig7_train.pdf", bbox_inches="tight"); fig.savefig("fig7_train.png", dpi=170, bbox_inches="tight"); plt.close(fig)
