"""Unmodified Ultralytics YOLOv8n through the Telluda compile backend, checked against PyTorch on the CPU.
usage: test_yolo_infer.py [IMAGES]   (run with the Python that has torch and ultralytics)"""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telluda_torch
from ultralytics import YOLO
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
model = YOLO("yolov8n.pt").model.eval()                 # the package's own model object, not fused, not edited
x = torch.rand(1, 3, 640, 640)
with torch.no_grad():
    ref = model(x)[0]
    fast = telluda_torch.compile(model)                   # the one line
    t = time.perf_counter(); out = fast(x)[0]; first = time.perf_counter() - t
    d = (out - ref).abs()
    print(f"first call {first:.1f} s (graph capture and kernel build); max abs difference from PyTorch CPU {d.max():.3e} (max |value| {ref.abs().max():.0f})")
    T = {"telluda": [], "cpu": []}
    for r in range(reps // 5):
        for name, f in (("telluda", fast), ("cpu", model)):
            for _ in range(5):
                t = time.perf_counter(); f(x)[0]; T[name].append(time.perf_counter() - t)   # the detections are read
print(f"telluda_torch.compile(model): median {np.median(T['telluda']) * 1e3:.1f} ms, min {min(T['telluda']) * 1e3:.1f} | "
      f"PyTorch CPU: median {np.median(T['cpu']) * 1e3:.1f} ms, min {min(T['cpu']) * 1e3:.1f} | load {os.getloadavg()[0]:.1f}")
