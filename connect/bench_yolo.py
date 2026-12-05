"""Speed of the unmodified Ultralytics YOLOv8n: Telluda connector against PyTorch (CPU, MPS) and ONNX Runtime.
Engines take turns in one process. usage: bench_yolo.py [ROUNDS]"""
import sys, os, time, copy, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telluda_torch
from ultralytics import YOLO
rounds = int(sys.argv[1]) if len(sys.argv) > 1 else 12
model = YOLO("yolov8n.pt").model.eval()
x = torch.rand(1, 3, 640, 640)
eng = {}
with torch.no_grad():
    ref = model(x)[0]
    fast = telluda_torch.compile(model)
    print(f"connector output against PyTorch CPU: max abs difference {(fast(x)[0] - ref).abs().max():.2e} (max |value| {ref.abs().max():.0f})")
    eng["Telluda connector (Radeon)"] = lambda: fast(x)[0]      # every engine delivers the detections to the host
    eng["PyTorch CPU"] = lambda: model(x)[0]
    if torch.backends.mps.is_available():
        mm = copy.deepcopy(model).to("mps")
        eng["PyTorch MPS (Radeon)"] = lambda: mm(x.to("mps"))[0].cpu()
    if os.path.exists("yolov8n.onnx"):
        import onnxruntime as ort
        s = ort.InferenceSession("yolov8n.onnx", providers=["CPUExecutionProvider"]); xn = x.numpy()
        eng["ONNX Runtime CPU"] = lambda: s.run(None, {"images": xn})
    for f in eng.values():
        for _ in range(4): f()
    T = {k: [] for k in eng}
    for r in range(rounds):
        for k, f in eng.items():
            for _ in range(5):
                t = time.perf_counter(); f(); T[k].append(time.perf_counter() - t)
base = np.median(T["Telluda connector (Radeon)"])
print(f"torch {torch.__version__}, {torch.get_num_threads()} threads, load {os.getloadavg()[0]:.1f}, {rounds * 5} images per engine")
for k, v in T.items(): print(f"  {k:28s} median {np.median(v) * 1e3:6.1f} ms   min {min(v) * 1e3:6.1f}   ratio {np.median(v) / base:5.2f}")
