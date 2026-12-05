"""Training steps of the unmodified Ultralytics YOLOv8n through the Telluda connector, against plain PyTorch.
The model, its batch normalisation in training mode, the package's loss and the optimiser are used as they are.
usage: test_yolo_train.py [STEPS]   (run from the folder with yolov8n.pt and a saved batch bench_batch_320_4.pt)"""
import sys, os, time, copy, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telluda_torch
from ultralytics.models.yolo.detect import DetectionTrainer
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 8
tr = DetectionTrainer(overrides=dict(model="yolov8n.pt", data="coco8.yaml", imgsz=320, batch=4, workers=0, device="cpu", epochs=1, amp=False,
                                     plots=False, project="/tmp/telluda_torch_train", name="run", exist_ok=True, verbose=False))
tr._setup_train(world_size=1)
model = tr.model.train()                                  # the trainer's own model object
crit = model.init_criterion()
batch = torch.load("bench_batch_320_4.pt") if os.path.exists("bench_batch_320_4.pt") else tr.preprocess_batch(next(iter(tr.train_loader)))
ref = copy.deepcopy(model)
fast = telluda_torch.compile(model)                       # the one line
opt_a = torch.optim.SGD(model.parameters(), lr=5e-5, momentum=0.9)
opt_b = torch.optim.SGD(ref.parameters(), lr=5e-5, momentum=0.9)

def step(net, opt, first):
    t0 = time.perf_counter(); preds = net(batch["img"])
    t1 = time.perf_counter(); loss, _ = crit(preds, batch); loss = loss.sum()
    t2 = time.perf_counter(); opt.zero_grad(); loss.backward()
    t3 = time.perf_counter()
    g = [p.grad.clone() for p in (model if net is fast else ref).parameters() if p.grad is not None] if first else None
    opt.step()
    return loss.item(), (t1 - t0, t2 - t1, t3 - t2, time.perf_counter() - t3), g

la, _, ga = step(fast, opt_a, True)
lb, _, gb = step(ref, opt_b, True)
rel = [((a - b).abs().max() / (b.abs().max() + 1e-30)).item() for a, b in zip(ga, gb)]
print(f"first step: loss {la:.5f} through the connector, {lb:.5f} in PyTorch; {len(ga)} gradient tensors, largest relative difference {max(rel):.2e}, median {np.median(rel):.2e}")
TA, TB, LA, LB = [], [], [la], [lb]
for s in range(steps):
    l, t, _ = step(fast, opt_a, False); TA.append(t); LA.append(l)
    l, t, _ = step(ref, opt_b, False); TB.append(t); LB.append(l)
a, b = np.median(np.array(TA), 0) * 1e3, np.median(np.array(TB), 0) * 1e3
print("losses connector:", " ".join(f"{v:.4f}" for v in LA))
print("losses PyTorch:  ", " ".join(f"{v:.4f}" for v in LB))
for name, v in (("Telluda connector", a), ("PyTorch CPU", b)):
    print(f"  {name:18s} forward {v[0]:7.1f} ms | loss {v[1]:6.1f} | backward {v[2]:7.1f} | update {v[3]:5.1f} | step {v.sum():7.1f} ms")
print(f"load {os.getloadavg()[0]:.1f}; running mean of the first batch norm differs by {(model.model[0].bn.running_mean - ref.model[0].bn.running_mean).abs().max().item():.2e}")
if telluda_torch.PROFILE:
    n = steps + 1; tot = 0.0
    print("profile of the connector, ms per step (each step synchronised):")
    for k, v in sorted(telluda_torch.profile.items(), key=lambda kv: -kv[1])[:14]: print(f"  {k:40s} {v / n * 1e3:7.2f}"); tot += v
    print(f"  sum of all labels {sum(telluda_torch.profile.values()) / n * 1e3:.1f}")
