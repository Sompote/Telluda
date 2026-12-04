"""Fine-tune YOLOv8n on telluda and, on the same batches with the same SGD, in PyTorch on the CPU.
usage: train_demo.py EPOCHS [DATA.yaml] [IMGSZ] [BATCH] [LR]
"""
import sys, os, time, copy, json, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutrain
epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 30
data = sys.argv[2] if len(sys.argv) > 2 else "coco8.yaml"
imgsz = int(sys.argv[3]) if len(sys.argv) > 3 else 320
bs = int(sys.argv[4]) if len(sys.argv) > 4 else 4
lr = float(sys.argv[5]) if len(sys.argv) > 5 else 0.002
out = os.environ.get("CUTRAIN_OUT", "/tmp/cutrain")
tr, fused = cutrain.setup(data=data, imgsz=imgsz, batch=bs, epochs=epochs, out=out)
ref = copy.deepcopy(fused)                        # the same network trained by PyTorch
init = copy.deepcopy(fused)
convs = [m for n, m in ref.named_modules() if isinstance(m, torch.nn.Conv2d) and not n.endswith("dfl.conv")]
opt = torch.optim.SGD([dict(params=[m.weight for m in convs], weight_decay=5e-4), dict(params=[m.bias for m in convs], weight_decay=0.0)], lr=lr, momentum=0.9)
eng = cutrain.Engine(fused)
print(f"device {eng.cu.device}; {data}, {len(tr.train_loader)} batches per epoch of {bs} images at {imgsz} px, SGD lr {lr}, momentum 0.9")
hist, tg, tc = [], [], []
for ep in range(epochs):
    tr.train_loader.sampler.set_epoch(ep) if hasattr(tr.train_loader.sampler, "set_epoch") else None
    for batch in tr.train_loader:
        batch = tr.preprocess_batch(batch)
        img = batch["img"].numpy()
        t = time.time()
        outs = eng.forward(img); o_np = [eng.cu.download(o.d) for o in outs]
        t1 = time.time()
        loss, items, grads = cutrain.loss_and_grads(tr, o_np, batch)
        t2 = time.time()
        eng.backward(grads); eng.step(lr); eng.cu.sync()
        t3 = time.time()
        tg.append((t1 - t, t2 - t1, t3 - t2))
        t = time.time()
        l2, _ = tr.model.criterion(ref(batch["img"]), batch); opt.zero_grad(); l2.sum().backward(); opt.step()
        tc.append(time.time() - t)
        hist.append((loss, float(l2.sum())))
    if ep < 3 or (ep + 1) % max(1, epochs // 10) == 0:
        print(f"epoch {ep + 1:3d}: loss telluda {hist[-1][0]:9.4f}   PyTorch {hist[-1][1]:9.4f}   difference {abs(hist[-1][0] - hist[-1][1]) / hist[-1][1]:.1e}")
eng.pull()
a = np.array(tg[1:] or tg); c = np.array(tc[1:] or tc)
print(f"time per step on telluda: forward {np.median(a[:, 0]) * 1e3:.0f} ms, loss on the host {np.median(a[:, 1]) * 1e3:.0f} ms, backward and update {np.median(a[:, 2]) * 1e3:.0f} ms, total {np.median(a.sum(1)) * 1e3:.0f} ms; PyTorch CPU step {np.median(c) * 1e3:.0f} ms")
wd = max(float((p["mod"].weight - q.weight).abs().max() / q.weight.abs().max()) for p, q in zip(eng.params, convs))
print(f"trained weights: largest relative difference between telluda and PyTorch over all layers {wd:.2e}")
h = np.array(hist)
print(f"loss: first step {h[0, 0]:.3f}, last step {h[-1, 0]:.3f} (telluda); {h[0, 1]:.3f} to {h[-1, 1]:.3f} (PyTorch)")
json.dump(dict(hist=hist, tg=tg, tc=tc), open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "train_log.json"), "w"))
if os.environ.get("CUTRAIN_VAL", "1") == "1":
    from ultralytics import YOLO
    for name, m in (("pretrained", init), ("telluda", fused), ("PyTorch", ref)):
        y = YOLO(os.path.join(os.path.dirname(os.path.abspath(__file__)), "yolov8n.pt")); y.model = copy.deepcopy(m).eval()
        r = y.val(data=data, imgsz=imgsz, batch=bs, device="cpu", workers=0, plots=False, verbose=False, project=out, name="val", exist_ok=True)
        print(f"validation, {name}: mAP50 {r.box.map50:.4f}, mAP50-95 {r.box.map:.4f}")
