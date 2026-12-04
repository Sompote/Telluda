"""Time of one YOLOv8n training step, split into forward, loss, backward and update, on the same batch:
the Telluda engine (route from TELLUDA_ROUTE) and PyTorch on the CPU. usage: bench_train.py [STEPS] [IMGSZ] [BATCH]"""
import sys, os, time, copy, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutrain
steps = int(sys.argv[1]) if len(sys.argv) > 1 else 10
imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 320
bs = int(sys.argv[3]) if len(sys.argv) > 3 else 4
tr, fused = cutrain.setup(imgsz=imgsz, batch=bs, out=os.environ.get("CUTRAIN_OUT", "/tmp/cutrain"))
# one saved batch, so that every run times the same data (the augmentation is not reproducible between processes)
bf = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"bench_batch_{imgsz}_{bs}.pt")
if os.path.exists(bf): batch = torch.load(bf)
else:
    batch = tr.preprocess_batch(next(iter(tr.train_loader))); torch.save(batch, bf)
img = batch["img"].numpy()
ref = copy.deepcopy(fused)
convs = [m for n, m in ref.named_modules() if isinstance(m, torch.nn.Conv2d) and not n.endswith("dfl.conv")]
opt = torch.optim.SGD([dict(params=[m.weight for m in convs], weight_decay=5e-4), dict(params=[m.bias for m in convs], weight_decay=0.0)], lr=5e-5, momentum=0.9)
eng = cutrain.Engine(fused)
route = os.environ.get("TELLUDA_ROUTE", "gpu")
T, L = [], []
for s in range(steps + 2):
    t0 = time.perf_counter(); outs = eng.forward(img); o_np = [eng.cu.download(o.d) for o in outs]
    t1 = time.perf_counter(); loss, items, grads = cutrain.loss_and_grads(tr, o_np, batch)
    t2 = time.perf_counter(); eng.backward(grads); eng.cu.sync()
    t3 = time.perf_counter(); eng.step(5e-5); eng.cu.sync()
    t4 = time.perf_counter(); T.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3)); L.append(loss)
a = np.median(np.array(T[2:]), 0) * 1e3
print(f"RESULT Telluda route {route:4s} ({eng.cu.device}): forward {a[0]:7.1f} ms | loss {a[1]:6.1f} | backward {a[2]:7.1f} | update {a[3]:6.1f} | step {a.sum():7.1f} ms   (loss {loss:.4f})")
import hashlib
print("LOSSES", " ".join("%.5f" % v for v in L), "| batch checksum", hashlib.sha1(img.tobytes()).hexdigest()[:10], "| labels", len(batch["cls"]))
if os.environ.get("BENCH_TORCH", "1") == "1":
    P = []
    for s in range(steps + 2):
        t0 = time.perf_counter(); out = ref(batch["img"])
        t1 = time.perf_counter(); l, _ = tr.model.criterion(out, batch); l = l.sum()
        t2 = time.perf_counter(); opt.zero_grad(); l.backward()
        t3 = time.perf_counter(); opt.step()
        t4 = time.perf_counter(); P.append((t1 - t0, t2 - t1, t3 - t2, t4 - t3))
    b = np.median(np.array(P[2:]), 0) * 1e3
    print(f"RESULT PyTorch {torch.__version__} CPU, {torch.get_num_threads()} threads: forward {b[0]:7.1f} ms | loss {b[1]:6.1f} | backward {b[2]:7.1f} | update {b[3]:6.1f} | step {b.sum():7.1f} ms")
