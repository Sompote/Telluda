"""Repeats the same forward and backward pass and compares every result bit for bit with the first."""
import sys, os, numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutrain
reps = int(sys.argv[1]) if len(sys.argv) > 1 else 30
tr, fused = cutrain.setup(out=os.environ.get("CUTRAIN_OUT", "/tmp/cutrain"))
batch = tr.preprocess_batch(next(iter(tr.train_loader)))
img = batch["img"].numpy()
eng = cutrain.Engine(fused)
first_o = first_g = None
bad_f = bad_b = 0
which = {}
for r in range(reps):
    outs = eng.forward(img); o = [eng.cu.download(v.d) for v in outs]
    if first_o is None:
        first_o = o; loss, items, grads = cutrain.loss_and_grads(tr, o, batch)
    elif any(not np.array_equal(a, b) for a, b in zip(o, first_o)): bad_f += 1
    eng.backward(grads)
    g = {p["name"] + k: eng.cu.download(p[k]) for p in eng.params for k in ("gw", "gb")}
    if first_g is None: first_g = g
    else:
        diff = [n for n in g if not np.array_equal(g[n], first_g[n])]
        if diff:
            bad_b += 1
            for n in diff: which[n] = which.get(n, 0) + 1
            if bad_b == 1:
                n = diff[-1]; d = np.abs(g[n] - first_g[n]); print("first deviation, repetition", r, ":", len(diff), "tensors differ; last in network order", n, "max abs diff %.3e of max %.3e, %d of %d values" % (d.max(), np.abs(first_g[n]).max(), int((d > 0).sum()), d.size))
print("forward repetitions that differ:", bad_f, "of", reps - 1, "| backward repetitions that differ:", bad_b, "of", reps - 1)
if which:
    names = [p["name"] + k for p in eng.params for k in ("gw", "gb")]
    hit = [n for n in names if n in which]
    print("tensors that ever differed:", len(hit), "of", len(names), "| last (closest to the loss):", hit[-1], "| first:", hit[0])
