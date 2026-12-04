"""Checks of the training engine against PyTorch: forward outputs and every gradient on one batch."""
import sys, os, time, numpy as np, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cutrain
tr, fused = cutrain.setup(out=os.environ.get("CUTRAIN_OUT", "/tmp/cutrain"))
batch = tr.preprocess_batch(next(iter(tr.train_loader)))
img = batch['img'].numpy()
print('batch', img.shape, 'labels', len(batch['cls']))
eng = cutrain.Engine(fused)
print('device', eng.cu.device, '| parameter tensors', 2 * len(eng.params), '| trainable values', sum(p['w'].size + p['b'].size for p in eng.params))
t = time.time(); outs = eng.forward(img); o_np = [eng.cu.download(o.d) for o in outs]; tf = time.time() - t
ref = fused(batch['img'])
print('forward: %.0f ms, %d launches; max abs difference of the three head outputs from PyTorch: %s (max |value| %.1f)' % (tf * 1e3, eng.cu.launches, ['%.2e' % float(np.abs(a - b.detach().numpy()).max()) for a, b in zip(o_np, ref)], max(float(b.abs().max()) for b in ref)))
loss, items, grads = cutrain.loss_and_grads(tr, o_np, batch)
n0 = eng.cu.launches; t = time.time(); eng.backward(grads); eng.cu.sync(); tb = time.time() - t
lref, _ = tr.model.criterion(ref, batch); fused.zero_grad(); lref.sum().backward()
worst, wname, tot, missing, rels = 0.0, '', 0, [], []
for p in eng.params:
    for key, tg in (('gw', p['mod'].weight.grad), ('gb', p['mod'].bias.grad)):
        if tg is None: missing.append(p['name'] + '.' + key); continue
        g = eng.cu.download(p[key]); r = tg.numpy()
        rel = float(np.abs(g - r).max() / (np.abs(r).max() + 1e-12)); tot += 1; rels.append(rel)
        if rel > worst: worst, wname = rel, p['name'] + '.' + key
print('loss %.4f here, %.4f in PyTorch' % (loss, float(lref.sum())))
print('backward: %.0f ms, %d launches; %d gradient tensors compared with autograd, largest relative difference %.2e (%s), median %.2e' % (tb * 1e3, eng.cu.launches - n0, tot, worst, wname, float(np.median(rels))))
if os.environ.get('CUTRAIN_LAYERS'):
    for p_, r_ in zip([q['name'] + k for q in eng.params for k in ('.gw', '.gb')], rels): print('LAYER %-28s %.2e' % (p_, r_))
if missing: print('no PyTorch gradient for', len(missing), 'tensors, e.g.', missing[:4])
