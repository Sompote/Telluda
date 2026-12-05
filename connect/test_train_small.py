"""Gradients of a small unmodified model through the Telluda backend, against plain PyTorch."""
import sys, os, copy, torch, torch.nn as nn
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import telluda_torch
torch.manual_seed(0)
net = nn.Sequential(nn.Conv2d(3, 16, 3, 2, 1, bias=False), nn.BatchNorm2d(16), nn.SiLU(), nn.Conv2d(16, 32, 3, 1, 1), nn.SiLU(),
                    nn.MaxPool2d(2), nn.Conv2d(32, 8, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4)).train()
ref = copy.deepcopy(net)
x, y = torch.randn(4, 3, 64, 64), torch.randn(4, 4)
fast = telluda_torch.compile(net)                       # the one line
la = ((fast(x) - y) ** 2).mean(); la.backward()
lb = ((ref(x) - y) ** 2).mean(); lb.backward()
print(f"loss {la.item():.6f} through Telluda, {lb.item():.6f} in PyTorch")
worst = max(((p.grad - q.grad).abs().max() / q.grad.abs().max()).item() for p, q in zip(net.parameters(), ref.parameters()))
print(f"{sum(1 for _ in net.parameters())} gradient tensors, largest relative difference {worst:.2e}")
bn_a, bn_b = net[1].running_mean, ref[1].running_mean
print(f"batch-norm running mean updated in place: max diff {(bn_a - bn_b).abs().max().item():.2e}")
