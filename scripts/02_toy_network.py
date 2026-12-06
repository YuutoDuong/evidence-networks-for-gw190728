"""Week 1 exercise: an evidence network for the toy problem in toy.py.

A network whose output logit is ln B (signal : noise) for one toy data vector,
trained on data from toy.simulate and graded on fresh data by toy.check.
Written by Claude on 2026-12-05 at the user's request (see GUIDE.md).

From the repository root:
  python scripts/02_toy_network.py
"""
import numpy as np
import torch
from torch import nn

import toy

torch.manual_seed(0)
rng = np.random.default_rng(42)  # training data; the test data below use seed 1

# 64 data numbers in, one logit out.  SiLU is a smooth ReLU: the exact ln B is a
# smooth parabola in s.d, which smooth units fit with fewer pieces.
model = nn.Sequential(nn.Linear(toy.N, 128), nn.SiLU(),
                      nn.Linear(128, 128), nn.SiLU(),
                      nn.Linear(128, 1))
loss_fn = nn.BCEWithLogitsLoss()
steps, batch = 30_000, 1000
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
# Cosine decay: large steps early to find the answer, small steps late so that
# the noise of single batches does not blur it.
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

# Fresh simulations at every step.  The simulator is free, so the network never
# sees the same noise twice and cannot memorise it; a fixed data set, as in the
# worked example, fails this check (RMS 0.43).
for step in range(steps):
    d, m = toy.simulate(batch, rng)
    loss = loss_fn(model(torch.from_numpy(d)), torch.from_numpy(m).float().unsqueeze(1))
    opt.zero_grad()
    loss.backward()
    opt.step()
    sched.step()
    if step % 5000 == 0:
        print(f"step {step}: loss {loss.item():.4f}")

d_test, m_test = toy.simulate(200_000, np.random.default_rng(1))
with torch.no_grad():
    lnB_net = model(torch.from_numpy(d_test)).squeeze(1).numpy()
toy.check(lnB_net, d_test, m_test)
