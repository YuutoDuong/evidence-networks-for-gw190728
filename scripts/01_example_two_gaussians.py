"""Week 1 worked example: a classifier's logit is a log likelihood ratio.

One number x, two hypotheses:  H1: x ~ Normal(+1, 1),  H0: x ~ Normal(-1, 1).
Exactly, ln[p(x|H1) / p(x|H0)] = 2x.  Train a small network to tell H1 samples
from H0 samples, with equal numbers of each.  Bayes' theorem with equal prior
odds says the best possible classifier has logit = ln[p(x|H1) / p(x|H0)], so the
trained network should output about 2x.  Every PyTorch step the week-1
exercise needs is here, in order.

From the repository root:
  python scripts/01_example_two_gaussians.py
"""
import numpy as np
import torch
from torch import nn

torch.manual_seed(0)
rng = np.random.default_rng(0)

# 1. Data.  Label 1 = H1, 0 = H0, each with probability 1/2.  PyTorch wants
#    float32 tensors shaped (samples, features); here there is one feature.
n = 100_000
m = rng.integers(0, 2, n)
x = np.where(m == 1, 1.0, -1.0) + rng.standard_normal(n)
x_train = torch.tensor(x, dtype=torch.float32).unsqueeze(1)
m_train = torch.tensor(m, dtype=torch.float32).unsqueeze(1)

# 2. The network: features -> two hidden layers -> one number, the logit.
#    No sigmoid at the end; the loss applies it in a numerically safe way.
model = nn.Sequential(nn.Linear(1, 32), nn.ReLU(),
                      nn.Linear(32, 32), nn.ReLU(),
                      nn.Linear(32, 1))

# 3. Loss and optimizer.  Binary cross-entropy is smallest when
#    sigmoid(logit) = P(H1 | x); Adam adjusts the weights to get there.
loss_fn = nn.BCEWithLogitsLoss()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)

# 4. Training: each epoch shuffles the data and walks through it in batches.
#    Per batch: forward pass, loss, clear old gradients, backward pass, step.
for epoch in range(10):
    perm = torch.randperm(n)
    for i in range(0, n, 500):
        batch = perm[i:i + 500]
        loss = loss_fn(model(x_train[batch]), m_train[batch])
        opt.zero_grad()
        loss.backward()
        opt.step()
    print(f"epoch {epoch}: last batch loss {loss.item():.4f}")

# 5. Compare with the exact answer.  no_grad: only evaluating, so PyTorch need
#    not record gradients.  (A real problem is checked on fresh, held-out data,
#    as toy.check does.)
grid = torch.linspace(-2.5, 2.5, 6).unsqueeze(1)
with torch.no_grad():
    logit = model(grid).squeeze(1)
for xg, lg in zip(grid.squeeze(1).tolist(), logit.tolist()):
    print(f"x = {xg:+.1f}   network logit {lg:+.2f}   exact 2x = {2 * xg:+.2f}")
