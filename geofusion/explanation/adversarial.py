"""Adversarial robustness under FGSM and PGD (Section 5.7, Fig 11).

A Random Forest is piecewise constant and has no useful gradient. The attacks are
therefore built on a differentiable surrogate trained to reproduce the class
probabilities of the forest, and their success is measured on the forest itself.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def fit_surrogate(features, probabilities, cfg, device, seed):
    torch.manual_seed(seed)
    x = torch.as_tensor(features, dtype=torch.float32, device=device)
    y = torch.as_tensor(probabilities, dtype=torch.float32, device=device)
    layers, width = [], x.shape[1]
    for size in cfg.hidden:
        layers += [nn.Linear(width, size), nn.ReLU()]
        width = size
    network = nn.Sequential(*layers, nn.Linear(width, y.shape[1])).to(device)
    optimiser = torch.optim.Adam(network.parameters(), lr=cfg.learning_rate)
    for _ in range(cfg.epochs):
        for batch in torch.randperm(len(x), device=device).split(cfg.batch_size):
            loss = -(y[batch] * F.log_softmax(network(x[batch]), dim=1)).sum(dim=1).mean()
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
    return network.eval()


def _sign(network, x, labels):
    x = x.detach().requires_grad_(True)
    return torch.autograd.grad(F.cross_entropy(network(x), labels), x)[0].sign()


def perturb(network, features, labels, epsilon, steps, step_size, device):
    """Projected gradient ascent on the loss. One step of size epsilon is FGSM."""
    start = torch.as_tensor(features, dtype=torch.float32, device=device)
    labels = torch.as_tensor(labels, device=device)
    x = start.clone()
    for _ in range(steps):
        x = x + step_size * _sign(network, x, labels)
        x = torch.minimum(torch.maximum(x, start - epsilon), start + epsilon)
    return x.detach().cpu().numpy()


def attack_curves(forest, train_features, test_features, test_labels, cfg, device, seed) -> dict:
    """Share of correctly classified test pixels whose class changes, for each perturbation size.

    Epsilon is relative to the range of each component on the training data.
    """
    rng = np.random.default_rng(seed)
    low, high = np.quantile(train_features, cfg.range_quantiles, axis=0)
    span = np.maximum(high - low, np.finfo("float32").eps)

    def predict(scaled):
        return forest.predict(scaled * span + low)

    correct = np.flatnonzero(forest.predict(test_features) == test_labels)
    chosen = rng.choice(correct, min(cfg.samples, len(correct)), replace=False)
    surrogate = fit_surrogate((train_features - low) / span, forest.probabilities(train_features), cfg.surrogate,
                              device, seed)
    x, labels = ((test_features[chosen] - low) / span).astype("float32"), test_labels[chosen]
    curves = {"epsilon": list(cfg.epsilons), "fgsm": [], "pgd": []}
    for epsilon in cfg.epsilons:
        fgsm = perturb(surrogate, x, labels, epsilon, 1, epsilon, device)
        pgd = perturb(surrogate, x, labels, epsilon, cfg.pgd_steps, cfg.pgd_step_ratio * epsilon, device)
        curves["fgsm"].append(float((predict(fgsm) != labels).mean()))
        curves["pgd"].append(float((predict(pgd) != labels).mean()))
    return curves
