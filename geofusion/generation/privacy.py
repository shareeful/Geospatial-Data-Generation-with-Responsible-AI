"""Task 2.3: differentially private updates and Renyi DP accounting with Opacus."""

from __future__ import annotations

import warnings
from contextlib import contextmanager

import numpy as np
import torch
from opacus import GradSampleModule
from opacus.accountants import RDPAccountant
from opacus.accountants.analysis import rdp as rdp_analysis
from opacus.optimizers import DPOptimizer

# Opacus 1.4 registers hooks that PyTorch 2.0 reports as deprecated on every call.
warnings.filterwarnings("ignore", message="Using a non-full backward hook")

class PrivacyLedger:
    """Cumulative (epsilon, delta) budget that refuses steps beyond its target."""

    def __init__(self, target_epsilon: float, delta: float):
        self.target = float(target_epsilon)
        self.delta = float(delta)
        self.accountant = RDPAccountant()
        self.orders = RDPAccountant.DEFAULT_ALPHAS

    def _spent(self, extra=None):
        parts = list(self.accountant.history) + ([extra] if extra else [])
        if not any(steps for _, _, steps in parts):
            return 0.0
        rdp = sum(np.asarray(rdp_analysis.compute_rdp(q=rate, noise_multiplier=sigma, steps=steps, orders=self.orders))
                  for sigma, rate, steps in parts)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")            # notice about the optimal order at the end of the range
            epsilon, _ = rdp_analysis.get_privacy_spent(orders=self.orders, rdp=rdp, delta=self.delta)
        return float(epsilon)

    @property
    def epsilon(self):
        return self._spent()

    @property
    def steps(self):
        return int(sum(steps for _, _, steps in self.accountant.history))

    def affordable(self, sigma, rate, planned: int) -> int:
        """Largest number of further steps, up to `planned`, that keeps epsilon within its target."""
        if self._spent((sigma, rate, planned)) <= self.target:
            return planned
        low, high = 0, planned
        while high - low > 1:
            middle = (low + high) // 2
            if self._spent((sigma, rate, middle)) <= self.target:
                low = middle
            else:
                high = middle
        return low

    def step(self, sigma, rate):
        self.accountant.step(noise_multiplier=sigma, sample_rate=rate)


class DiscriminatorUpdater:
    """Applies discriminator updates, with or without DP-SGD.

    With DP, records are drawn by Poisson sampling. Each sampled record is paired
    with one generated sample, and the two gradients are summed before clipping,
    so the clipped quantity is the full contribution of one record (Eq 5). Noise
    is then added to the sum and the result is divided by the expected batch size
    (Eq 6).
    """

    def __init__(self, network, optimiser, records, batch_size, ledger=None, sigma=None, clip_norm=None, seed=0):
        self.records, self.batch_size = records, min(batch_size, records)
        self.rate = self.batch_size / records
        self.steps_per_epoch = max(1, int(1 / self.rate))
        self.ledger, self.sigma = ledger, sigma
        self.device = next(network.parameters()).device
        self.generator = torch.Generator(device=self.device).manual_seed(seed)
        if ledger is None:
            self.network, self.optimiser = network, optimiser
        else:
            self.network = GradSampleModule(network)
            self.optimiser = DPOptimizer(optimiser, noise_multiplier=sigma, max_grad_norm=clip_norm,
                                         expected_batch_size=self.batch_size, generator=self.generator)

    def set_records(self, records):
        if records != self.records:
            raise ValueError("The number of training records must stay fixed while a budget is being spent")

    def affordable_steps(self):
        if self.ledger is None:
            return self.steps_per_epoch
        return self.ledger.affordable(self.sigma, self.rate, self.steps_per_epoch)

    def batches(self, steps):
        """Indices of the records used in each step."""
        if self.ledger is None:
            order = torch.randperm(self.records, generator=self.generator, device=self.device)
            for i in range(steps):
                yield order[i * self.batch_size:(i + 1) * self.batch_size]
            return
        for _ in range(steps):
            draw = torch.rand(self.records, generator=self.generator, device=self.device) < self.rate
            yield draw.nonzero(as_tuple=True)[0]

    def step(self, loss):
        self.optimiser.zero_grad(set_to_none=True)
        loss.backward()
        self.optimiser.step()
        if self.ledger is not None:
            self.ledger.step(self.sigma, self.rate)

    @contextmanager
    def frozen(self):
        """Leave the discriminator out of the gradient computation, as in a generator update."""
        private = self.ledger is not None
        for parameter in self.network.parameters():
            parameter.requires_grad_(False)
        if private:
            self.network.disable_hooks()
        try:
            yield
        finally:
            for parameter in self.network.parameters():
                parameter.requires_grad_(True)
            if private:
                self.network.enable_hooks()
