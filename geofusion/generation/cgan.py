"""Tasks 2.1, 2.2 and 2.4: conditional GAN with embedded privacy and fairness constraints."""

from __future__ import annotations

import logging

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .monitoring import TrainingMonitor
from .privacy import DiscriminatorUpdater, PrivacyLedger

log = logging.getLogger(__name__)


class Generator(nn.Module):
    """G(z, c) of Table 1."""

    def __init__(self, noise_dim, classes, features, hidden, slope):
        super().__init__()
        layers, width = [], noise_dim + classes
        for size in hidden:
            layers += [nn.Linear(width, size), nn.BatchNorm1d(size), nn.LeakyReLU(slope)]
            width = size
        self.body = nn.Sequential(*layers, nn.Linear(width, features))

    def forward(self, noise, condition):
        return self.body(torch.cat([noise, condition], dim=1))


class Discriminator(nn.Module):
    """D(x, c) of Table 1. Returns the logit; the sigmoid is applied by the loss."""

    def __init__(self, features, classes, hidden, slope, dropout):
        super().__init__()
        layers, width = [], features + classes
        for size in hidden:
            layers += [nn.Linear(width, size), nn.LeakyReLU(slope), nn.Dropout(dropout)]
            width = size
        self.body = nn.Sequential(*layers, nn.Linear(width, 1))

    def forward(self, features, condition):
        return self.body(torch.cat([features, condition], dim=1)).squeeze(1)


def zone_rates(probability, zones, n_zones):
    """Mean probability of being called real for the real records of each ward."""
    total = torch.zeros(n_zones, device=probability.device).index_add(0, zones, probability)
    count = torch.zeros(n_zones, device=probability.device).index_add(0, zones, torch.ones_like(probability))
    return total, count


def fairness_penalty(probability, zones, n_zones):
    """Differentiable sEOD (Eq 9) of the discriminator on the real records of a batch.

    The hard detection rate has no gradient, so the mean probability assigned to
    the real records of a ward stands for its true positive rate.
    """
    total, count = zone_rates(probability, zones, n_zones)
    rates = total[count > 0] / count[count > 0]
    return rates.max() - rates.min()


class ResponsibleCGAN:
    """The proposed generator. Training can be resumed, and the privacy budget accumulates."""

    def __init__(self, cfg, features, classes, zones, device, seed, epsilon=None, fairness=True):
        self.cfg, self.settings = cfg, cfg.cgan
        self.classes, self.zones, self.device = classes, zones, device
        self.fairness_weight = self.settings.fairness_weight if fairness else 0.0
        self.fairness = fairness
        self.epsilon_target = epsilon
        self.ledger = PrivacyLedger(epsilon, cfg.privacy.delta) if epsilon is not None else None
        self.sigma = cfg.privacy.noise_multiplier[epsilon] if epsilon is not None else None
        self.seed, self.features = seed, features
        self.epoch, self.updater = 0, None
        self.history: list[dict] = []
        torch.manual_seed(seed)
        self.discriminator = Discriminator(features, classes, self.settings.discriminator_hidden,
                                           self.settings.leaky_slope, self.settings.dropout).to(device)
        self.reset_generator()

    def _adam(self, network):
        return torch.optim.Adam(network.parameters(), lr=self.settings.learning_rate, betas=tuple(self.settings.betas))

    def reset_generator(self):
        """New generator weights. The generator never sees real records, so this costs no budget."""
        self.generator = Generator(self.settings.noise_dim, self.classes, self.features,
                                   self.settings.generator_hidden, self.settings.leaky_slope).to(self.device)
        self.generator_optimiser = self._adam(self.generator)

    def _one_hot(self, labels):
        return F.one_hot(labels, self.classes).float()

    def _generate(self, labels):
        noise = torch.randn(len(labels), self.settings.noise_dim, device=self.device)
        return self.generator(noise, self._one_hot(labels))

    def _balanced_labels(self, count):
        return torch.arange(count, device=self.device) % self.classes

    @property
    def epochs_left(self):
        return self.settings.max_epochs - self.epoch

    @property
    def epsilon_spent(self):
        return self.ledger.epsilon if self.ledger is not None else float("inf")

    def _prepare(self, matrix):
        if self.updater is None:
            self.updater = DiscriminatorUpdater(
                self.discriminator, self._adam(self.discriminator), len(matrix), self.settings.batch_size,
                self.ledger, self.sigma, self.cfg.privacy.clip_norm, self.seed)
        self.updater.set_records(len(matrix))
        return (torch.as_tensor(matrix.features, dtype=torch.float32, device=self.device),
                torch.as_tensor(matrix.labels, device=self.device), torch.as_tensor(matrix.zones, device=self.device))

    def _discriminator_step(self, real, labels, zones):
        generated_labels = self._balanced_labels(len(real))
        with torch.no_grad():
            generated = self._generate(generated_labels)
        real_logit = self.updater.network(real, self._one_hot(labels))
        fake_logit = self.updater.network(generated, self._one_hot(generated_labels))
        bce = (F.binary_cross_entropy_with_logits(real_logit, torch.ones_like(real_logit))
               + F.binary_cross_entropy_with_logits(fake_logit, torch.zeros_like(fake_logit)))
        probability = torch.sigmoid(real_logit)
        loss = bce
        if self.fairness_weight > 0:
            loss = bce + self.fairness_weight * fairness_penalty(probability, zones, self.zones)     # Eq 8
        self.updater.step(loss)
        return bce.detach(), probability.detach()

    def _generator_step(self, count):
        """Non-saturating form of the generator objective in Eq 4 (Goodfellow et al. 2014)."""
        labels = self._balanced_labels(count)
        with self.updater.frozen():
            logit = self.updater.network(self._generate(labels), self._one_hot(labels))
            loss = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
            self.generator_optimiser.zero_grad(set_to_none=True)
            loss.backward()
            self.generator_optimiser.step()
        return loss.detach()

    def _stable(self, history):
        """Stopping rule of Task 2.2."""
        window = history[-self.settings.stop_window_epochs:]
        if len(window) < self.settings.stop_window_epochs:
            return False
        losses = [entry["discriminator_bce"] for entry in window]
        flat = max(losses) - min(losses) < self.settings.stop_bce_range
        fair = not self.fairness or window[-1]["seod_penalty"] < self.settings.seod_target
        return flat and fair

    def fit(self, matrix, monitor: TrainingMonitor | None = None, stop_on_collapse=True) -> str:
        """Train until the loss is stable, the epochs run out or the privacy budget is spent.

        A detected mode collapse also ends the pass, so that the feedback loop can
        restart the generator. Without a feedback loop it is only recorded.
        """
        features, labels, zones = self._prepare(matrix)
        started = len(self.history)
        reason = "max_epochs"
        while self.epochs_left > 0:
            steps = self.updater.affordable_steps()
            if steps < self.updater.steps_per_epoch:
                reason = "privacy_budget"
                break
            self.generator.train()
            self.updater.network.train()
            bce = generator_loss = torch.zeros((), device=self.device)
            total = torch.zeros(self.zones, device=self.device)
            count = torch.zeros(self.zones, device=self.device)
            for batch in self.updater.batches(steps):
                step_bce, probability = self._discriminator_step(features[batch], labels[batch], zones[batch])
                step_total, step_count = zone_rates(probability, zones[batch], self.zones)
                total, count, bce = total + step_total, count + step_count, bce + step_bce
                generator_loss = generator_loss + self._generator_step(self.updater.batch_size)
            self.epoch += 1
            rates = total[count > 0] / count[count > 0]
            entry = {"epoch": self.epoch, "discriminator_bce": float(bce / steps),
                     "generator_loss": float(generator_loss / steps),
                     "seod_penalty": float(rates.max() - rates.min()), "epsilon": self.epsilon_spent}
            if monitor is not None and self.epoch % monitor.every == 0:
                entry.update(monitor.check(self))
                log.info("epoch %d: discriminator BCE %.3f, sEOD penalty %.3f, epsilon %.2f, SAC %.2f", self.epoch,
                         entry["discriminator_bce"], entry["seod_penalty"], entry["epsilon"], entry["sac"])
            self.history.append(entry)
            if stop_on_collapse and entry.get("collapse"):
                reason = "mode_collapse"
                break
            if self._stable(self.history[started:]):
                reason = "converged"
                break
        log.info("cGAN stopped after epoch %d: %s, epsilon %.3f", self.epoch, reason, self.epsilon_spent)
        return reason

    @torch.no_grad()
    def sample(self, labels) -> np.ndarray:
        self.generator.eval()
        labels = torch.as_tensor(labels, device=self.device)
        parts = [self._generate(chunk).cpu().numpy() for chunk in labels.split(self.settings.batch_size)]
        self.generator.train()
        return np.concatenate(parts)

    def discriminator_gradient(self, features, labels):
        """Discriminator output in evaluation mode, differentiated with respect to the features."""
        point = features.detach().requires_grad_(True)
        self.discriminator.eval()
        with self.updater.frozen():
            logit = self.discriminator(point, self._one_hot(labels))
            gradient = torch.autograd.grad(logit.sum(), point)[0]
        self.discriminator.train()
        return gradient

    def state(self) -> dict:
        return {"generator": self.generator.state_dict(), "discriminator": self.discriminator.state_dict(),
                "epoch": self.epoch, "epsilon": self.epsilon_spent, "sigma": self.sigma, "seed": self.seed}
