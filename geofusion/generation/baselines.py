"""Existing generators compared in Section 5.12: CTGAN, DP-CTGAN and TabDDPM."""

from __future__ import annotations

import logging
import math
import warnings

import numpy as np
import pandas as pd
import torch
from ctgan import CTGAN
from ctgan.data_transformer import DataTransformer
from ctgan.synthesizers.ctgan import Generator as CTGANGenerator
from sklearn.preprocessing import QuantileTransformer
from torch import nn
from torch.nn import functional as F

from .cgan import Discriminator
from .privacy import DiscriminatorUpdater, PrivacyLedger

logging.getLogger("rdt").setLevel(logging.WARNING)       # one line per column otherwise


def _frame(features):
    return pd.DataFrame(np.asarray(features, dtype="float64"), columns=[f"pc{i + 1}" for i in range(features.shape[1])])


def gumbel_softmax(logits, temperature):
    """Gumbel softmax with bounded noise.

    The PyTorch version can draw an exponential variate of exactly zero, which
    turns the output, and with it the generator weights, into NaN.
    """
    limits = torch.finfo(logits.dtype)
    uniform = torch.rand_like(logits).clamp(limits.tiny, 1 - limits.eps)
    return torch.softmax((logits - torch.log(-torch.log(uniform))) / temperature, dim=1)


class CTGANBaseline:
    """CTGAN (Xu et al. 2019), the reference implementation of its authors."""

    def __init__(self, cfg, features, classes, device, seed):
        settings = cfg.baselines.ctgan
        self.classes, self.epsilon_spent = classes, float("inf")
        self.model = CTGAN(
            embedding_dim=settings.embedding_dim, generator_dim=tuple(settings.generator_dim),
            discriminator_dim=tuple(settings.discriminator_dim), generator_lr=settings.learning_rate,
            generator_decay=settings.weight_decay, discriminator_lr=settings.learning_rate,
            discriminator_decay=settings.weight_decay, batch_size=settings.batch_size,
            discriminator_steps=settings.discriminator_steps, epochs=settings.epochs, pac=settings.pac,
            cuda=str(device) if device.type == "cuda" else False)
        self.model.set_random_state(seed)

    def fit(self, matrix):
        table = _frame(matrix.features)
        table["label"] = matrix.labels.astype(str)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.model.fit(table, discrete_columns=["label"])

    def sample(self, labels):
        """Draw conditionally on each class until enough samples carry that class."""
        labels = np.asarray(labels)
        result = None
        for cls in range(self.classes):
            wanted, parts, found, attempts = int((labels == cls).sum()), [], 0, 0
            while found < wanted:
                drawn = self.model.sample(max(wanted, self.model._batch_size), "label", str(cls))
                kept = drawn[drawn["label"] == str(cls)].drop(columns="label").to_numpy(dtype="float32")
                attempts = attempts + 1 if len(kept) == 0 else 0
                if attempts >= self.model._epochs:
                    raise RuntimeError(f"CTGAN produced no sample of class {cls}")
                parts.append(kept)
                found += len(kept)
            if wanted:
                block = np.concatenate(parts)[:wanted]
                result = np.zeros((len(labels), block.shape[1]), dtype="float32") if result is None else result
                result[labels == cls] = block
        return result


class DPCTGANBaseline:
    """CTGAN generator and mode-specific normalisation with a DP-SGD discriminator (Rosenblatt et al. 2020)."""

    def __init__(self, cfg, features, classes, device, seed):
        self.cfg, self.settings = cfg, cfg.baselines.dpctgan
        self.classes, self.device, self.seed = classes, device, seed
        self.ledger = PrivacyLedger(self.settings.epsilon, cfg.privacy.delta)
        self.sigma = cfg.privacy.noise_multiplier[self.settings.epsilon]

    @property
    def epsilon_spent(self):
        return self.ledger.epsilon

    def _activate(self, raw):
        parts, start = [], 0
        for column in self.transformer.output_info_list:
            for span in column:
                block = raw[:, start:start + span.dim]
                parts.append(torch.tanh(block) if span.activation_fn == "tanh"
                             else gumbel_softmax(block, self.settings.gumbel_tau))
                start += span.dim
        return torch.cat(parts, dim=1)

    def _generate(self, labels):
        condition = F.one_hot(labels, self.classes).float()
        noise = torch.randn(len(labels), self.settings.embedding_dim, device=self.device)
        return self._activate(self.generator(torch.cat([noise, condition], dim=1)))

    def fit(self, matrix):
        settings = self.settings
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        table = _frame(matrix.features)
        self.transformer = DataTransformer()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.transformer.fit(table)
            encoded = self.transformer.transform(table)
        width = self.transformer.output_dimensions
        records = torch.as_tensor(encoded.astype("float32"), device=self.device)
        labels = torch.as_tensor(matrix.labels, device=self.device)

        self.generator = CTGANGenerator(settings.embedding_dim + self.classes, tuple(settings.generator_dim),
                                        width).to(self.device)
        discriminator = Discriminator(width, self.classes, settings.discriminator_dim, settings.leaky_slope,
                                      settings.dropout).to(self.device)

        def adam(network):
            return torch.optim.Adam(network.parameters(), lr=settings.learning_rate, betas=tuple(settings.betas),
                                    weight_decay=settings.weight_decay)

        optimiser = adam(self.generator)
        updater = DiscriminatorUpdater(discriminator, adam(discriminator), len(matrix), self.cfg.cgan.batch_size,
                                       self.ledger, self.sigma, self.cfg.privacy.clip_norm, self.seed)
        for _ in range(self.cfg.cgan.max_epochs):
            steps = updater.affordable_steps()
            if steps < updater.steps_per_epoch:
                break
            for batch in updater.batches(steps):
                condition = F.one_hot(labels[batch], self.classes).float()
                with torch.no_grad():
                    generated = self._generate(labels[batch])
                real = updater.network(records[batch], condition)
                fake = updater.network(generated, condition)
                updater.step(F.binary_cross_entropy_with_logits(real, torch.ones_like(real))
                             + F.binary_cross_entropy_with_logits(fake, torch.zeros_like(fake)))
                wanted = torch.arange(updater.batch_size, device=self.device) % self.classes
                with updater.frozen():
                    logit = updater.network(self._generate(wanted), F.one_hot(wanted, self.classes).float())
                    loss = F.binary_cross_entropy_with_logits(logit, torch.ones_like(logit))
                    optimiser.zero_grad(set_to_none=True)
                    loss.backward()
                    optimiser.step()

    @torch.no_grad()
    def sample(self, labels):
        self.generator.eval()
        labels = torch.as_tensor(np.asarray(labels), device=self.device)
        encoded = torch.cat([self._generate(chunk) for chunk in labels.split(self.cfg.cgan.batch_size)])
        self.generator.train()
        return self.transformer.inverse_transform(encoded.cpu().numpy()).to_numpy(dtype="float32")


class Denoiser(nn.Module):
    """MLP denoiser of TabDDPM with time and class embeddings."""

    def __init__(self, features, classes, hidden, embedding, dropout):
        super().__init__()
        self.embedding = embedding
        self.time = nn.Sequential(nn.Linear(embedding, embedding), nn.SiLU(), nn.Linear(embedding, embedding))
        self.label = nn.Embedding(classes, embedding)
        self.project = nn.Linear(features, embedding)
        layers, width = [], embedding
        for size in hidden:
            layers += [nn.Linear(width, size), nn.ReLU(), nn.Dropout(dropout)]
            width = size
        self.body = nn.Sequential(*layers, nn.Linear(width, features))

    def _sinusoid(self, time):
        half = self.embedding // 2
        frequency = torch.exp(-math.log(10000.0) * torch.arange(half, device=time.device) / half)
        angle = time[:, None].float() * frequency[None]
        return F.pad(torch.cat([torch.cos(angle), torch.sin(angle)], dim=1), (0, self.embedding - 2 * half))

    def forward(self, x, time, labels):
        return self.body(self.project(x) + self.time(self._sinusoid(time)) + F.silu(self.label(labels)))


class TabDDPMBaseline:
    """TabDDPM (Kotelnikov et al. 2023) for numerical features with class conditioning.

    The component scores are all numerical and the class is the condition, so only
    the Gaussian part of the model is needed.
    """

    def __init__(self, cfg, features, classes, device, seed):
        self.settings, self.classes, self.device, self.seed = cfg.baselines.tabddpm, classes, device, seed
        self.features, self.epsilon_spent = features, float("inf")
        steps, offset = self.settings.timesteps, self.settings.cosine_offset

        def level(t):
            return math.cos((t + offset) / (1 + offset) * math.pi / 2) ** 2

        beta = torch.tensor([min(1 - level((i + 1) / steps) / level(i / steps), self.settings.max_beta)
                             for i in range(steps)], dtype=torch.float64)
        alpha_bar = torch.cumprod(1 - beta, dim=0)
        previous = torch.cat([torch.ones(1, dtype=torch.float64), alpha_bar[:-1]])
        self.alpha_bar = alpha_bar.float().to(device)
        self.clean_weight = (beta * previous.sqrt() / (1 - alpha_bar)).float().to(device)
        self.noisy_weight = ((1 - previous) * (1 - beta).sqrt() / (1 - alpha_bar)).float().to(device)
        self.posterior_std = (beta * (1 - previous) / (1 - alpha_bar)).sqrt().float().to(device)

    def fit(self, matrix):
        settings = self.settings
        torch.manual_seed(self.seed)
        self.scaler = QuantileTransformer(output_distribution="normal", random_state=self.seed)
        records = torch.as_tensor(self.scaler.fit_transform(matrix.features).astype("float32"), device=self.device)
        labels = torch.as_tensor(matrix.labels, device=self.device)
        self.low, self.high = records.amin(dim=0), records.amax(dim=0)
        network = Denoiser(self.features, self.classes, settings.hidden, settings.embedding_dim,
                           settings.dropout).to(self.device)
        average = {name: value.detach().clone() for name, value in network.state_dict().items()}
        optimiser = torch.optim.AdamW(network.parameters(), lr=settings.learning_rate,
                                      weight_decay=settings.weight_decay)
        for step in range(settings.steps):
            for group in optimiser.param_groups:
                group["lr"] = settings.learning_rate * (1 - step / settings.steps)
            batch = torch.randint(len(records), (settings.batch_size,), device=self.device)
            time = torch.randint(settings.timesteps, (settings.batch_size,), device=self.device)
            noise = torch.randn(settings.batch_size, self.features, device=self.device)
            level = self.alpha_bar[time][:, None]
            noisy = level.sqrt() * records[batch] + (1 - level).sqrt() * noise
            loss = F.mse_loss(network(noisy, time, labels[batch]), noise)
            optimiser.zero_grad(set_to_none=True)
            loss.backward()
            optimiser.step()
            with torch.no_grad():
                for name, value in network.state_dict().items():
                    average[name].lerp_(value, 1 - settings.ema_decay)
        network.load_state_dict(average)
        self.network = network.eval()

    @torch.no_grad()
    def sample(self, labels):
        """Reverse diffusion. The predicted clean sample is kept inside the training range at every
        step, because the first steps otherwise amplify small errors until the samples diverge."""
        parts = []
        for chunk in torch.as_tensor(np.asarray(labels), device=self.device).split(self.settings.batch_size):
            x = torch.randn(len(chunk), self.features, device=self.device)
            for t in reversed(range(self.settings.timesteps)):
                noise = self.network(x, torch.full((len(chunk),), t, device=self.device), chunk)
                level = self.alpha_bar[t]
                clean = (x - (1 - level).sqrt() * noise) / level.sqrt()
                clean = torch.minimum(torch.maximum(clean, self.low), self.high)
                x = self.clean_weight[t] * clean + self.noisy_weight[t] * x
                if t > 0:
                    x = x + self.posterior_std[t] * torch.randn_like(x)
            parts.append(x.cpu().numpy())
        return self.scaler.inverse_transform(np.concatenate(parts)).astype("float32")


BASELINES = {"ctgan": CTGANBaseline, "dpctgan": DPCTGANBaseline, "tabddpm": TabDDPMBaseline}
