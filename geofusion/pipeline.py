"""End-to-end runs: one training regime, on one split of one site, with one seed.

Run names
    original              real data before Phase 1
    real                  real data after Phase 1, all layers
    real:<source>         as `real`, with one raw source only
    real-without-flood    as `real`, without V3, V4 and V5
    A0 ... A5, eps1, ...  a condition of the proposed generator
    A0-without-flood      the full approach without V3, V4 and V5
    ctgan, dpctgan, ...   an existing generator
"""

from __future__ import annotations

import json
import logging
import shutil
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors

from .config import fingerprint
from .data.stack import SiteData, load_site
from .explanation.adversarial import attack_curves
from .explanation.attribution import explain_classifier
from .explanation.counterfactual import adjacent_class_distance, select_sites
from .explanation.documents import write_documents
from .explanation.units import build_units
from .generation.baselines import BASELINES
from .generation.cgan import ResponsibleCGAN
from .generation.monitoring import Geolocator, TrainingMonitor
from .generation.provenance import provenance_completeness, write_synthetic
from .preparation.fusion import Fusion
from .preparation.sampling import build_training_matrix, class_quota, uncorrected_matrix
from .preparation.splits import Partition, blocked_partitions, random_partition
from .validation import feedback
from .validation.classification import Forest, evaluate
from .validation.fairness import coverage_ratio, geographic_gini
from .validation.membership import membership_attack, shadow_split
from .validation.spatial import frechet_distance, map_fidelity
from .validation.transparency import group_loadings, modality_contribution_traceability

log = logging.getLogger(__name__)
WITHOUT_FLOOD = "-without-flood"


@dataclass(frozen=True)
class RunSpec:
    site: str
    split: str                    # random or blocked
    seed: int
    name: str

    @property
    def folder(self):
        return Path(self.site) / self.split / self.name.replace(":", "_") / f"seed{self.seed}"


class RunResult:
    """Metrics and arrays of a finished run."""

    def __init__(self, folder: Path):
        self.folder = folder
        with open(folder / "metrics.json", encoding="utf-8") as handle:
            self.metrics = json.load(handle)

    def __getitem__(self, key):
        return self.metrics[key]

    def array(self, name):
        with np.load(self.folder / "arrays.npz") as stored:
            return stored[name]


@dataclass
class Synthetic:
    """Synthetic data of one generator together with what is needed to judge it."""

    model: object
    matrix: object
    features: np.ndarray
    labels: np.ndarray
    weights: np.ndarray | None
    trajectory: list


def resolve_device(cfg):
    choice = cfg.run.device
    if choice == "auto":
        choice = "cuda" if torch.cuda.is_available() else "cpu"
    return torch.device(choice)


class Pipeline:
    def __init__(self, cfg):
        self.cfg = cfg
        self.device = resolve_device(cfg)
        self.output = Path(cfg.paths.output_dir).expanduser()
        self._site: SiteData | None = None

    # ------------------------------------------------------------------ run store

    def site(self, name) -> SiteData:
        if self._site is None or self._site.name != name:
            self._site = load_site(self.cfg, name)
        return self._site

    def _fingerprint(self, spec):
        settings = {k: v for k, v in self.cfg.items() if k not in ("paths", "run")}
        return fingerprint(settings, self.cfg.paths[spec.site], self.cfg.run.forest_backend)

    def result(self, spec: RunSpec) -> RunResult:
        """Finished run, computed now unless it is stored with the same settings."""
        folder = self.output / "runs" / spec.folder
        if (folder / "metrics.json").is_file():
            stored = RunResult(folder)
            if stored["fingerprint"] == self._fingerprint(spec):
                return stored
            log.info("Settings changed, repeating %s", spec.folder)
        log.info("Running %s", spec.folder)
        work = folder.with_name(folder.name + ".partial")
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        metrics, arrays = self._execute(spec, work)
        metrics.update(fingerprint=self._fingerprint(spec), site=spec.site, split=spec.split,
                       seed=spec.seed, name=spec.name)
        np.savez_compressed(work / "arrays.npz", **arrays)
        with open(work / "metrics.json", "w", encoding="utf-8") as handle:
            json.dump(metrics, handle, indent=1)
        shutil.rmtree(folder, ignore_errors=True)
        work.rename(folder)
        return RunResult(folder)

    # ------------------------------------------------------------------ execution

    def _execute(self, spec, folder):
        site = self.site(spec.site)
        if spec.split == "random":
            partitions = [random_partition(site, self.cfg, spec.seed)]
        else:
            partitions = blocked_partitions(site, self.cfg, spec.seed)

        predicted = np.full(len(site.labels), -1)
        parts, arrays = [], {}
        for partition in partitions:
            target = folder if len(partitions) == 1 else folder / partition.name
            part, predictions, extra = self._run_partition(spec, site, partition, target)
            predicted[partition.test] = predictions
            parts.append(part)
            arrays.update(extra if len(partitions) == 1 else {})
        tested = predicted >= 0
        metrics = evaluate(site.labels[tested], predicted[tested], site.zones[tested], len(site.zone_names),
                           site.class_names, self.cfg)
        if len(parts) == 1:
            metrics.update(parts[0])
        else:
            metrics["folds"] = parts
            for key in ("sfid", "mia_auc", "epsilon", "pcs"):
                values = [part[key] for part in parts if part.get(key) is not None]
                if values:
                    metrics[key] = float(np.mean(values))
        arrays["predicted"] = predicted.astype("int8")
        if spec.name == "A0" and spec.split == "random":
            write_documents(folder, self.cfg, site, spec, metrics, arrays)
        return metrics, arrays

    def _run_partition(self, spec, site, partition, folder):
        base = spec.name.removesuffix(WITHOUT_FLOOD)
        without = self.cfg.single_sources.flood_vectors if spec.name.endswith(WITHOUT_FLOOD) else ()
        sources = self.cfg.single_sources[base.split(":")[1]] if ":" in base else None
        columns = site.layer_index(sources, without)
        if len(columns) == 0:
            raise ValueError(f"No retained layer is left for run '{spec.name}'")
        fusion = Fusion.fit(site, partition.train, columns, self.cfg.fusion.pca_variance)
        scores = fusion.transform(site.features)
        if base == "original" or base.split(":")[0] == "real":
            return self._run_real(spec, site, partition, fusion, scores, base, sources)
        return self._run_synthetic(spec, site, partition, fusion, scores, base, folder)

    def _real_matrix(self, spec, site, partition, scores):
        """Phase 1 training matrix before any feedback."""
        return build_training_matrix(site, partition, scores, self.cfg, self._records(site),
                                     np.random.default_rng([spec.seed, 0]))

    def _records(self, site):
        return self.cfg.sites[site.name].training_records

    def _run_real(self, spec, site, partition, fusion, scores, base, sources):
        matrix = (uncorrected_matrix(site, partition, scores) if base == "original"
                  else self._real_matrix(spec, site, partition, scores))
        forest = Forest(self.cfg, len(site.class_names), spec.seed).fit(matrix.features, matrix.labels)
        coverage = coverage_ratio(matrix.zones, site.zone_pixels)
        metrics = {
            "components": fusion.n_components, "class_share": self._class_share(site, matrix.labels),
            "coverage": coverage.tolist(), "ggi": geographic_gini(coverage),
            "cloud_masked_share": (1 - np.bincount(site.zones, site.clear_share) / site.zone_pixels).tolist(),
        }
        arrays = {}
        if sources is not None and spec.split == "random":
            full = Fusion.fit(site, partition.train, site.layer_index(), self.cfg.fusion.pca_variance)
            test, labels = site.features[partition.test], site.labels[partition.test]
            metrics["sfid"] = frechet_distance(full.transform(test), labels, full.transform(test, sources), labels)
        if spec.split == "random" and spec.site == self.cfg.sites.primary and base in ("real", "real:sentinel2"):
            self._map(site, scores, forest, metrics, arrays)
        if spec.split == "random" and spec.site == self.cfg.sites.primary and spec.name == "real":
            self._explain(spec, site, partition, fusion, scores, forest, metrics, arrays, full=True)
        return metrics, forest.predict(scores[partition.test]), arrays

    # ------------------------------------------------------------------ synthetic data

    def _run_synthetic(self, spec, site, partition, fusion, scores, base, folder):
        rng = np.random.default_rng([spec.seed, 1])
        synthetic = self._synthesise(spec.seed, site, partition, fusion, scores, base, feedback_allowed=True)
        forest = self._synthetic_forest(site, synthetic, spec.seed)
        test = partition.test
        metrics = {
            "components": fusion.n_components, "class_share": self._class_share(site, synthetic.labels),
            "sfid": frechet_distance(scores[test], site.labels[test], synthetic.features, synthetic.labels),
            "mct": modality_contribution_traceability(fusion).tolist(),
            "epsilon": self._finite(synthetic.model.epsilon_spent), "trajectory": synthetic.trajectory,
        }
        zones, _ = Geolocator(synthetic.matrix).locate(synthetic.features, synthetic.labels)
        coverage = coverage_ratio(zones, site.zone_pixels)
        metrics.update(coverage=coverage.tolist(), ggi=geographic_gini(coverage))
        arrays = {"group_loadings": group_loadings(fusion, self.cfg.layer_groups)}
        if base in self.cfg.conditions:
            history = synthetic.model.history
            metrics.update(epochs=synthetic.model.epoch, history=history, sigma=synthetic.model.sigma)
            metrics["hashes"] = write_synthetic(folder, synthetic.model, fusion, synthetic.features,
                                                synthetic.labels, site.class_names)
            metrics["pcs"] = provenance_completeness(folder, site.records, site.class_names,
                                                     [entry["epoch"] for entry in history])
        metrics.update(self._attack(spec, site, partition, fusion, scores, base, synthetic, forest, rng))
        if spec.split == "random" and base == "A0":
            self._map(site, scores, forest, metrics, arrays)
        if spec.split == "random" and spec.site == self.cfg.sites.primary:
            self._explain(spec, site, partition, fusion, scores, forest, metrics, arrays, full=base == "A0")
        return metrics, forest.predict(scores[test]), arrays

    def _synthesise(self, seed, site, partition, fusion, scores, base, feedback_allowed) -> Synthetic:
        classes = len(site.class_names)
        labels = np.repeat(np.arange(classes), class_quota(self.cfg.cgan.synthetic_samples, classes))
        if base in BASELINES:
            matrix = build_training_matrix(site, partition, scores, self.cfg, self._records(site),
                                           np.random.default_rng([seed, 0]))
            model = BASELINES[base](self.cfg, fusion.n_components, classes, self.device, seed)
            model.fit(matrix)
            return Synthetic(model, matrix, model.sample(labels), labels, None, [])
        condition = self.cfg.conditions[base]
        if not feedback_allowed:
            condition = type(condition)({**condition, "feedback": False})
        synthetic = self._train_cgan(seed, site, partition, fusion, scores, condition, labels)
        return self._post_hoc(synthetic, seed) if condition.post_hoc else synthetic

    def _train_cgan(self, seed, site, partition, fusion, scores, condition, labels) -> Synthetic:
        """Phase 2 inside the feedback loop of Task 3.5."""
        cfg, zones = self.cfg, len(site.zone_names)
        model = ResponsibleCGAN(cfg, fusion.n_components, len(site.class_names), zones, self.device, seed,
                                condition.epsilon, condition.fairness_penalty)
        parameters, previous, trajectory = np.zeros(zones), None, []
        validation, truth = scores[partition.validation], site.labels[partition.validation]
        for iteration in range(1, (cfg.feedback.max_iterations if condition.feedback else 1) + 1):
            matrix = build_training_matrix(site, partition, scores, cfg, self._records(site),
                                           np.random.default_rng([seed, iteration - 1]), condition.geo_stratified,
                                           parameters)
            before = model.epoch
            reason = model.fit(matrix, TrainingMonitor(cfg.monitoring, fusion, matrix), condition.feedback)
            features = model.sample(labels)
            synthetic = Synthetic(model, matrix, features, labels, None, trajectory)
            if not condition.feedback:
                return synthetic

            forest = self._synthetic_forest(site, synthetic, seed)
            metrics = evaluate(truth, forest.predict(validation), site.zones[partition.validation], zones,
                               site.class_names, cfg)
            current = feedback.tracked_metrics(metrics, frechet_distance(validation, truth, features, labels))
            change = feedback.largest_change(current, previous, cfg.feedback.convergence_metrics)
            trajectory.append({"iteration": iteration, "epochs": model.epoch - before, "stopped_by": reason,
                               "epsilon": self._finite(model.epsilon_spent), "delta": self._finite(change),
                               "zone_parameters": parameters.tolist(), **current})
            log.info("Feedback iteration %d: F1 %.3f, sEOD %.3f, ZPR %.3f, sFID %.3f, change %.4f", iteration,
                     current["macro_f1"], current["seod"], current["zpr"], current["sfid"], change)
            collapsed = reason == "mode_collapse"
            exhausted = reason in ("privacy_budget", "max_epochs") or model.epochs_left == 0
            if exhausted or (change < cfg.feedback.tolerance and not collapsed):
                break
            if iteration == cfg.feedback.max_iterations:
                break
            budget = (1 - model.epsilon_spent / condition.epsilon if condition.epsilon is not None
                      else model.epochs_left / cfg.cgan.max_epochs)
            fidelity = self._zone_fidelity(site, partition, scores, synthetic)
            signal = feedback.zone_signal(metrics, fidelity, budget)
            parameters = feedback.update_parameters(parameters, feedback.step_size(iteration, cfg.feedback), signal)
            previous = current
            if collapsed:
                model.reset_generator()
        return synthetic

    def _zone_fidelity(self, site, partition, scores, synthetic):
        """Closeness of the synthetic data to the validation pixels of each ward, in (0, 1]."""
        rows = partition.validation
        distance = np.zeros(len(rows))
        for cls in np.unique(site.labels[rows]):
            search = NearestNeighbors(n_neighbors=1, n_jobs=self.cfg.run.jobs)
            search.fit(synthetic.features[synthetic.labels == cls])
            chosen = site.labels[rows] == cls
            distance[chosen] = search.kneighbors(scores[rows[chosen]])[0][:, 0]
        zones = len(site.zone_names)
        count = np.bincount(site.zones[rows], minlength=zones)
        total = np.bincount(site.zones[rows], distance, minlength=zones)
        return np.where(count > 0, 1 / (1 + total / np.maximum(count, 1)), np.nan)

    def _post_hoc(self, synthetic, seed):
        """Condition A5: instance reweighting and Laplace perturbation applied after generation."""
        settings = self.cfg.post_hoc
        zones, _ = Geolocator(synthetic.matrix).locate(synthetic.features, synthetic.labels)
        joint = np.zeros((zones.max() + 1, synthetic.labels.max() + 1))
        np.add.at(joint, (zones, synthetic.labels), 1)
        joint /= joint.sum()
        expected = joint.sum(axis=1, keepdims=True) * joint.sum(axis=0, keepdims=True)
        weights = np.divide(expected, joint, out=np.zeros_like(joint), where=joint > 0)[zones, synthetic.labels]
        low, high = np.quantile(synthetic.features, settings.sensitivity_quantiles, axis=0)
        noise = np.random.default_rng([seed, 2]).laplace(scale=(high - low) / settings.laplace_epsilon,
                                                         size=synthetic.features.shape)
        return replace(synthetic, features=(synthetic.features + noise).astype("float32"), weights=weights)

    def _synthetic_forest(self, site, synthetic, seed):
        return Forest(self.cfg, len(site.class_names), seed).fit(synthetic.features, synthetic.labels,
                                                                 synthetic.weights)

    def _attack(self, spec, site, partition, fusion, scores, base, synthetic, forest, rng):
        """Membership inference on the synthetic-trained classifier.

        Shadow models repeat the condition in a single pass on random halves of
        the training pixels. Non-members come from the test set. Under blocked
        validation the test wards differ in location, which an attacker could
        mistake for membership, so the validation pixels are used instead.
        """
        settings, shadows = self.cfg.membership_inference, []
        for number in range(settings.shadow_models):
            inside, outside = shadow_split(partition.train, site.labels, rng)
            seed = int(rng.integers(2 ** 31))
            shadow = self._synthesise(seed, site, Partition("shadow", inside, partition.validation, outside),
                                      fusion, scores, base, feedback_allowed=False)
            shadows.append((self._synthetic_forest(site, shadow, seed).probabilities,
                            np.unique(shadow.matrix.index), outside))
            log.info("Shadow model %d of %d trained", number + 1, settings.shadow_models)
        others = partition.test if spec.split == "random" else partition.validation
        return membership_attack(forest.probabilities, shadows, scores, site.labels,
                                 np.unique(synthetic.matrix.index), others, settings, rng, spec.seed)

    # ------------------------------------------------------------------ maps and explanations

    def _map(self, site, scores, forest, metrics, arrays):
        predicted = forest.predict(scores)
        arrays["map"] = predicted.astype("int8")
        fidelity = map_fidelity(site.to_map(site.labels), site.to_map(predicted), site.grid.resolution,
                                self.cfg.spatial_fidelity)
        metrics.update(fidelity)

    def _explain(self, spec, site, partition, fusion, scores, forest, metrics, arrays, full):
        settings = self.cfg.explanation
        units = build_units(site, scores, self.cfg)
        arrays["attribution"] = explain_classifier(forest.probabilities, fusion, site, scores, partition.train,
                                                   units, settings.gwfa, spec.seed)
        if not full:
            return
        matrix = self._real_matrix(spec, site, partition, scores)
        rng = np.random.default_rng([spec.seed, 3])
        pool = matrix.features[rng.choice(len(matrix), min(settings.csd.pool, len(matrix)), replace=False)]
        distance, predicted = adjacent_class_distance(forest.predict, units.features, pool, settings.csd,
                                                      site.class_names)
        eligible = np.isin(predicted, [site.class_names.index(name) for name in settings.csd.suds_classes])
        metrics["suds_units"] = select_sites(units.centres, distance, eligible, settings.csd.suds_sites,
                                             settings.csd.suds_spacing_m)
        metrics["suds_coordinates"] = units.centres[metrics["suds_units"]].tolist()
        arrays.update(csd=distance, unit_class=predicted.astype("int8"))
        metrics["adversarial"] = attack_curves(forest, matrix.features, scores[partition.test],
                                               site.labels[partition.test], settings.adversarial, self.device,
                                               spec.seed)

    # ------------------------------------------------------------------ helpers

    @staticmethod
    def _finite(value):
        return float(value) if np.isfinite(value) else None

    @staticmethod
    def _class_share(site, labels):
        return (np.bincount(labels, minlength=len(site.class_names)) / len(labels)).tolist()
