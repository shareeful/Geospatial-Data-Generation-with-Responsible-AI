"""Tables 8 to 18, computed from stored runs."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

from ..explanation.attribution import attribution_divergence
from ..pipeline import WITHOUT_FLOOD, RunSpec
from ..validation.membership import attack_statistics
from ..validation.spatial import semivariogram, variogram_range


class Results:
    """Access to finished runs across the seeds."""

    def __init__(self, pipeline):
        self.pipeline, self.cfg = pipeline, pipeline.cfg
        self.primary, self.second = self.cfg.sites.primary, self.cfg.sites.generalisation

    def runs(self, name, split="random", site=None):
        return [self.pipeline.result(RunSpec(site or self.primary, split, seed, name)) for seed in self.cfg.run.seeds]

    def first(self, name, split="random", site=None):
        return self.pipeline.result(RunSpec(site or self.primary, split, self.cfg.run.seeds[0], name))

    def values(self, name, metric, split="random", site=None):
        return np.array([np.nan if run.metrics.get(metric) is None else run[metric]
                         for run in self.runs(name, split, site)], dtype="float64")

    @property
    def synthetic_label(self):
        return f"Synthetic (epsilon={self.cfg.conditions.A0.epsilon})"

    def divergence(self, name):
        """Attribution Divergence at every spatial unit, one row per seed."""
        settings = self.cfg.explanation.attribution_divergence
        return np.stack([attribution_divergence(real.array("attribution"), other.array("attribution"),
                                                settings.smoothing)
                         for real, other in zip(self.runs("real"), self.runs(name))])


def spread(values, digits=3, scale=1.0):
    """Mean and sample standard deviation across seeds."""
    values = np.asarray(values, dtype="float64") * scale
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return "n/a"
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{values.mean():.{digits}f} ± {values.std(ddof=1):.{digits}f}"


def bias(results: Results):
    names = results.pipeline.site(results.primary).class_names
    rows = []
    for label, run in (("Original", "original"), ("Phase 1 corrected", "real"), (results.synthetic_label, "A0")):
        share = np.mean([r["class_share"] for r in results.runs(run)], axis=0)
        rows.append({"Condition": label, **{f"{n} %": f"{100 * s:.2f}" for n, s in zip(names, share)},
                     "GGI": spread(results.values(run, "ggi")),
                     "OA %": spread(results.values(run, "overall_accuracy"), 1, 100),
                     "Macro F1": spread(results.values(run, "macro_f1")),
                     "sEOD": spread(results.values(run, "seod"), 2), "ZPR": spread(results.values(run, "zpr"), 2)})
    return {"table_08_bias_correction": pd.DataFrame(rows)}


def privacy(results: Results):
    rows, statistics = [], []
    for run in ("eps1", "A0", "eps10", "A2"):
        target = results.cfg.conditions[run].epsilon
        label = "No DP" if target is None else str(target)
        rows.append({"epsilon": label, "epsilon spent": spread(results.values(run, "epsilon"), 2),
                     "OA %": spread(results.values(run, "overall_accuracy"), 1, 100),
                     "Macro F1": spread(results.values(run, "macro_f1")),
                     "MIA-AUC": spread(results.values(run, "mia_auc"), 2),
                     "sEOD": spread(results.values(run, "seod"), 2), "ZPR": spread(results.values(run, "zpr"), 2)})
        for result in results.runs(run):
            values = attack_statistics(result["mia_member_scores"], result["mia_other_scores"],
                                       results.cfg.membership_inference, np.random.default_rng([result["seed"], 4]))
            statistics.append({"epsilon": label, "seed": result["seed"], **values})
    trace = results.first("A0")
    loadings = pd.DataFrame(trace.array("group_loadings"), index=results.cfg.layer_groups,
                            columns=[f"PC{i + 1}" for i in range(trace["components"])])
    threshold = results.cfg.transparency.mct_threshold
    mct = pd.DataFrame({"Component": loadings.columns, "MCT": trace["mct"],
                        "Traced to one group": np.array(trace["mct"]) >= threshold})
    provenance = pd.DataFrame([{"Run": run, "seed": r["seed"], "PCS": r["pcs"], "Mean MCT": np.mean(r["mct"])}
                               for run in ("eps1", "A0", "eps10", "A2") for r in results.runs(run)])
    return {"table_09_privacy_utility": pd.DataFrame(rows), "table_09b_attack_statistics": pd.DataFrame(statistics),
            "figure_06a_group_loadings": loadings.reset_index(names="Group"), "figure_06b_mct": mct,
            "provenance_completeness": provenance}


def utility(results: Results):
    runs = {"Real fused": "real", results.synthetic_label: "A0"}
    runs.update({f"{name} only": f"real:{name}" for name in results.cfg.single_sources})
    rows = [{"Data regime": label, "OA %": spread(results.values(run, "overall_accuracy"), 1, 100),
             "Macro F1": spread(results.values(run, "macro_f1")), "Cohen's kappa": spread(results.values(run, "kappa"))}
            for label, run in runs.items()]
    fidelity = [{"Data regime": label, "sFID": spread(results.values(run, "sfid"), 2),
                 "Variogram Fidelity": spread(results.values(run, "variogram_fidelity"), 2),
                 "Moran's I Preservation": spread(results.values(run, "moran_preservation"), 2)}
                for label, run in runs.items()]
    return {"table_10_classification": pd.DataFrame(rows), "table_10b_spatial_fidelity": pd.DataFrame(fidelity)}


def explanation(results: Results):
    settings, rows = results.cfg.explanation, []
    source = results.pipeline.site(results.primary).class_names.index(settings.csd.from_class)
    divergence = results.divergence("A0")
    for i, (real, synthetic) in enumerate(zip(results.runs("real"), results.runs("A0"))):
        samples = [run.array("csd")[(run.array("unit_class") == source) & np.isfinite(run.array("csd"))]
                   for run in (real, synthetic)]
        usable = all(len(s) for s in samples)
        test = ks_2samp(*samples) if usable else None
        rows.append({"seed": real["seed"], "Mean AD": divergence[i].mean(),
                     "Share AD below threshold": (divergence[i] < settings.attribution_divergence.threshold).mean(),
                     "KS statistic": test.statistic if usable else np.nan, "KS p": test.pvalue if usable else np.nan,
                     "CSD units, real": len(samples[0]), "CSD units, synthetic": len(samples[1])})
    robustness = [{"Classifier": label, "seed": run["seed"], "epsilon": e, "FGSM": f, "PGD": p}
                  for label, name in (("real", "real"), ("synthetic", "A0")) for run in results.runs(name)
                  for e, f, p in zip(*(run["adversarial"][key] for key in ("epsilon", "fgsm", "pgd")))]
    sites = [{"site": i + 1, "easting": x, "northing": y}
             for i, (x, y) in enumerate(results.first("A0")["suds_coordinates"])]
    return {"explanation_statistics": pd.DataFrame(rows), "figure_09_suds_sites": pd.DataFrame(sites),
            "figure_11_adversarial": pd.DataFrame(robustness)}


def generalisation(results: Results):
    rows = []
    for label, metric, digits in (("Macro F1", "macro_f1", 3), ("ZPR", "zpr", 2), ("sEOD", "seod", 2),
                                  ("MIA-AUC", "mia_auc", 2), ("PCS", "pcs", 2)):
        row, synthetic = {"Metric": label}, []
        for site in (results.primary, results.second):
            row[f"{site} real"] = spread(results.values("real", metric, site=site), digits)
            values = results.values("A0", metric, site=site)
            row[f"{site} synthetic"] = spread(values, digits)
            synthetic.append(np.nanmean(values))
        row["Gap"] = f"{synthetic[1] - synthetic[0]:+.{digits}f}"
        rows.append(row)
    budget = [{"site": site, "seed": run["seed"], "epochs": run["epochs"], "epsilon": run["epsilon"]}
              for site in (results.primary, results.second) for run in results.runs("A0", site=site)]
    return {"table_11_cross_site": pd.DataFrame(rows), "table_11b_privacy_budget": pd.DataFrame(budget)}


def _condition_row(results, run):
    return {"F1": spread(results.values(run, "macro_f1")), "sEOD": spread(results.values(run, "seod"), 2),
            "ZPR": spread(results.values(run, "zpr"), 2), "MIA": spread(results.values(run, "mia_auc"), 2),
            "AD": spread(results.divergence(run).mean(axis=1)), "PCS": spread(results.values(run, "pcs"), 2)}


def ablation(results: Results):
    rows = [{"Condition": results.cfg.conditions[run].label, **_condition_row(results, run)}
            for run in ("A0", "A1", "A2", "A3", "A4")]
    return {"table_12_ablation": pd.DataFrame(rows)}


def post_hoc(results: Results):
    columns = {"Embedded (A0)": _condition_row(results, "A0"), "Post-hoc (A5)": _condition_row(results, "A5")}
    table = pd.DataFrame(columns).drop(index="PCS").reset_index(names="Metric")
    return {"table_13_post_hoc": table}


def feedback(results: Results):
    entries = pd.DataFrame([{"seed": run["seed"], **{k: v for k, v in step.items() if k != "zone_parameters"}}
                            for run in results.runs("A0") for step in run["trajectory"]])
    entries["delta"] = pd.to_numeric(entries["delta"])
    table = entries.groupby("iteration").agg(
        seeds=("seed", "count"), epochs=("epochs", "mean"), F1=("macro_f1", "mean"), sEOD=("seod", "mean"),
        ZPR=("zpr", "mean"), sFID=("sfid", "mean"), epsilon_spent=("epsilon", "mean"), delta=("delta", "mean"))
    return {"table_14_feedback": table.reset_index(), "table_14b_feedback_by_seed": entries}


def blocked(results: Results):
    site = results.pipeline.site(results.primary)
    runs, original = results.runs("A0", "blocked"), results.runs("A0")

    def mean(source, key):
        return np.mean([run[key] for run in source], axis=0)

    table = pd.DataFrame({"Class": site.class_names, "Pixels": mean(runs, "class_pixels").astype(int),
                          "Precision": mean(runs, "class_precision"), "Recall": mean(runs, "class_recall"),
                          "F1 blocked": mean(runs, "class_f1"), "F1 original": mean(original, "class_f1")})
    table.loc[len(table)] = ["Macro average", table["Pixels"].sum(), *(mean(runs, k) for k in (
        "macro_precision", "macro_recall", "macro_f1")), mean(original, "macro_f1")]
    settings = results.cfg.blocked_validation
    lag, gamma = semivariogram(site.to_map(site.labels), site.grid.resolution, settings.variogram_max_lag_m,
                               results.cfg.spatial_fidelity.variogram_bin_m)
    check = pd.DataFrame([{"label variogram range (m)": variogram_range(lag, gamma), "buffer (m)": settings.buffer_m}])
    return {"table_15_blocked_by_class": table, "table_15b_blocked_buffer": check}


def majority_rule_accuracy(codes, labels):
    """Share of labels reproduced by the most frequent class of each code combination."""
    _, group = np.unique(codes, axis=0, return_inverse=True)
    counts = np.zeros((group.max() + 1, labels.max() + 1), dtype=int)
    np.add.at(counts, (group.ravel(), labels), 1)
    return counts.max(axis=1).sum() / len(labels)


def flood_layers(results: Results):
    regimes = (("All layers", "Real", "real"), ("All layers", "Synthetic", "A0"),
               ("Without V3 to V5", "Real", "real" + WITHOUT_FLOOD),
               ("Without V3 to V5", "Synthetic", "A0" + WITHOUT_FLOOD),
               ("Flood vectors only", "Real", "real:flood_vectors"))
    rows = [{"Input layers": layers, "Training": training,
             "OA %": spread(results.values(run, "overall_accuracy", "blocked"), 1, 100),
             "Macro F1": spread(results.values(run, "macro_f1", "blocked")),
             "Positive class F1": spread(results.values(run, "positive_f1", "blocked"))}
            for layers, training, run in regimes]
    site = results.pipeline.site(results.primary)
    codes = site.features[:, site.layer_index(results.cfg.harmonisation.flood.filtered_sources)]
    rule = pd.DataFrame([{"Majority rule on V3 and V4, share of labels": majority_rule_accuracy(codes, site.labels)}])
    return {"table_16_flood_layers": pd.DataFrame(rows), "table_16b_majority_rule": rule}


def generators(results: Results):
    methods = {name: (entry.label, entry.get("epsilon")) for name, entry in results.cfg.baselines.items()}
    methods["A0"] = ("Proposed", results.cfg.conditions.A0.epsilon)
    rows = [{"Method": label, "DP": "No" if epsilon is None else f"epsilon={epsilon}",
             "Macro F1": spread(results.values(run, "macro_f1", "blocked")),
             "Positive class F1": spread(results.values(run, "positive_f1", "blocked")),
             "sEOD": spread(results.values(run, "seod", "blocked"), 2),
             "ZPR": spread(results.values(run, "zpr", "blocked"), 2),
             "MIA-AUC": spread(results.values(run, "mia_auc", "blocked"), 2),
             "sFID": spread(results.values(run, "sfid", "blocked"), 2)}
            for run, (label, epsilon) in methods.items()]
    return {"table_17_generators": pd.DataFrame(rows)}


def summary(results: Results):
    """Table 18. Needs every experiment to be finished."""
    def mean(name, metric, **where):
        return float(np.nanmean(results.values(name, metric, **where)))

    names = results.pipeline.site(results.primary).class_names
    positive = names.index(results.cfg.labels.positive_class)
    best = max(mean(f"real:{name}", "macro_f1") for name in results.cfg.single_sources)
    f1, before, after = mean("A0", "macro_f1"), mean("original", "ggi"), mean("real", "ggi")
    share = [np.mean([r["class_share"][positive] for r in results.runs(run)]) for run in ("original", "real")]
    checks = explanation(results)["explanation_statistics"]
    first = feedback(results)["table_14b_feedback_by_seed"].groupby("seed").first()
    last = feedback(results)["table_14b_feedback_by_seed"].groupby("seed").last()
    blocked_f1 = mean("A0", "macro_f1", split="blocked")
    gains = "; ".join(f"{100 * (blocked_f1 - mean(name, 'macro_f1', split='blocked')):+.1f} pp over {entry.label}"
                      for name, entry in results.cfg.baselines.items())
    rows = [
        ("RQ1", f"GGI {100 * (after - before) / before:+.0f}%; "
                f"F1 {100 * (mean('real', 'macro_f1') - mean('original', 'macro_f1')):+.1f} pp; "
                f"ZPR {mean('original', 'zpr'):.2f} to {mean('real', 'zpr'):.2f}; "
                f"{names[positive]} {100 * share[0]:.2f}% to {100 * share[1]:.0f}%"),
        ("RQ2", f"F1 {f1:.3f}; MIA {mean('A0', 'mia_auc'):.2f}; PCS {mean('A0', 'pcs'):.2f}; "
                f"MCT {np.mean([np.mean(r['mct']) for r in results.runs('A0')]):.2f}; final training sEOD penalty "
                f"{np.mean([r['history'][-1]['seod_penalty'] for r in results.runs('A0')]):.3f}"),
        ("RQ3", f"{100 * (f1 - best):+.1f} pp over the best single source; "
                f"Moran's I {mean('A0', 'moran_preservation'):.2f}; sFID {mean('A0', 'sfid'):.2f}"),
        ("RQ4", f"{100 * checks['Share AD below threshold'].mean():.0f}% of units below the AD threshold; "
                f"CSD KS p {checks['KS p'].median():.2f} (median over seeds)"),
        ("RQ5", f"{results.second} F1 {mean('A0', 'macro_f1', site=results.second):.3f} "
                f"(gap {f1 - mean('A0', 'macro_f1', site=results.second):.3f}); "
                f"ZPR {mean('A0', 'zpr', site=results.second):.2f}; PCS {mean('A0', 'pcs', site=results.second):.2f}"),
        ("Ablation", "; ".join(f"{run} F1 {100 * (mean(run, 'macro_f1') - f1):+.1f} pp, "
                               f"sEOD {mean(run, 'seod') - mean('A0', 'seod'):+.2f}" for run in ("A1", "A2", "A3", "A4"))),
        ("Post-hoc", f"sEOD embedded {mean('A0', 'seod'):.2f}, post-hoc {mean('A5', 'seod'):.2f}; "
                     f"F1 {f1:.3f} and {mean('A5', 'macro_f1'):.3f}"),
        ("Feedback", f"{last['iteration'].mean():.1f} iterations on average; "
                     f"F1 {100 * (last['macro_f1'] - first['macro_f1']).mean():+.1f} pp; "
                     f"sEOD {(last['seod'] - first['seod']).mean():+.2f} (validation set)"),
        ("Robustness", f"blocked F1 {blocked_f1:.3f}; without flood vectors "
                       f"{mean('A0' + WITHOUT_FLOOD, 'macro_f1', split='blocked'):.3f}; {gains}"),
    ]
    return {"table_18_summary": pd.DataFrame(rows, columns=["Question", "Key result"])}


TABLES = {"bias": bias, "privacy": privacy, "utility": utility, "explanation": explanation,
          "generalisation": generalisation, "ablation": ablation, "post_hoc": post_hoc, "feedback": feedback,
          "blocked": blocked, "flood_layers": flood_layers, "generators": generators, "summary": summary}


def write_tables(results: Results, name: str, folder):
    folder.mkdir(parents=True, exist_ok=True)
    for title, table in TABLES[name](results).items():
        table.to_csv(folder / f"{title}.csv", index=False)
