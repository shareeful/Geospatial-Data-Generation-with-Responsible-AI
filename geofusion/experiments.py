"""The experiments of Section 5 and the runs each one needs."""

from __future__ import annotations

from dataclasses import dataclass

from .pipeline import WITHOUT_FLOOD, RunSpec


@dataclass(frozen=True)
class Experiment:
    title: str
    outputs: str
    random: tuple = ()
    blocked: tuple = ()
    transfer: tuple = ()          # runs on the generalisation site

    def specs(self, cfg):
        sites = cfg.sites
        for seed in cfg.run.seeds:
            for name in self.random:
                yield RunSpec(sites.primary, "random", seed, name)
            for name in self.blocked:
                yield RunSpec(sites.primary, "blocked", seed, name)
            for name in self.transfer:
                yield RunSpec(sites.generalisation, "random", seed, name)

    def sites(self, cfg):
        used = [cfg.sites.primary] if self.random or self.blocked else []
        return used + ([cfg.sites.generalisation] if self.transfer else [])


def catalogue(cfg) -> dict[str, Experiment]:
    singles = tuple(f"real:{name}" for name in cfg.single_sources)
    return {
        "bias": Experiment("Experiment 1: spatial bias correction (RQ1)", "Table 8, Figures 3 and 4",
                           random=("original", "real", "A0")),
        "privacy": Experiment("Experiment 2: privacy and traceability (RQ2)", "Table 9, Figures 5 and 6",
                              random=("eps1", "A0", "eps10", "A2", *singles)),
        "utility": Experiment("Experiment 3: utility and spatial fidelity (RQ3)", "Table 10, Figure 7",
                              random=("real", "A0", *singles)),
        "explanation": Experiment("Experiment 4: spatial decision structure (RQ4)", "Figures 8 to 11",
                                  random=("real", "A0")),
        "generalisation": Experiment("Experiment 5: second site (RQ5)", "Table 11",
                                     random=("real", "A0"), transfer=("real", "A0")),
        "ablation": Experiment("Ablation study", "Table 12", random=("real", "A0", "A1", "A2", "A3", "A4")),
        "post_hoc": Experiment("Embedded versus post-hoc", "Table 13", random=("real", "A0", "A5")),
        "feedback": Experiment("Feedback loop convergence", "Table 14", random=("A0",)),
        "blocked": Experiment("Spatially blocked validation", "Table 15", random=("A0",), blocked=("real", "A0")),
        "flood_layers": Experiment("Effect of the flood vector layers", "Table 16",
                                   blocked=("real", "A0", "real" + WITHOUT_FLOOD, "A0" + WITHOUT_FLOOD,
                                            "real:flood_vectors")),
        "generators": Experiment("Comparison with existing generators", "Table 17",
                                 blocked=(*cfg.baselines, "A0")),
    }
