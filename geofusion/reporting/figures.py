"""Figures 3 to 11, drawn from stored runs."""

from __future__ import annotations

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.colors import BoundaryNorm, LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from mpl_toolkits.axes_grid1.anchored_artists import AnchoredSizeBar  # noqa: E402

from ..data.grid import read_vector  # noqa: E402
from ..data.vectors import flood_presence  # noqa: E402

REAL, SYNTHETIC = "#1F5C99", "#C0561D"
RAW_BAR, CLOUD_BAR, CORRECTED_BAR, SYNTHETIC_BAR = "#C9CDD0", "#3F4A54", "#A6CDB2", "#A9BFDF"
TRACED_BAR, MIXED_BAR = "#7FA3D1", "#EDB27A"
CLASS_COLOURS = ["#7B1E1E", "#DE8A2C", "#EFD88E", "#5B9A68"]
RIVER, INK, UPLAND, MUTED = "#2F78C4", "#222222", "#6A5FA0", "#6B6B6B"

STYLE = {"font.size": 8, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 9,
         "axes.titleweight": "bold", "axes.titlelocation": "left", "legend.frameon": False,
         "axes.edgecolor": INK, "axes.linewidth": 0.8}


def _wards(count):
    return np.arange(1, count + 1)


def _ward_ticks(axis, count):
    axis.set_xticks(sorted({1, *range(5, count, 5), count}))
    axis.set_xlabel("Ward")


def _legend_below(figure, handles, **options):
    figure.legend(handles=handles, loc="outside lower center", ncols=len(handles), **options)


def _new(**options):
    return plt.subplots(layout="constrained", **options)


def _scale_bar(axis, resolution, length_m):
    axis.add_artist(AnchoredSizeBar(axis.transData, length_m / resolution, f"{length_m / 1000:g} km", "lower left",
                                    pad=0.4, sep=2, frameon=True, size_vertical=2))


def _bar_length(site):
    """Round length close to a fifth of the map width."""
    width = site.grid.width * site.grid.resolution / 5
    power = 10 ** np.floor(np.log10(width))
    return float(max(step * power for step in (1, 2, 5) if step * power <= width))


def _map_axis(axis, site):
    axis.set_xticks([])
    axis.set_yticks([])
    for spine in axis.spines.values():
        spine.set_visible(True)
    _scale_bar(axis, site.grid.resolution, _bar_length(site))


class Backdrop:
    """Rivers and flood zone of the primary site, for orientation on the maps."""

    def __init__(self, results):
        cfg, site = results.cfg, results.pipeline.site(results.primary)
        self.site, paths = site, cfg.paths[results.primary]
        rivers = read_vector(paths.V1, site.grid.crs).geometry.explode(index_parts=False)
        self.rivers = [np.asarray(line.coords)[:, :2] for line in rivers if line.geom_type == "LineString"]
        self.flood = flood_presence(read_vector(paths.V4, site.grid.crs), site.grid,
                                    cfg.harmonisation.flood.filter_size_px)

        elevation = site.features[:, self._columns("Elevation")[0]]
        self.upland = site.to_map(elevation >= np.quantile(elevation, cfg.explanation.gwfa.upland_quantile), fill=0)
        cover = site.features[:, self._columns("Land cover")]
        self.landcover = site.to_map(cover.argmax(axis=1), fill=-1)

    def _columns(self, group):
        return [i for i, layer in enumerate(self.site.layers) if layer["group"] == group]

    def draw(self, axis, flood=False, upland=False, landcover=False):
        grid = self.site.grid
        if upland:
            axis.contour(self.upland, levels=[0.5], colors=UPLAND, linewidths=0.7, linestyles="--")
        if landcover:
            for code in np.unique(self.landcover[self.landcover >= 0]):
                axis.contour(self.landcover == code, levels=[0.5], colors=MUTED, linewidths=0.4)
        for line in self.rivers:
            axis.plot((line[:, 0] - grid.left) / grid.resolution - 0.5,
                      (grid.top - line[:, 1]) / grid.resolution - 0.5, color=RIVER, lw=0.9)
        if flood and self.flood.any():
            axis.contour(self.flood, levels=[0.5], colors=INK, linewidths=0.7)
        axis.set_xlim(-0.5, grid.width - 0.5)
        axis.set_ylim(grid.height - 0.5, -0.5)


def _unit_map(results, values):
    """Values of the spatial units painted on their pixels."""
    from ..explanation.units import build_units
    site = results.pipeline.site(results.primary)
    units = build_units(site, np.zeros((len(site.labels), 1), dtype="float32"), results.cfg)
    return site.to_map(values[units.pixel_unit])


def bias(results, save):
    runs = [("(a) Uncorrected", results.first("original"), RAW_BAR),
            ("(b) After Phase 1", results.first("real"), CORRECTED_BAR),
            ("(c) Synthetic", results.first("A0"), SYNTHETIC_BAR)]
    low = results.cfg.fairness.low_coverage

    figure, axes = _new(ncols=3, figsize=(7.4, 2.5), sharey=True)
    for axis, (title, run, colour) in zip(axes, runs):
        coverage = np.array(run["coverage"])
        wards = _wards(len(coverage))
        first = run is runs[0][1]
        colours = np.where(coverage < low, CLOUD_BAR, colour) if first else colour
        axis.bar(wards, coverage, width=0.8, color=colours, edgecolor="white", linewidth=0.5)
        axis.axhline(coverage.mean(), color=INK, ls="--", lw=1)
        if first:
            axis.plot(wards, run["cloud_masked_share"], "o", ms=4, mfc="white", mec=INK, ls="none")
        axis.set_title(f"{title}: GGI = {run['ggi']:.2f}")
        _ward_ticks(axis, len(wards))
    axes[0].set_ylabel("Coverage ratio")
    _legend_below(figure, [Patch(color=CLOUD_BAR, label=f"Coverage below {low:.2f}, panel (a)"),
                           Line2D([], [], marker="o", mfc="white", mec=INK, ls="none",
                                  label="Cloud-masked share, panel (a)"),
                           Line2D([], [], color=INK, ls="--", label="Mean coverage")])
    save(figure, "figure_03_coverage")

    figure, axes = _new(ncols=3, figsize=(7.4, 2.3), sharey=True)
    for axis, (title, run, colour) in zip(axes, runs):
        rates = np.array(run["zone_tpr"], dtype=float)
        axis.bar(_wards(len(rates)), np.nan_to_num(rates), width=0.8, color=colour, edgecolor="white", linewidth=0.5)
        for ward in np.flatnonzero(~np.isfinite(rates)):
            axis.text(ward + 1, 0.02, "n/a", rotation=90, ha="center", va="bottom", fontsize=6)
        axis.axhline(np.nanmean(rates), color=INK, ls="--", lw=1)
        axis.set_title(f"{title}: sEOD = {run['seod']:.2f}")
        axis.set_ylim(0, 1)
        _ward_ticks(axis, len(rates))
    axes[0].set_ylabel(f"TPR, {results.cfg.labels.positive_class} risk")
    save(figure, "figure_04_true_positive_rate")


def privacy(results, save):
    runs = ("eps1", "A0", "eps10", "A2")
    labels = ["No DP" if results.cfg.conditions[r].epsilon is None else str(results.cfg.conditions[r].epsilon) for r in runs]
    best = max(np.mean(results.values(f"real:{name}", "macro_f1")) for name in results.cfg.single_sources)
    figure, axes = _new(nrows=2, figsize=(3.6, 4.2), sharex=True)
    position = np.arange(len(runs))
    for axis, metric, scale, digits, colour, marker, title in (
            (axes[0], "macro_f1", 1, 3, REAL, "o", "Macro F1"),
            (axes[1], "overall_accuracy", 100, 1, SYNTHETIC, "s", "Overall accuracy (%)")):
        values = np.array([results.values(run, metric) * scale for run in runs])
        deviation = values.std(axis=1, ddof=1) if values.shape[1] > 1 else np.zeros(len(runs))
        axis.axvspan(0.75, 1.25, color="#DDEEE1", lw=0)
        axis.errorbar(position, values.mean(axis=1), yerr=deviation, color=colour, marker=marker, ms=6, lw=2, capsize=3)
        for x, y in zip(position, values.mean(axis=1)):
            axis.annotate(f"{y:.{digits}f}", (x, y), xytext=(0, 8), textcoords="offset points", ha="center")
        axis.margins(x=0.12, y=0.25)
        axis.set_ylabel(title)
        axis.grid(axis="y", color="#E3E3E3", lw=0.6)
        axis.set_axisbelow(True)
    axes[0].axhline(best, color="#A33A3A", ls="--", lw=1)
    axes[0].annotate(f"Best single source ({best:.3f})", (1, best), xycoords=("axes fraction", "data"),
                     xytext=(-2, 3), textcoords="offset points", ha="right", color=INK)
    axes[1].set_xticks(position, labels)
    axes[1].set_xlabel("Privacy budget ε")
    save(figure, "figure_05_privacy_utility")

    run = results.first("A0")
    loadings, mct = run.array("group_loadings"), np.array(run["mct"])
    components = _wards(len(mct))
    figure, axes = _new(ncols=2, figsize=(7.4, 3.2), width_ratios=[2, 1])
    image = axes[0].imshow(loadings, cmap="Blues", vmin=0, vmax=1, aspect="auto")
    axes[0].set_yticks(range(len(results.cfg.layer_groups)), results.cfg.layer_groups)
    axes[0].set_xticks(range(len(mct)), components)
    axes[0].set_xlabel("Principal component")
    axes[0].set_title("(a) Absolute loading by modality group")
    figure.colorbar(image, ax=axes[0])
    threshold = results.cfg.transparency.mct_threshold
    axes[1].barh(components, mct, height=0.75, color=np.where(mct >= threshold, TRACED_BAR, MIXED_BAR))
    axes[1].axvline(threshold, color=INK, ls="--", lw=1)
    axes[1].set_yticks(components)
    axes[1].invert_yaxis()
    axes[1].set(xlim=(0, 1), xlabel="MCT score", ylabel="Principal component")
    axes[1].set_title(f"(b) MCT, mean = {mct.mean():.2f}")
    save(figure, "figure_06_traceability")


def utility(results, save):
    site = results.pipeline.site(results.primary)
    colours = ListedColormap(CLASS_COLOURS[:len(site.class_names)])
    figure, axes = _new(ncols=3, figsize=(7.4, 3.0))
    panels = (("(a) Real fused", "real"), (f"(b) Synthetic, ε = {results.cfg.conditions.A0.epsilon}", "A0"),
              ("(c) Sentinel-2 only", "real:sentinel2"))
    for axis, (title, run) in zip(axes, panels):
        axis.imshow(site.to_map(results.first(run).array("map")), cmap=colours, vmin=-0.5,
                    vmax=len(site.class_names) - 0.5, interpolation="nearest")
        axis.set_title(title)
        _map_axis(axis, site)
    _legend_below(figure, [Patch(color=c, label=n) for c, n in zip(CLASS_COLOURS, site.class_names)])
    save(figure, "figure_07_risk_maps")


def explanation(results, save):
    cfg, site, backdrop = results.cfg, results.pipeline.site(results.primary), Backdrop(results)
    river = Line2D([], [], color=RIVER, label="River")
    zone = Line2D([], [], color=INK, label="Flood zone")

    groups = np.array([layer["group"] for layer in site.layers])
    chosen = cfg.explanation.gwfa.figure_groups
    shares = {}
    for name in ("real", "A0"):
        attribution = results.first(name).array("attribution")
        share = attribution / np.maximum(attribution.sum(axis=1, keepdims=True), np.finfo(float).tiny)
        shares[name] = [share[:, groups == group].sum(axis=1) for group in chosen]
    top = max(np.quantile(v, 0.99) for values in shares.values() for v in values)
    figure, axes = _new(nrows=2, ncols=len(chosen), figsize=(7.4, 5.0), squeeze=False)
    for row, (name, label) in enumerate((("real", "Real-trained"), ("A0", "Synthetic-trained"))):
        for column, group in enumerate(chosen):
            axis = axes[row, column]
            image = axis.imshow(_unit_map(results, shares[name][column]), cmap="YlOrRd", vmin=0, vmax=top)
            backdrop.draw(axis, flood=group == "Flood vectors", upland=group == "Elevation")
            _map_axis(axis, site)
            if row == 0:
                axis.set_title(group)
            if column == 0:
                axis.set_ylabel(label)
    figure.colorbar(image, ax=axes, label="Attribution share", shrink=0.8)
    _legend_below(figure, [river, Line2D([], [], color=UPLAND, ls="--", label="Upland"), zone])
    save(figure, "figure_08_attribution_maps")

    run = results.first("A0")
    distance = run.array("csd")
    figure, axis = _new(figsize=(4.4, 4.0))
    image = axis.imshow(_unit_map(results, distance), cmap="YlGnBu_r", vmax=np.nanquantile(distance, 0.99))
    backdrop.draw(axis, flood=True)
    points = np.array(run["suds_coordinates"]).reshape(-1, 2)
    axis.plot((points[:, 0] - site.grid.left) / site.grid.resolution, (site.grid.top - points[:, 1]) / site.grid.resolution,
              "v", ms=9, mfc="#F28C28", mec="white", ls="none")
    _map_axis(axis, site)
    figure.colorbar(image, ax=axis, label="CSD", shrink=0.8)
    _legend_below(figure, [Line2D([], [], marker="v", mfc="#F28C28", mec="white", ls="none", ms=8,
                                  label=f"SuDS site ({len(points)})"), river, zone])
    save(figure, "figure_09_counterfactual_distance")

    divergence = results.divergence("A0")[0]
    threshold = cfg.explanation.attribution_divergence.threshold
    edges = threshold * np.array([0, 0.5, 1, 1.6, 2.4, 4])
    colours = LinearSegmentedColormap.from_list("ad", ["#2E7D4F", "#8DC79B", "#F5D07A", "#DE8A2C", "#B7352D"], N=5)
    figure, axis = _new(figsize=(4.4, 4.0))
    image = axis.imshow(_unit_map(results, np.minimum(divergence, edges[-1])), cmap=colours,
                        norm=BoundaryNorm(edges, colours.N), interpolation="nearest")
    backdrop.draw(axis, landcover=True)
    _map_axis(axis, site)
    figure.colorbar(image, ax=axis, label="AD", shrink=0.8, ticks=edges, extend="max")
    axis.set_title(f"AD < {threshold}: {100 * (divergence < threshold).mean():.0f}% of units")
    _legend_below(figure, [Line2D([], [], color=MUTED, lw=0.8, label="Land-cover boundary"), river])
    save(figure, "figure_10_attribution_divergence")

    figure, axis = _new(figsize=(3.8, 2.8))
    settings = cfg.explanation.adversarial
    axis.axvspan(min(settings.epsilons), settings.operational_limit, color="#E3ECE5", lw=0)
    for attack, style, fill in (("fgsm", "-", True), ("pgd", "--", False)):
        for name, label, colour, marker in (("real", "Real", REAL, "o"), ("A0", "Synthetic", SYNTHETIC, "s")):
            rates = 100 * np.mean([r["adversarial"][attack] for r in results.runs(name)], axis=0)
            axis.plot(settings.epsilons, rates, ls=style, marker=marker, color=colour, lw=1.8, ms=5,
                      mfc=colour if fill else "white", label=f"{label}, {attack.upper()}")
    axis.set(xlabel=r"Perturbation magnitude $\varepsilon_{atk}$", ylabel="Attack success rate (%)")
    axis.set_ylim(bottom=0)
    axis.legend(loc="upper left")
    save(figure, "figure_11_adversarial")


FIGURES = {"bias": bias, "privacy": privacy, "utility": utility, "explanation": explanation}


def write_figures(results, name, folder):
    if name not in FIGURES:
        return
    folder.mkdir(parents=True, exist_ok=True)

    def save(figure, title):
        figure.savefig(folder / f"{title}.png", dpi=results.cfg.run.figure_dpi)
        plt.close(figure)

    with plt.rc_context(STYLE):
        FIGURES[name](results, save)
