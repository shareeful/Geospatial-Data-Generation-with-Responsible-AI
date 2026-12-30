"""Command line: check, prepare, run and list."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

from .config import ConfigError, load_config, require_inputs

DEFAULT_CONFIG = Path(__file__).resolve().parent.parent / "config" / "config.yaml"


def parse_arguments():
    parser = argparse.ArgumentParser(prog="geofusion", description=__doc__)
    parser.add_argument("--config", default=DEFAULT_CONFIG, help="configuration file (default: config/config.yaml)")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", help="report inputs that are not set or not found")
    commands.add_parser("list", help="list the experiments and what they produce")
    commands.add_parser("prepare", help="harmonise the raw data of the sites")
    run = commands.add_parser("run", help="run experiments and write their tables and figures")
    run.add_argument("experiments", nargs="+", help="experiment names, or 'all'")
    run.add_argument("--seeds", nargs="+", type=int, help="use these seeds instead of run.seeds")
    return parser.parse_args()


def execute(arguments):
    cfg = load_config(arguments.config)
    both = [cfg.sites.primary, cfg.sites.generalisation]
    if arguments.command == "check":
        require_inputs(cfg, both)
        print("All inputs are set and present.")
        return

    from .experiments import catalogue
    experiments = catalogue(cfg)
    if arguments.command == "list":
        for name, experiment in experiments.items():
            print(f"{name:15s} {experiment.title:55s} {experiment.outputs}")
        print(f"{'all':15s} {'Everything above and the consolidated summary':55s} Table 18")
        return
    if arguments.command == "prepare":
        require_inputs(cfg, both)
        from .data.stack import load_site
        for site in both:
            load_site(cfg, site)
        return

    everything = "all" in arguments.experiments
    names = list(experiments) if everything else arguments.experiments
    unknown = set(names) - set(experiments)
    if unknown:
        raise ConfigError(f"Unknown experiment(s) {sorted(unknown)}. Choose from {list(experiments)} or 'all'")
    if arguments.seeds:
        cfg.run.seeds = arguments.seeds
    require_inputs(cfg, sorted({site for name in names for site in experiments[name].sites(cfg)}))

    from .pipeline import Pipeline
    from .reporting.figures import write_figures
    from .reporting.tables import Results, write_tables
    results = Results(Pipeline(cfg))
    output = results.pipeline.output
    for name in names:
        for spec in experiments[name].specs(cfg):
            results.pipeline.result(spec)
        write_tables(results, name, output / "tables")
        write_figures(results, name, output / "figures")
        logging.info("%s finished: %s", name, experiments[name].outputs)
    if everything:
        write_tables(results, "summary", output / "tables")


def main():
    logging.basicConfig(level=logging.INFO, format="%(asctime)s  %(message)s", datefmt="%H:%M:%S")
    try:
        execute(parse_arguments())
    except ConfigError as error:
        sys.exit(f"Configuration error: {error}")


if __name__ == "__main__":
    main()
