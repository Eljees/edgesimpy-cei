"""Run the notebook's walkthrough on a small, local EdgeSimPy scenario."""

import copy
import json
import math
import random
from pathlib import Path

from edge_sim_py import Simulator
from edge_sim_py.components import BaseStation, Topology

from edgesimpy_cei import CriticalityAwarePlacement, screen
from edgesimpy_cei.runner import simulate
from edgesimpy_cei.scenarios import build_scenario, describe, load_dataset

SAMPLE = Path(__file__).resolve().parents[1] / "tests" / "data" / "sample_dataset2.json"
POLICIES = (
    "first_fit",
    "best_fit",
    "worst_fit",
    "latency_aware",
    "sla_least_central",
    "cei",
    "cei:centrality_bands=3",
)
METRICS = (
    "policy",
    "sla_violation_rate",
    "mean_delay",
    "power_all_on_w",
    "migrations",
    "central_blast_radius",
    "region_blast_radius",
    "random_blast_radius",
    "recovery_steps",
)


def json_number(value):
    """Represent an undefined metric as JSON null."""
    return None if isinstance(value, float) and not math.isfinite(value) else value


def run_tutorial():
    sample = load_dataset(SAMPLE)
    data = build_scenario(
        seed=1, sample_dataset=sample, topology="hex", grid=(5, 5), n_servers=8, n_users=8
    )

    random.seed(1)
    probe = Simulator(
        stopping_criterion=lambda model: True,
        resource_management_algorithm=lambda parameters: None,
    )
    probe.initialize(input_file=copy.deepcopy(data))
    screening = screen(Topology.first(), BaseStation.all())

    rows = []
    for name in POLICIES:
        result = simulate(
            data, name, seed=1, horizon=200, warmup=50, fail_step=150, failure_mode="central"
        )
        rows.append({key: json_number(result[key]) for key in METRICS})

    # Use the policy directly and inspect the most critical servers.
    policy = CriticalityAwarePlacement(lam=0.35, g=0.5)
    sim = Simulator(
        tick_duration=1,
        tick_unit="seconds",
        stopping_criterion=lambda model: model.schedule.steps == 60,
        resource_management_algorithm=policy,
        dump_interval=float("inf"),
    )
    sim.monitor = lambda: None
    random.seed(2)
    sim.initialize(input_file=copy.deepcopy(data))
    sim.run_model()
    ranked = sorted(policy.scores().items(), key=lambda entry: -entry[1]["score"])[:5]

    return {
        "sample": describe(sample),
        "scenario": describe(data),
        "screening": {key: json_number(value) for key, value in screening.items()},
        "policies": rows,
        "top_servers": [{"server": str(server), **parts} for server, parts in ranked],
    }


if __name__ == "__main__":
    print(json.dumps(run_tutorial(), indent=2, allow_nan=False))
