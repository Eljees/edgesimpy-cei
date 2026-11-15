"""Run one EdgeSimPy simulation under a named policy and return its measurements."""

from __future__ import annotations

import copy
import random
import time

import numpy as np

from edge_sim_py import Simulator

from .baselines import BestFit, FirstFit, WorstFitMigration
from .evaluation import Harness
from .mobility import central_pathway
from .policy import CriticalityAwarePlacement, LatencyAwarePlacement, SLAFilteredPlacement

POLICIES = {
    "first_fit": lambda: FirstFit(),
    "best_fit": lambda: BestFit(),
    "worst_fit": lambda: WorstFitMigration(),
    "latency_aware": lambda: LatencyAwarePlacement(),
    "cei": lambda: CriticalityAwarePlacement(),
    "cei_no_centrality": lambda: CriticalityAwarePlacement(g=0.0),
    "sla_balanced": lambda: SLAFilteredPlacement(rule="balanced"),
    "sla_least_central": lambda: SLAFilteredPlacement(rule="least_central"),
}


def make_policy(name: str):
    """A policy by name. ``cei:lam=0.1,g=1.0`` builds the criticality-aware policy with those settings."""
    if name.startswith("cei:"):
        kwargs = {}
        for part in name[4:].split(","):
            key, value = part.split("=")
            kwargs[key] = value.lower() == "true" if value.lower() in ("true", "false") else float(value)
        return CriticalityAwarePlacement(**kwargs)
    return POLICIES[name]()


def simulate(
    dataset: dict,
    policy_name: str,
    seed: int,
    horizon: int = 1200,
    fail_step: int = 900,
    failure_mode: str = "central",
    warmup: int = 300,
    extra_fractions=(),
) -> dict:
    """Simulate ``horizon`` one-second steps and return the harness summary."""
    random.seed(seed)
    np.random.seed(seed)
    policy = make_policy(policy_name)
    harness = Harness(
        policy, horizon=horizon, fail_step=fail_step, failure_mode=failure_mode, seed=seed, warmup=warmup,
        extra_fractions=extra_fractions,
    )
    sim = Simulator(
        tick_duration=1,
        tick_unit="seconds",
        stopping_criterion=lambda model: model.schedule.steps == horizon,
        resource_management_algorithm=harness,
        user_defined_functions=[central_pathway],
        dump_interval=float("inf"),
    )
    # EdgeSimPy's per-step agent logging only feeds its msgpack logs, which are not used here
    sim.monitor = lambda: None
    sim.initialize(input_file=copy.deepcopy(dataset))
    t0 = time.time()
    sim.run_model()
    out = harness.summary()
    out.update({"policy": policy_name, "seed": seed, "failure_mode": failure_mode, "wall_s": time.time() - t0})
    return out
