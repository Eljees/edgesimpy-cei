import copy
import random

import numpy as np
import pytest

from edge_sim_py import Simulator
from edge_sim_py.components import Application, EdgeServer, Service, Topology, User

from edgesimpy_cei.baselines import BestFit, FirstFit, WorstFitMigration
from edgesimpy_cei.evaluation import app_delay
from edgesimpy_cei.policy import CriticalityAwarePlacement, LatencyAwarePlacement
from edgesimpy_cei.runner import simulate
from edgesimpy_cei.scenarios import build_scenario, describe


def run(dataset, policy, steps, seed=1):
    random.seed(seed)
    np.random.seed(seed)
    sim = Simulator(
        tick_duration=1,
        tick_unit="seconds",
        stopping_criterion=lambda m: m.schedule.steps == steps,
        resource_management_algorithm=policy,
        dump_interval=float("inf"),
    )
    sim.monitor = lambda: None
    sim.initialize(input_file=copy.deepcopy(dataset))
    sim.run_model()
    return sim


@pytest.mark.parametrize(
    "policy",
    [FirstFit, BestFit, WorstFitMigration, LatencyAwarePlacement, CriticalityAwarePlacement],
)
def test_every_service_is_placed_and_capacity_holds(sample2, policy):
    run(sample2, policy(), 40)
    assert all(s.server is not None for s in Service.all())
    for server in EdgeServer.all():
        assert server.cpu_demand <= server.cpu
        assert server.memory_demand <= server.memory


def test_first_fit_matches_the_tutorial_outcome(sample2):
    # the tutorial places all six services on the first edge server
    run(sample2, FirstFit(), 40)
    assert {s.server.id for s in Service.all()} == {1}


def test_latency_aware_hosts_minimise_delay(sample2):
    policy = LatencyAwarePlacement()
    sim = run(sample2, policy, 40)
    for app in Application.all():
        hosts = {svc: svc.server for svc in app.services}
        here = policy.chain_delay(app, hosts)
        for server in EdgeServer.all():
            trial = {svc: server for svc in app.services}
            assert here <= policy.chain_delay(app, trial) + 1e-9


def test_criticality_aware_meets_the_sla_when_a_host_allows_it(sample2):
    policy = CriticalityAwarePlacement()
    run(sample2, policy, 40)
    for app in Application.all():
        hosts = {svc: svc.server for svc in app.services}
        best = min(policy.chain_delay(app, {svc: s for svc in app.services}) for s in EdgeServer.all())
        if best <= policy.sla(app):
            assert policy.chain_delay(app, hosts) <= policy.sla(app)


def test_harness_delay_equals_edgesimpy_delay(sample2):
    run(sample2, LatencyAwarePlacement(), 80)
    import networkx as nx

    delays = dict(nx.all_pairs_dijkstra_path_length(Topology.first(), weight="delay"))
    for user in User.all():
        for app in user.applications:
            ours = app_delay(user, app, delays)
            assert ours == pytest.approx(user.delays[str(app.id)])


def test_chain_affinity_keeps_chains_together():
    sample = __import__("json").load(open(__import__("pathlib").Path(__file__).parent / "data" / "sample_dataset2.json"))
    data = build_scenario(seed=7, sample_dataset=sample, topology="hex", grid=(5, 5), n_servers=8, n_users=8)
    run(data, CriticalityAwarePlacement(), 200)
    split = together = 0
    for app in Application.all():
        hosts = {s.server for s in app.services}
        if len(app.services) > 1:
            together += len(hosts) == 1
            split += len(hosts) > 1
    assert together >= split


def test_generated_scenario_uses_power_fractions():
    sample = __import__("json").load(open(__import__("pathlib").Path(__file__).parent / "data" / "sample_dataset2.json"))
    data = build_scenario(seed=3, sample_dataset=sample)
    for s in data["EdgeServer"]:
        frac = s["attributes"]["power_model_parameters"]["static_power_percentage"]
        assert 0.0 < frac < 1.0
    info = describe(data)
    assert info["servers"] == 16 and info["users"] == 24 and info["base_stations"] == 49


def test_simulate_is_deterministic(sample2):
    a = simulate(sample2, "cei", seed=5, horizon=200, fail_step=150, warmup=50)
    b = simulate(sample2, "cei", seed=5, horizon=200, fail_step=150, warmup=50)
    for key in ("sla_violation_rate", "mean_delay", "migrations", "central_blast_radius", "region_blast_radius"):
        assert a[key] == b[key]
