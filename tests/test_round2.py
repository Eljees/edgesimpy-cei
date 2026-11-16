import hashlib
import json
import random

import networkx as nx
import pytest

from edge_sim_py.components import Application, Service

from edgesimpy_cei.policy import SLAFilteredPlacement
from edgesimpy_cei.runner import simulate
from edgesimpy_cei.scenarios import build_graph_scenario, build_scenario, static_power_fraction

from test_policies import run


def test_sla_filtered_baselines_place_everything_within_the_sla(sample2):
    for rule in ("balanced", "least_central"):
        policy = SLAFilteredPlacement(rule=rule)
        run(sample2, policy, 40)
        assert all(s.server is not None for s in Service.all())
        for app in Application.all():
            hosts = {svc: svc.server for svc in app.services}
            best = min(policy.chain_delay(app, {svc: s for svc in app.services}) for s in {h for h in hosts.values()})
            assert policy.chain_delay(app, hosts) <= max(policy.sla(app), best)
    with pytest.raises(ValueError):
        SLAFilteredPlacement(rule="nope")


def test_default_scenario_is_unchanged(sample2):
    # fingerprint of hex49 seed 1 recorded before round 2 (evidence/scenario_hashes_round1.txt)
    data = build_scenario(seed=1, sample_dataset=sample2, topology="hex")
    assert hashlib.sha256(json.dumps(data, sort_keys=True).encode()).hexdigest()[:16] == "48498b5d6d8f8bcc"


def test_delay_range_changes_only_link_delays(sample2):
    a = build_scenario(seed=4, sample_dataset=sample2, grid=(5, 5), n_servers=8, n_users=8)
    b = build_scenario(seed=4, sample_dataset=sample2, grid=(5, 5), n_servers=8, n_users=8, delay_range=(2.0, 10.0))
    da = [link["attributes"]["delay"] for link in a["NetworkLink"]]
    db = [link["attributes"]["delay"] for link in b["NetworkLink"]]
    assert set(da) == {5} and all(2.0 <= d <= 10.0 for d in db) and len(set(db)) > 1
    for key in ("EdgeServer", "User", "Service", "BaseStation"):
        assert a[key] == b[key]


def test_centrality_mobility_raises_the_centrality_demand_correlation(sample2):
    rhos = {}
    for k in (None, 8):
        data = build_scenario(seed=3, sample_dataset=sample2, n_users=40, max_chain=1, cpu_choices=(1,),
                              user_exponent=k, mobility_exponent=k)
        rhos[k] = simulate(data, "latency_aware", seed=3, horizon=500, fail_step=450, warmup=200)["rho_centrality_users"]
    assert rhos[8] > rhos[None] + 0.2


def test_graph_scenario_runs_on_a_geographic_graph(sample2):
    g = nx.random_geometric_graph(30, 0.35, seed=5)
    while not nx.is_connected(g):
        g = nx.random_geometric_graph(30, 0.35, seed=random.randint(0, 10_000))
    for n, (x, y) in nx.get_node_attributes(g, "pos").items():
        g.nodes[n]["lat"], g.nodes[n]["lon"] = 45 + 5 * y, 5 + 8 * x
    data = build_graph_scenario(seed=1, sample_dataset=sample2, graph=g)
    coords = [tuple(b["attributes"]["coordinates"]) for b in data["BaseStation"]]
    assert len(coords) == len(set(coords)) == 30
    slas = {v for u in data["User"] for v in u["attributes"]["delay_slas"].values()}
    assert len(slas) == 2
    out = simulate(data, "cei", seed=1, horizon=400, fail_step=350, warmup=150, extra_fractions=(0.1, 0.4))
    assert 0.0 <= out["central40_blast_radius"] <= 1.0
    assert out["n_snapshots"] > 0


def test_governance_floor_keeps_protected_servers_free_when_others_can_serve(sample2):
    from edgesimpy_cei.policy import CriticalityAwarePlacement

    data = build_scenario(seed=5, sample_dataset=sample2, n_users=12, slas=(90, 120))
    policy = CriticalityAwarePlacement(protect_fraction=0.25)
    run(data, policy, 120)
    assert len(policy.protected) == 4
    used = {s.server for s in Service.all()}
    # with loose SLAs and light load, every chain fits outside the protected tier
    assert not (used & policy.protected)
    assert all(policy.scores()[s]["risk"] == 1.0 for s in policy.protected)


def test_floor_off_is_the_round_one_policy(sample2):
    import pandas as pd
    from pathlib import Path

    from edgesimpy_cei.runner import simulate

    dev = Path(__file__).resolve().parents[2] / "results" / "dev" / "dev_v2.csv"
    if not dev.exists():
        pytest.skip("development results not present")
    data = build_scenario(seed=101, sample_dataset=sample2, topology="hex")
    out = simulate(data, "cei", seed=101, failure_mode="central")
    ref = pd.read_csv(dev).query("scenario == 'hex49' and seed == 101 and policy == 'cei' and failure_mode == 'central'").iloc[0]
    for key in ("sla_violation_rate", "mean_delay", "central_blast_radius", "random_blast_radius"):
        assert out[key] == pytest.approx(ref[key], abs=1e-12)


def test_static_power_is_converted_once():
    # Generator builders at EdgeSimPy 76eb5ea store watts. A fixed generator would store the fraction.
    assert static_power_fraction({"max_power_consumption": 265, "static_power_percentage": 166}) == pytest.approx(0.6264, abs=1e-4)
    assert static_power_fraction({"max_power_consumption": 265, "static_power_percentage": 166 / 265}) == pytest.approx(166 / 265)
    assert static_power_fraction({"max_power_consumption": 7.3, "static_power_percentage": 2.56}) == pytest.approx(2.56 / 7.3)
