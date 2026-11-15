import copy
import random

import numpy as np

from edge_sim_py import Simulator
from edge_sim_py.components import Application, EdgeServer, Service, Topology, User

from edgesimpy_cei.failures import (
    central_servers,
    failure_candidates,
    inject_server_failure,
    registry_hosts,
    site_blast_radius,
    sites_of,
)
from edgesimpy_cei.policy import LatencyAwarePlacement


def start(dataset, steps=40, seed=1):
    random.seed(seed)
    np.random.seed(seed)
    policy = LatencyAwarePlacement()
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
    return sim, policy


def test_registry_hosts_never_fail(sample2):
    start(sample2)
    protected = registry_hosts()
    assert protected
    assert not protected & set(failure_candidates())
    assert not protected & set(central_servers(3))


def test_blast_radius_counts_server_loss(sample2):
    start(sample2)
    hosts = {s.server for s in Service.all()}
    victim = sorted((h for h in hosts if h in failure_candidates()), key=lambda s: s.id)[0]
    users_on_victim_site = {u for u in User.all() if u.base_station is victim.base_station}
    expected = 0
    for app in Application.all():
        if any(s.server is victim for s in app.services):
            expected += sum(1 for u in app.users if u not in users_on_victim_site)
    out = site_blast_radius(sites_of([victim]))
    assert out["server_loss"] == expected
    assert out["services_lost"] == sum(1 for s in Service.all() if s.server is victim)
    assert 0.0 <= out["blast_radius"] <= 1.0


def test_blast_radius_does_not_add_topology_agents(sample2):
    start(sample2)
    before = len(Topology.all())
    site_blast_radius(sites_of(failure_candidates()[:2]))
    assert len(Topology.all()) == before == 1


def test_injected_failure_releases_demand_and_policy_recovers(sample2):
    sim, policy = start(sample2, steps=40)
    hosts = sorted({s.server for s in Service.all() if s.server in failure_candidates()}, key=lambda s: s.id)
    victim = hosts[0]
    on_victim = [s for s in Service.all() if s.server is victim]
    lost = inject_server_failure([victim])
    assert set(lost) == set(on_victim)
    assert victim.available is False
    assert victim.cpu_demand == 0 and victim.services == []
    assert all(s.server is None and not s._available for s in lost)

    sim.stopping_criterion = lambda m: m.schedule.steps == 140
    sim.running = True
    sim.run_model()
    assert all(s.server is not None and s.server is not victim and s._available for s in Service.all())
    assert all(s.server.available for s in Service.all())


def test_pre_failure_migrations_do_not_depend_on_the_failure(sample2):
    # worst-fit keeps migrating, so some migrations are in flight when servers fail;
    # cancelling them must not change the pre-failure count
    from edgesimpy_cei.runner import simulate
    from edgesimpy_cei.scenarios import build_scenario

    data = build_scenario(seed=2, sample_dataset=sample2, grid=(5, 5), n_servers=8, n_users=8)
    runs = [simulate(data, "worst_fit", seed=2, horizon=400, fail_step=300, warmup=100, failure_mode=m) for m in ("central", "region")]
    assert runs[0]["migrations"] == runs[1]["migrations"]
    assert any(r["migrations_cancelled_at_failure"] > 0 for r in runs)
