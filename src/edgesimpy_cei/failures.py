"""Correlated failures for EdgeSimPy scenarios and the blast radius they cause.

Two kinds of measurement are provided.

``site_blast_radius`` is analytic: given the current placement, it removes a set of
base-station sites (the site's network switch and every edge server attached to
it) and counts the (user, application) pairs that break. A pair breaks when a
service it needs ran on a failed server, when its user can no longer reach the
chain, or when the rerouted chain misses a delay SLA it met before. Users attached
to a failed site are counted as unservable and left out of the blast radius,
because no placement could have saved them.

``inject_server_failure`` is dynamic: during a simulation it marks servers as
unavailable and takes their services down, so the running policy has to place
them again. Network switches keep routing in this mode.
"""

from __future__ import annotations

import random

import networkx as nx

from edge_sim_py.components.application import Application
from edge_sim_py.components.base_station import BaseStation
from edge_sim_py.components.edge_server import EdgeServer
from edge_sim_py.components.service import Service
from edge_sim_py.components.topology import Topology

from .policy import in_flight, last_migration, planned_host
from .scoring import composite_centrality

INF = float("inf")


def registry_hosts() -> set:
    return {s for s in EdgeServer.all() if s.container_registries}


def failure_candidates() -> list:
    """Servers that may fail. Registry hosts are protected so services can always be re-pulled."""
    protected = registry_hosts()
    return [s for s in EdgeServer.all() if s not in protected]


def central_servers(k: int) -> list:
    """The ``k`` failure candidates whose switch has the highest composite centrality."""
    cen = composite_centrality(Topology.first())
    cands = failure_candidates()
    return sorted(cands, key=lambda s: (-cen.get(s.base_station.network_switch, 0.0), s.id))[:k]


def region_servers(rng: random.Random, hops: int = 1) -> list:
    """Servers within ``hops`` of a random base station that hosts a failure candidate."""
    topo = Topology.first()
    cands = failure_candidates()
    if not cands:
        return []
    centre = rng.choice(sorted({s.base_station for s in cands}, key=lambda b: b.id))
    near = nx.single_source_shortest_path_length(topo, centre.network_switch, cutoff=hops)
    sites = {sw.base_station for sw in near}
    return [s for s in cands if s.base_station in sites]


def random_servers(rng: random.Random, k: int) -> list:
    cands = sorted(failure_candidates(), key=lambda s: s.id)
    return rng.sample(cands, min(k, len(cands)))


def surviving_graph(topology, failed_switches) -> nx.Graph:
    """A plain ``networkx.Graph`` copy of the topology without the failed switches.

    ``Topology.subgraph`` would build a new ``Topology`` object, which EdgeSimPy
    registers as an extra agent with no model, so a plain graph is used instead.
    """
    g = nx.Graph()
    g.add_nodes_from(n for n in topology.nodes if n not in failed_switches)
    for u, v, link in topology.edges(data=True):
        if u not in failed_switches and v not in failed_switches:
            g.add_edge(u, v, delay=link["delay"])
    return g


def _chain_delay(user, app, hosts: dict, delays: dict) -> float:
    delay = user.base_station.wireless_delay
    prev = user.base_station.network_switch
    for svc in app.services:
        host = hosts[svc]
        sw = host.base_station.network_switch
        if sw is not prev:
            d = delays.get(prev, {}).get(sw, INF)
            if d == INF:
                return INF
            delay += d
        prev = sw
    return delay


def site_blast_radius(failed_sites, base_delays: dict | None = None) -> dict:
    """Analytic impact of losing the given base-station sites under the current placement."""
    topo = Topology.first()
    failed_sites = set(failed_sites)
    failed_switches = {bs.network_switch for bs in failed_sites}
    failed_servers = {s for s in EdgeServer.all() if s.base_station in failed_sites}

    if base_delays is None:
        base_delays = dict(nx.all_pairs_dijkstra_path_length(topo, weight="delay"))
    after = dict(nx.all_pairs_dijkstra_path_length(surviving_graph(topo, failed_switches), weight="delay"))

    out = {"pairs_up": 0, "unservable": 0, "server_loss": 0, "path_broken": 0, "sla_broken": 0}
    for app in Application.all():
        hosts = {svc: planned_host(svc) for svc in app.services}
        if any(h is None for h in hosts.values()):
            continue
        for user in app.users:
            if user.base_station in failed_sites:
                out["unservable"] += 1
                continue
            sla = user.delay_slas[str(app.id)]
            before = _chain_delay(user, app, hosts, base_delays)
            out["pairs_up"] += 1
            if any(h in failed_servers for h in hosts.values()):
                out["server_loss"] += 1
                continue
            now = _chain_delay(user, app, hosts, after)
            if now == INF:
                out["path_broken"] += 1
            elif now > sla >= before:
                out["sla_broken"] += 1
    broken = out["server_loss"] + out["path_broken"] + out["sla_broken"]
    out["blast_radius"] = broken / out["pairs_up"] if out["pairs_up"] else 0.0
    out["services_lost"] = sum(1 for s in Service.all() if planned_host(s) in failed_servers)
    out["failed_servers"] = len(failed_servers)
    return out


def sites_of(servers) -> set:
    return {s.base_station for s in servers}


def inject_server_failure(servers) -> list:
    """Mark ``servers`` unavailable and take their services down.

    * A service hosted on a failed server and not moving loses its host and must be
      placed again by the policy.
    * A service moving away from a failed server keeps its migration and is down
      until that migration finishes.
    * A migration into a failed server is cancelled and its reservation released.

    Returns the services that lost their host.
    """
    failed = set(servers)
    lost = []
    for server in failed:
        server.available = False
        server.waiting_queue = []
        for registry in server.container_registries:
            registry.available = False
    for svc in Service.all():
        m = last_migration(svc)
        moving = in_flight(svc)
        if moving and m["target"] in failed:
            target = m["target"]
            target.cpu_demand -= svc.cpu_demand
            target.memory_demand -= svc.memory_demand
            target.ongoing_migrations -= 1
            if svc.server is not None:
                svc.server.ongoing_migrations -= 1
            svc._Service__migrations.pop()
            svc.being_provisioned = False
            if svc.server is None:
                lost.append(svc)
            elif svc.server in failed:
                _drop(svc)
                lost.append(svc)
        elif svc.server in failed:
            if moving:
                svc._available = False
            else:
                _drop(svc)
                lost.append(svc)
    return lost


def _drop(svc):
    server = svc.server
    server.cpu_demand -= svc.cpu_demand
    server.memory_demand -= svc.memory_demand
    if svc in server.services:
        server.services.remove(svc)
    svc.server = None
    svc._available = False
    svc.being_provisioned = False


def base_station_count() -> int:
    return BaseStation.count()
