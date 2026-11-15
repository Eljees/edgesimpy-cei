"""Latency-aware and criticality-aware service placement for EdgeSimPy.

Both policies are callables that EdgeSimPy runs once per time step through
``Simulator(resource_management_algorithm=policy)``. They share one control loop:

1. Place every service that has no host, application by application, in the order
   of each application's service chain.
2. When an application with all services up misses its delay SLA (for example
   because its user moved), and every service in it has been still for
   ``cooldown`` steps, re-plan the chain and migrate the services whose host
   changes, if the new plan lowers the estimated delay.

They differ only in how a host is chosen:

* ``LatencyAwarePlacement`` (the common "follow the user" heuristic) picks the
  host with the lowest estimated application delay.
* ``CriticalityAwarePlacement`` keeps only hosts that meet the delay SLA and
  among them maximises the placement objective of Pokharel's Centrality-Entropy
  Index (IEMCON 2026): spread load (entropy), keep load off high-criticality
  servers (centrality, demand entropy, declared risk) and weigh power.
"""

from __future__ import annotations

import math

from collections import defaultdict, deque
from types import SimpleNamespace

from edge_sim_py.components.application import Application
from edge_sim_py.components.edge_server import EdgeServer
from edge_sim_py.components.topology import Topology

from .scoring import composite_centrality, placement_objective, server_scores, switch_delays

INF = float("inf")


def last_migration(service):
    migrations = service._Service__migrations
    return migrations[-1] if migrations else None


def in_flight(service):
    m = last_migration(service)
    return m is not None and m["end"] is None


def planned_host(service):
    """The server a service runs on, or the server it is being provisioned to."""
    m = last_migration(service)
    if m is not None and m["end"] is None:
        return m["target"]
    return service.server


def server_power(server, cpu_demand: float, idle_off: bool = True) -> float:
    """Power of ``server`` at a hypothetical CPU demand, from its own power model.

    With ``idle_off`` an idle server (no demand) is counted as switched off.
    Without it the server draws its static power, as in EdgeSimPy's default.
    """
    if server.power_model is None or (idle_off and cpu_demand <= 0):
        return 0.0
    proxy = SimpleNamespace(
        active=True,
        power_model_parameters=server.power_model_parameters,
        cpu_demand=cpu_demand,
        cpu=server.cpu,
    )
    return float(server.power_model.get_power_consumption(device=proxy))


def max_power(server) -> float:
    return float(server.power_model_parameters.get("max_power_consumption", 0.0)) if server.power_model else 0.0


class _ChainPlacement:
    """Shared control loop. Subclasses implement ``rank_hosts``."""

    name = "base"

    def __init__(self, cooldown: int = 10):
        self.cooldown = cooldown
        self._delays = None
        self._topology = None
        self.migrations_started = 0

    # topology helpers -------------------------------------------------------
    def _refresh(self):
        topology = Topology.first()
        if topology is not self._topology:
            self._topology = topology
            self._delays = switch_delays(topology)
            self._centrality = composite_centrality(topology)

    def link_delay(self, bs_a, bs_b) -> float:
        if bs_a is bs_b:
            return 0.0
        return self._delays.get(bs_a.network_switch, {}).get(bs_b.network_switch, INF)

    def chain_delay(self, app, hosts: dict) -> float:
        """Estimated worst user delay of ``app`` given service -> server ``hosts``.

        Services without a host are skipped, which treats them as co-located with
        the previous service in the chain.
        """
        worst = 0.0
        for user in app.users:
            delay = user.base_station.wireless_delay
            prev = user.base_station
            for svc in app.services:
                host = hosts.get(svc)
                if host is None:
                    continue
                delay += self.link_delay(prev, host.base_station)
                prev = host.base_station
            worst = max(worst, delay)
        return worst

    @staticmethod
    def sla(app) -> float:
        return min(user.delay_slas[str(app.id)] for user in app.users) if app.users else INF

    def current_hosts(self, app) -> dict:
        return {svc: planned_host(svc) for svc in app.services}

    # candidate hosts ----------------------------------------------------------
    @staticmethod
    def servers():
        return [s for s in EdgeServer.all() if s.available]

    def candidates(self, service):
        current = planned_host(service)
        out = []
        for s in self.servers():
            if s is current or s.has_capacity_to_host(service=service):
                out.append(s)
        return out

    def rank_hosts(self, service, app, hosts: dict, candidates: list) -> list:
        raise NotImplementedError

    def choose(self, service, app, hosts):
        cands = self.candidates(service)
        if not cands:
            return None
        return self.rank_hosts(service, app, hosts, cands)[0]

    # per-step hook ------------------------------------------------------------
    def observe(self, step: int):
        """Called once per step before any decision (subclasses keep history here)."""

    def __call__(self, parameters: dict):
        self._refresh()
        step = parameters.get("current_step", 0)
        self.observe(step)
        apps = sorted(Application.all(), key=lambda a: a.id)

        # 1. initial placement and re-placement of services that lost their host
        for app in apps:
            hosts = self.current_hosts(app)
            for svc in app.services:
                if svc.server is None and not svc.being_provisioned:
                    host = self.choose(svc, app, hosts)
                    if host is not None:
                        svc.provision(target_server=host)
                        hosts[svc] = host

        # 2. SLA-driven migration
        for app in apps:
            services = app.services
            if any(s.server is None or s.being_provisioned or not s._available for s in services):
                continue
            if any(self._cooling(s, step) for s in services):
                continue
            hosts = self.current_hosts(app)
            now = self.chain_delay(app, hosts)
            if now <= self.sla(app):
                continue
            plan = dict(hosts)
            for svc in services:
                host = self.choose(svc, app, plan)
                if host is not None:
                    plan[svc] = host
            if self.chain_delay(app, plan) >= now:
                continue
            for svc in services:
                target = plan[svc]
                if target is not hosts[svc] and target.has_capacity_to_host(service=svc):
                    svc.provision(target_server=target)
                    self.migrations_started += 1

    def _cooling(self, service, step) -> bool:
        m = last_migration(service)
        return m is not None and m["end"] is not None and step - m["end"] < self.cooldown


class LatencyAwarePlacement(_ChainPlacement):
    """Follow-the-user baseline: the host with the lowest estimated app delay."""

    name = "latency-aware"

    def rank_hosts(self, service, app, hosts, candidates):
        def key(server):
            trial = dict(hosts)
            trial[service] = server
            free = (server.cpu - server.cpu_demand) / server.cpu
            return (self.chain_delay(app, trial), -free, server.id)

        return sorted(candidates, key=key)


class CriticalityAwarePlacement(_ChainPlacement):
    """Dependency-criticality placement: Centrality-Entropy Index objective under a delay SLA.

    The unit being spread is the application chain. EdgeSimPy applications are
    series chains (an application is up only when every service is up), so a chain
    split over three servers is exposed to three failures. The head of a chain is
    placed by the objective together with the rest of the chain, and each later
    service stays with the previous one when that host can take it within the SLA.

    Args:
        lam: weight of the normalised power term (IEMCON default 0.35).
        g: weight of the criticality-weighted load term Phi (IEMCON default 0.5).
            ``g=0`` removes the criticality term and leaves spreading plus power.
        weights: ``alpha``/``beta``/``gamma`` for the server score.
        risk: server -> operator-declared risk tier in [0, 1].
        window: length of the CPU-utilisation history used for the entropy part.
        cooldown: steps a service must stay put before it can migrate again.
        chain_affinity: keep each chain together (see above).
        idle_off: count idle servers as switched off in the power term. The default
            (False) follows EdgeSimPy, where servers stay on.
        protect_fraction: governance floor (CEI's governance term R as a hard
            constraint). The operator declares the most central ``protect_fraction``
            of servers a protected tier (R = 1). A protected server is used only when
            no server outside the tier can host the chain within its SLA. 0 turns the
            floor off.
        centrality_bands: multi-level governance tiers. Servers are split by switch
            centrality into this many equal tiers, from the periphery to the core.
            Each chain goes to the least central tier that can host it within its
            SLA, and the CEI objective chooses within that tier. 0 turns tiers off.
            With one tier per server this becomes least-central placement with the
            CEI objective as a tie-break.
    """

    name = "criticality-aware"

    def __init__(
        self, lam=0.35, g=0.5, weights=None, risk=None, window=60, cooldown=10, chain_affinity=True, idle_off=False,
        protect_fraction=0.0, centrality_bands=0,
    ):
        super().__init__(cooldown=cooldown)
        self.lam, self.g = lam, g
        self.weights, self.risk = weights, risk
        self.chain_affinity, self.idle_off = chain_affinity, idle_off
        self.protect_fraction = float(protect_fraction)
        self.protected = set()
        self.centrality_bands = int(centrality_bands)
        self.band = {}
        self.history = defaultdict(lambda: deque(maxlen=window))
        self._scores = {}

    def _protected_tier(self) -> set:
        """The most central ``protect_fraction`` of servers (by switch centrality)."""
        if self.protect_fraction <= 0:
            return set()
        servers = sorted(EdgeServer.all(), key=lambda s: (-self._centrality.get(s.base_station.network_switch, 0.0), s.id))
        k = math.ceil(self.protect_fraction * len(servers))
        return set(servers[:k])

    def observe(self, step):
        for s in EdgeServer.all():
            self.history[s].append(s.cpu_demand / s.cpu if s.cpu else 0.0)
        if self.protect_fraction > 0 and not self.protected:
            self.protected = self._protected_tier()
        if self.centrality_bands > 0 and not self.band:
            ordered = sorted(EdgeServer.all(), key=lambda s: (self._centrality.get(s.base_station.network_switch, 0.0), s.id))
            n = len(ordered)
            self.band = {s: min(self.centrality_bands - 1, i * self.centrality_bands // n) for i, s in enumerate(ordered)}
        risk = dict(self.risk or {})
        for s in self.protected:
            risk[s] = max(risk.get(s, 0.0), 1.0)
        servers = self.servers()
        self._scores = server_scores(
            servers, self._topology, self.history, risk, self.weights, centrality=self._centrality
        )

    def objective(self, servers, demand: dict) -> float:
        util = [demand[s] / s.cpu if s.cpu else 0.0 for s in servers]
        crit = [self._scores[s]["score"] for s in servers]
        pmax = sum(max_power(s) for s in servers)
        power = sum(server_power(s, demand[s], idle_off=self.idle_off) for s in servers)
        return placement_objective(util, crit, power / pmax if pmax > 0 else 0.0, lam=self.lam, g=self.g)

    @staticmethod
    def _unit(service, app) -> list:
        """``service`` plus the later chain members that sit with it (or have no host yet)."""
        idx = app.services.index(service)
        mine = planned_host(service)
        unit = [service]
        for svc in app.services[idx + 1 :]:
            host = planned_host(svc)
            if host is None or host is mine:
                unit.append(svc)
            else:
                break
        return unit

    def rank_hosts(self, service, app, hosts, candidates):
        sla = self.sla(app)
        idx = app.services.index(service)
        prev_host = hosts.get(app.services[idx - 1]) if idx > 0 else None
        if self.chain_affinity and prev_host is not None and prev_host in candidates:
            trial = dict(hosts)
            trial[service] = prev_host
            if self.chain_delay(app, trial) <= sla:
                rest = [s for s in candidates if s is not prev_host]
                return [prev_host] + self._rank(service, app, hosts, rest, [service], sla)
        unit = self._unit(service, app) if self.chain_affinity else [service]
        return self._rank(service, app, hosts, candidates, unit, sla)

    def _rank(self, service, app, hosts, candidates, unit, sla):
        if not candidates:
            return []
        servers = self.servers()
        base = {s: float(s.cpu_demand) for s in servers}
        for u in unit:
            host = planned_host(u)
            if host in base:
                base[host] -= u.cpu_demand
        need_cpu = sum(u.cpu_demand for u in unit)
        need_mem = sum(u.memory_demand for u in unit)

        def fits(server):
            back_cpu = sum(u.cpu_demand for u in unit if planned_host(u) is server)
            back_mem = sum(u.memory_demand for u in unit if planned_host(u) is server)
            free_cpu = server.cpu - server.cpu_demand + back_cpu
            free_mem = server.memory - server.memory_demand + back_mem
            return free_cpu >= need_cpu and free_mem >= need_mem

        def delay(server):
            trial = dict(hosts)
            for u in unit:
                trial[u] = server
            return self.chain_delay(app, trial)

        delays = {s: delay(s) for s in candidates}
        feasible = [s for s in candidates if delays[s] <= sla]
        if not feasible:
            return sorted(candidates, key=lambda s: (delays[s], s.id))

        def score(server):
            demand = dict(base)
            demand[server] += need_cpu
            return self.host_score(servers, demand, server)

        scored = {s: score(s) for s in feasible}

        def by_objective(group):
            if not group:
                return []
            best = max(scored[s] for s in group)
            # near-ties (1e-9) go to the lower delay, then the lower id
            return sorted(group, key=lambda s: (-round(scored[s] - best, 9), delays[s], s.id))

        whole = [s for s in feasible if fits(s)]
        part = [s for s in feasible if s not in whole]
        infeasible = sorted([s for s in candidates if s not in feasible], key=lambda s: (delays[s], s.id))
        if self.band:
            # multi-level governance tiers: least central tier first, CEI objective within a tier
            def banded(group):
                return sorted(group, key=lambda s: (self.band.get(s, 0), -round(scored[s], 9), delays[s], s.id))

            return banded(whole) + banded(part) + infeasible
        if self.protected:
            # governance floor: protected servers come after every open SLA-feasible server
            def open_(group):
                return [s for s in group if s not in self.protected]

            def prot(group):
                return [s for s in group if s in self.protected]

            return (by_objective(open_(whole)) + by_objective(open_(part)) + by_objective(prot(whole))
                    + by_objective(prot(part)) + infeasible)
        return by_objective(whole) + by_objective(part) + infeasible

    def host_score(self, servers, demand: dict, server) -> float:
        """Score of placing the unit on ``server`` (higher is better): the CEI objective."""
        return self.objective(servers, demand)

    def scores(self) -> dict:
        """Latest server scores (server -> parts), for inspection."""
        return dict(self._scores)


class SLAFilteredPlacement(CriticalityAwarePlacement):
    """Baselines that share every part of the criticality-aware policy except the host score.

    Same control loop, same SLA filter, same chain units, same migration trigger.
    Only the choice among SLA-feasible hosts differs:

    * ``rule="balanced"``: the host with the largest free CPU share after placement
      (plain load balancing).
    * ``rule="least_central"``: the host whose switch has the lowest composite
      centrality, ties broken by free CPU share (structure without load or entropy).

    They answer whether the CEI objective adds anything beyond load balancing or
    beyond avoiding central sites.
    """

    def __init__(self, rule: str = "balanced", **kwargs):
        if rule not in ("balanced", "least_central"):
            raise ValueError(rule)
        super().__init__(**kwargs)
        self.rule = rule
        self.name = f"sla-{rule.replace('_', '-')}"

    def host_score(self, servers, demand, server) -> float:
        free = (server.cpu - demand[server]) / server.cpu if server.cpu else 0.0
        if self.rule == "balanced":
            return free
        return -self._centrality.get(server.base_station.network_switch, 0.0) + 1e-6 * free
