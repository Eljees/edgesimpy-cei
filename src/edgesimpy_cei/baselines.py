"""Baseline policies taken from EdgeSimPy's tutorials and dataset generator.

* ``first_fit``: the placement algorithm of the ``creating-placement-algorithm``
  tutorial. Services never move once placed.
* ``best_fit``: the rule of the dataset generator's ``best_fit_services``
  (host with the least free CPU x memory x disk, geometric mean). Services never move.
* ``worst_fit``: the ``creating-migration-algorithm`` tutorial: every service whose
  10-step cooldown has passed moves to the server with the most free CPU.

All three skip servers marked unavailable, so after a failure they re-place the
services that lost their host with their own rule. Tutorial print statements
are left out.
"""

from __future__ import annotations

from edge_sim_py.components.edge_server import EdgeServer
from edge_sim_py.components.service import Service


def _available():
    return [s for s in EdgeServer.all() if s.available]


class _Counted:
    """Wraps a policy function so the number of migrations it starts is counted."""

    name = "base"

    def __init__(self):
        self.migrations_started = 0

    def observe(self, step):
        pass


class FirstFit(_Counted):
    name = "first-fit"

    def __call__(self, parameters):
        for service in Service.all():
            if service.server is None and not service.being_provisioned:
                for edge_server in _available():
                    if edge_server.has_capacity_to_host(service=service):
                        service.provision(target_server=edge_server)
                        break


class BestFit(_Counted):
    name = "best-fit"

    def __call__(self, parameters):
        for service in Service.all():
            if service.server is None and not service.being_provisioned:
                servers = sorted(
                    _available(),
                    key=lambda s: ((s.cpu - s.cpu_demand) * (s.memory - s.memory_demand) * (s.disk - s.disk_demand)) ** (1 / 3),
                )
                for edge_server in servers:
                    if edge_server.has_capacity_to_host(service=service):
                        service.provision(target_server=edge_server)
                        break


class WorstFitMigration(_Counted):
    name = "worst-fit"
    COOLDOWN_STEPS = 10

    def __call__(self, parameters):
        current_step = parameters["current_step"]
        for service in Service.all():
            migrations = service._Service__migrations
            if len(migrations) > 0 and migrations[-1]["end"] is not None:
                last_migration_ended_at = migrations[-1]["end"]
            else:
                last_migration_ended_at = None

            service_has_not_been_migrated_yet = len(migrations) == 0
            service_not_being_provisioned = service.being_provisioned is False
            cooldown_has_been_reached = (
                last_migration_ended_at is not None and current_step - last_migration_ended_at >= self.COOLDOWN_STEPS
            )
            # a service that lost its host to a failure is placed again at once
            lost_host = service.server is None and service_not_being_provisioned

            if service_has_not_been_migrated_yet or lost_host or (service_not_being_provisioned and cooldown_has_been_reached):
                edge_servers = sorted(_available(), key=lambda s: s.cpu - s.cpu_demand, reverse=True)
                for edge_server in edge_servers:
                    if edge_server.has_capacity_to_host(service=service):
                        if service.server != edge_server:
                            if service.server is not None:
                                self.migrations_started += 1
                            service.provision(target_server=edge_server)
                            break
