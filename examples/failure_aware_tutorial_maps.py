"""Run the failure-aware placement tutorial from edgesimpy-tutorials on ten generated maps.

The tutorial (notebooks/creating-failure-aware-placement-algorithm.ipynb) uses map 1. This script
builds maps 1 to 10 the same way and runs the tutorial's three placement algorithms and failure
measures on each, with the dataset's delay SLAs (25 and 45 ms) and with the tighter SLAs the
tutorial also tries (15 and 25 ms). The functions are the notebook's, with the dataset path passed in.

The package pins EdgeSimPy 76eb5ea, and the notebook was run on d4611f4. The two fixes merged in between
(EdgeSimPy#32 and #33) only change power figures, so placements, delays and these results are the same.

    python examples/failure_aware_tutorial_maps.py
"""

import json
import os
import tempfile
import urllib.request

import networkx as nx
import numpy as np
from edge_sim_py import BaseStation, EdgeServer, Service, Simulator, Topology, User

from edgesimpy_cei.scenarios import build_scenario

SAMPLE = "https://raw.githubusercontent.com/EdgeSimPy/edgesimpy-tutorials/cb3ea08/datasets/sample_dataset2.json"


_sample = None


def build_map(seed: int) -> str:
    """Write map `seed` as a dataset file and return its path (map 1 is the tutorial's sample_dataset3.json)."""
    global _sample
    if _sample is None:
        with urllib.request.urlopen(SAMPLE, timeout=60) as response:
            _sample = json.loads(response.read())
    sample = _sample
    data = build_scenario(seed, sample, topology="ba", max_chain=1, slas=(25, 45))
    path = os.path.join(tempfile.gettempdir(), f"failure_aware_map_{seed}.json")
    with open(path, "w") as f:
        f.write(json.dumps(data, indent=4))
    return path


# ---- The tutorial's functions -------------------------------------------------------------------


def stay_in_place(user: object):
    user.coordinates_trace.append(user.coordinates)


def stopping_criterion(model: object):
    return all(service.server != None for service in Service.all())


TIGHTER_SLAS = {25: 15, 45: 25}


def run_simulation(algorithm, dataset, new_delay_slas=None):
    simulator = Simulator(
        tick_duration=1,
        tick_unit="seconds",
        stopping_criterion=stopping_criterion,
        resource_management_algorithm=algorithm,
    )
    simulator.initialize(input_file=dataset)
    for user in User.all():
        user.mobility_model = stay_in_place
        if new_delay_slas:
            for application_id, delay_sla in user.delay_slas.items():
                user.delay_slas[application_id] = new_delay_slas[delay_sla]
    simulator.run_model()


def site_centrality():
    return nx.betweenness_centrality(Topology.first(), weight="delay")


def user_delay(user, edge_server):
    delay = user.base_station.wireless_delay
    delay += nx.shortest_path_length(
        G=Topology.first(),
        source=user.base_station.network_switch,
        target=edge_server.base_station.network_switch,
        weight="delay",
    )
    return delay


def least_central_placement(parameters):
    centrality = site_centrality()
    for service in Service.all():
        if service.server == None and not service.being_provisioned:
            application = service.application
            user = application.users[0]
            delay_sla = user.delay_slas[str(application.id)]
            candidates = [edge_server for edge_server in EdgeServer.all() if edge_server.has_capacity_to_host(service=service)]
            within_sla = [edge_server for edge_server in candidates if user_delay(user, edge_server) <= delay_sla]
            if within_sla:
                target = min(
                    within_sla,
                    key=lambda edge_server: (
                        centrality[edge_server.base_station.network_switch],
                        user_delay(user, edge_server),
                    ),
                )
            elif candidates:
                target = min(candidates, key=lambda edge_server: user_delay(user, edge_server))
            else:
                continue
            service.provision(target_server=target)


def first_fit_placement(parameters):
    for service in Service.all():
        if service.server == None and not service.being_provisioned:
            for edge_server in EdgeServer.all():
                if edge_server.has_capacity_to_host(service=service):
                    service.provision(target_server=edge_server)
                    break


def closest_server_placement(parameters):
    for service in Service.all():
        if service.server == None and not service.being_provisioned:
            user = service.application.users[0]
            candidates = [edge_server for edge_server in EdgeServer.all() if edge_server.has_capacity_to_host(service=service)]
            if candidates:
                service.provision(target_server=min(candidates, key=lambda edge_server: user_delay(user, edge_server)))


def users_affected(failed_sites):
    surviving_topology = nx.Graph(Topology.first())
    surviving_topology.remove_nodes_from([base_station.network_switch for base_station in failed_sites])
    affected_users = 0
    for user in User.all():
        if user.base_station in failed_sites:
            continue
        application = user.applications[0]
        delay_sla = user.delay_slas[str(application.id)]
        host_site = application.services[0].server.base_station
        if host_site in failed_sites:
            affected_users += 1
        elif not nx.has_path(surviving_topology, user.base_station.network_switch, host_site.network_switch):
            affected_users += 1
        else:
            delay_before = user_delay(user, application.services[0].server)
            delay_after = user.base_station.wireless_delay + nx.shortest_path_length(
                G=surviving_topology,
                source=user.base_station.network_switch,
                target=host_site.network_switch,
                weight="delay",
            )
            if delay_before <= delay_sla < delay_after:
                affected_users += 1
    return affected_users


def evaluate_failures():
    centrality = site_centrality()
    topology = Topology.first()
    server_sites = sorted(
        {server.base_station for server in EdgeServer.all()},
        key=lambda base_station: (-centrality[base_station.network_switch], base_station.id),
    )
    most_central_sites = set(server_sites[: round(0.2 * len(server_sites))])
    neighborhoods = []
    for base_station in BaseStation.all():
        linked_sites = {switch.base_station for switch in topology.neighbors(base_station.network_switch)}
        neighborhoods.append({base_station} | linked_sites)
    return {
        "Central failure": users_affected(most_central_sites),
        "Neighborhood failure (mean)": round(
            float(np.mean([users_affected(neighborhood) for neighborhood in neighborhoods])), 2
        ),
        "Worst single site": max(users_affected({site}) for site in server_sites),
        "Edge servers used": len({service.server for service in Service.all()}),
        "Users within SLA": sum(
            user_delay(user, user.applications[0].services[0].server) <= user.delay_slas[str(user.applications[0].id)]
            for user in User.all()
        ),
    }


# ---- Ten maps ----------------------------------------------------------------------------------

ALGORITHMS = {
    "First-Fit": first_fit_placement,
    "Closest server": closest_server_placement,
    "Least central": least_central_placement,
}


def summarize(rows, label):
    print(f"\n== {label}: mean over the ten maps")
    metrics = [key for key in rows[0] if key not in ("Map", "Algorithm")]
    for name in ALGORITHMS:
        mine = [row for row in rows if row["Algorithm"] == name]
        print(name, {metric: round(float(np.mean([row[metric] for row in mine])), 2) for metric in metrics})

    def by(seed, name):
        return next(row for row in rows if row["Map"] == seed and row["Algorithm"] == name)

    def count(test):
        return sum(1 for seed in range(1, 11) if test(seed))

    lc, ff, cs = "Least central", "First-Fit", "Closest server"
    print(
        "Least central has the fewest users hit by the central failure on",
        count(lambda s: by(s, lc)["Central failure"] < min(by(s, ff)["Central failure"], by(s, cs)["Central failure"])),
        "maps",
    )
    print(
        "Least central has the lowest neighborhood failure on",
        count(
            lambda s: by(s, lc)["Neighborhood failure (mean)"]
            < min(by(s, ff)["Neighborhood failure (mean)"], by(s, cs)["Neighborhood failure (mean)"])
        ),
        "maps",
    )
    print(
        "Closest server has the lowest neighborhood failure on",
        count(
            lambda s: by(s, cs)["Neighborhood failure (mean)"]
            < min(by(s, ff)["Neighborhood failure (mean)"], by(s, lc)["Neighborhood failure (mean)"])
        ),
        "maps",
    )
    print(
        "Least central's worst single site reaches more users than Closest server's on",
        count(lambda s: by(s, lc)["Worst single site"] > by(s, cs)["Worst single site"]),
        "maps",
    )
    print(
        "Edge servers used, per map:", {name: [by(s, name)["Edge servers used"] for s in range(1, 11)] for name in ALGORITHMS}
    )


def main():
    results = {"Dataset SLAs (25 and 45 ms)": [], "Tighter SLAs (15 and 25 ms)": []}
    for seed in range(1, 11):
        dataset = build_map(seed)
        for label, new_delay_slas in zip(results, (None, TIGHTER_SLAS)):
            for name, algorithm in ALGORITHMS.items():
                run_simulation(algorithm, dataset, new_delay_slas)
                results[label].append({"Map": seed, "Algorithm": name, **evaluate_failures()})
                print(label, results[label][-1])
    for label, rows in results.items():
        summarize(rows, label)


if __name__ == "__main__":
    main()
