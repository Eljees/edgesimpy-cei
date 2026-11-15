"""A mobility model whose destinations follow network centrality.

``central_pathway`` is EdgeSimPy's Pathway model (Bai and Helmy) with one change:
the next destination is drawn with probability proportional to
``centrality ** exponent`` of the destination's switch, instead of uniformly.
``exponent = 0`` gives uniform destinations. Larger exponents keep users near
the most central sites, so demand tracks network structure.

Register it with ``Simulator(user_defined_functions=[central_pathway])`` and set
``user.mobility_model_parameters = {"exponent": k}``.
"""

from __future__ import annotations

import random

import networkx as nx

from edge_sim_py.components.base_station import BaseStation

from .scoring import composite_centrality


def _centrality(topology) -> dict:
    cached = getattr(topology, "_cei_centrality", None)
    if cached is None or len(cached) != topology.number_of_nodes():
        cached = composite_centrality(topology)
        topology._cei_centrality = cached
    return cached


def central_pathway(user: object):
    """Pathway mobility with centrality-weighted destinations."""
    parameters = getattr(user, "mobility_model_parameters", None) or {}
    exponent = float(parameters.get("exponent", 0.0))
    n_paths = parameters.get("n_paths", 1)
    topology = user.model.topology
    cen = _centrality(topology)

    current = BaseStation.find_by(attribute_name="coordinates", attribute_value=user.coordinates)
    path_stations = []
    for i in range(n_paths):
        options = [bs for bs in BaseStation.all() if bs != current]
        weights = [max(cen.get(bs.network_switch, 0.0), 1e-9) ** exponent for bs in options]
        target = random.choices(options, weights=weights, k=1)[0]
        path = nx.shortest_path(G=topology, source=current.network_switch, target=target.network_switch)
        path_stations.extend(sw.base_station for sw in path)
        if i < n_paths - 1:
            current = path_stations.pop(-1)
        here = BaseStation.find_by(attribute_name="coordinates", attribute_value=user.coordinates)
        if path_stations and path_stations[0] == here:
            path_stations.pop(0)

    seconds = max(1, int(parameters.get("seconds_to_move", 60) / user.model.tick_duration))
    user.coordinates_trace.extend([bs.coordinates for bs in path_stations for _ in range(seconds)])
