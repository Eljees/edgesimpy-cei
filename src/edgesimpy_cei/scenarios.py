"""Scenario builders built from EdgeSimPy's own dataset generator.

``build_scenario`` follows the construction of the tutorial sample datasets
(5 ms links at 12.5 bandwidth units, 5 ms wireless delay, Pathway mobility,
always-on circular access, the sample datasets' DockerHub images) on a larger
map. It uses the generator's hexagonal grid, its partially connected hexagonal
mesh or Barabasi-Albert topology, its six edge-server models and its worst-fit
registry placement.

The generator at EdgeSimPy 76eb5ea stores ``static_power_percentage`` in
watts, while ``LinearServerPowerModel`` multiplies it by the maximum power as a
fraction. The builder converts a value above 1 to the fraction the model
expects, which is what the sample datasets contain (E5430: 166 W of 265 W =
0.6264), and leaves a fraction unchanged, so it also works once the generator
stores fractions.
"""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import networkx as nx
import numpy as np

from edge_sim_py.component_manager import ComponentManager
from edge_sim_py.components import (
    Application,
    BaseStation,
    CircularDurationAndIntervalAccessPattern,
    LinearServerPowerModel,
    NetworkLink,
    Service,
    Topology,
    User,
)
from edge_sim_py.components.mobility_models import pathway
from edge_sim_py.dataset_generator import (
    barabasi_albert,
    create_container_registries,
    e5430,
    e5507,
    e5645,
    hexagonal_grid,
    jetson_nano,
    jetson_tx2,
    partially_connected_hexagonal_mesh,
    raspberry_pi4,
    sample_switch,
    worst_fit_registries,
)
from edge_sim_py.dataset_generator.network_topologies.partially_connected_hexagonal_mesh import (
    find_neighbors_hexagonal_grid,
)

from .mobility import central_pathway
from .scoring import composite_centrality

SERVER_MODELS = [e5430, e5507, e5645, jetson_tx2, jetson_nano, raspberry_pi4]
LINK = {"delay": 5, "bandwidth": 12.5}


def reset_components():
    for cls in ComponentManager.__subclasses__():
        if cls.__name__ != "Simulator":
            cls._instances = []
            cls._object_count = 0


def export_components() -> dict:
    """Same output as ``ComponentManager.export_scenario`` without writing a file."""
    skip = {"Simulator", "Topology", "NetworkFlow"}
    return {
        cls.__name__: [obj._to_dict() for obj in cls._instances]
        for cls in ComponentManager.__subclasses__()
        if cls.__name__ not in skip
    }


def image_specs(sample_dataset: dict) -> list:
    """Container image specifications (with layers) taken from a sample dataset."""
    layers = {layer["attributes"]["digest"]: layer["attributes"] for layer in sample_dataset["ContainerLayer"]}
    specs, seen = [], set()
    for img in sample_dataset["ContainerImage"]:
        a = img["attributes"]
        if a["digest"] in seen:
            continue
        seen.add(a["digest"])
        specs.append(
            {
                "name": a["name"],
                "tag": a["tag"],
                "digest": a["digest"],
                "architecture": a.get("architecture", ""),
                "layers": [
                    {"digest": d, "size": layers[d]["size"], "instruction": layers[d]["instruction"]}
                    for d in a["layers_digests"]
                ],
            }
        )
    return specs


def _hex_edge_count(coords) -> int:
    edges = set()
    for c in coords:
        for n in find_neighbors_hexagonal_grid(map_coordinates=coords, current_position=c):
            edges.add(frozenset((tuple(c), tuple(n))))
    return len(edges)


def build_scenario(
    seed: int,
    sample_dataset: dict,
    topology: str = "hex",
    grid=(7, 7),
    n_servers: int = 16,
    n_users: int = 24,
    max_chain: int = 3,
    slas=(25, 45),
    n_registries: int = 2,
    user_weighting: str = "uniform",
    user_exponent: float | None = None,
    mobility_exponent: float | None = None,
    delay_range: tuple | None = None,
    cpu_choices=(1, 2),
    state_choices=(0,),
) -> dict:
    """Build one EdgeSimPy scenario as a dataset dictionary.

    ``user_weighting="centrality"`` starts users at base stations drawn with
    probability proportional to the fourth power of the site's composite
    centrality (``user_exponent`` sets another power). ``"uniform"`` draws every
    base station equally. ``mobility_exponent`` switches users to
    ``central_pathway`` mobility with that exponent. ``delay_range=(lo, hi)``
    draws each link delay uniformly from that range (ms) with a separate random
    stream, so the rest of the scenario matches the same seed with uniform delays.
    ``state_choices`` gives services a state size (0 is stateless).
    """
    random.seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    reset_components()

    coords = hexagonal_grid(x_size=grid[0], y_size=grid[1])
    for c in coords:
        bs = BaseStation()
        bs.coordinates = c
        bs.wireless_delay = 5
        bs._connect_to_network_switch(sample_switch())

    switches = [b.network_switch for b in BaseStation.all()]
    if topology == "hex":
        spec = [{"number_of_objects": _hex_edge_count(coords), **LINK}]
        topo = partially_connected_hexagonal_mesh(network_nodes=switches, link_specifications=spec)
    elif topology == "ba":
        m = 2
        spec = [{"number_of_objects": (len(switches) - m) * m, **LINK}]
        topo = barabasi_albert(network_nodes=switches, link_specifications=spec, min_links_per_node=m, seed=seed)
    else:
        raise ValueError(topology)
    if delay_range is not None:
        drng = random.Random(seed + 7919)
        for link in sorted(NetworkLink.all(), key=lambda link: link["id"]):
            link["delay"] = round(drng.uniform(*delay_range), 1)

    if user_weighting == "centrality" and user_exponent is None:
        user_exponent = 4
    elif user_weighting not in ("uniform", "centrality"):
        raise ValueError(user_weighting)
    user_weights = None
    if user_exponent is not None:
        cen = composite_centrality(topo)
        user_weights = [cen[b.network_switch] ** user_exponent for b in BaseStation.all()]

    _populate(rng, sample_dataset, n_servers, n_users, max_chain, list(slas), n_registries, user_weights,
              mobility_exponent, cpu_choices, state_choices)
    data = export_components()
    reset_components()
    return data


def static_power_fraction(params: dict) -> float:
    """Static power as the fraction of maximum power that EdgeSimPy's power models expect.

    A value above 1 is read as watts (the generator's server builders at 76eb5ea) and divided by
    ``max_power_consumption``. A value of 1 or less is already a fraction and is returned as is.
    """
    static = params["static_power_percentage"]
    return static / params["max_power_consumption"] if static > 1 else static


def _populate(rng, sample_dataset, n_servers, n_users, max_chain, slas, n_registries, user_weights,
              mobility_exponent=None, cpu_choices=(1, 2), state_choices=(0,)):
    """Servers, registries, applications and users, in a fixed order of random draws."""
    stations = rng.sample(BaseStation.all(), n_servers)
    servers = []
    for i, bs in enumerate(stations):
        server = SERVER_MODELS[i % len(SERVER_MODELS)]()
        p = server.power_model_parameters
        p["static_power_percentage"] = static_power_fraction(p)
        server.power_model = LinearServerPowerModel
        bs._connect_to_edge_server(server)
        servers.append(server)

    images = image_specs(sample_dataset)
    registry_spec = [
        {
            "number_of_objects": n_registries,
            "cpu_demand": 1,
            "memory_demand": 1024,
            "images": [{"name": im["name"], "tag": im["tag"]} for im in images],
        }
    ]
    worst_fit_registries(create_container_registries(images, registry_spec), servers)

    app_images = [im for im in images if im["name"] != "registry"]
    for _ in range(n_users):
        app = Application()
        for _ in range(rng.randint(1, max_chain)):
            im = rng.choice(app_images)
            svc = Service(
                image_digest=im["digest"],
                label=im["name"],
                cpu_demand=rng.choice(cpu_choices),
                memory_demand=rng.choice([1024, 2048]),
                state=rng.choice(state_choices) if len(state_choices) > 1 else state_choices[0],
            )
            app.connect_to_service(svc)
        user = User()
        if mobility_exponent is None:
            user.mobility_model = pathway
        else:
            user.mobility_model = central_pathway
            user.mobility_model_parameters = {"exponent": float(mobility_exponent)}
        if user_weights is None:
            start = rng.choice(BaseStation.all())
        else:
            start = rng.choices(BaseStation.all(), weights=user_weights, k=1)[0]
        user._set_initial_position(coordinates=start.coordinates, number_of_replicates=2)
        user._connect_to_application(app=app, delay_sla=rng.choice(slas))
        CircularDurationAndIntervalAccessPattern(
            user=user, app=app, start=1, duration_values=[float("inf")], interval_values=[0]
        )


def haversine_km(a, b) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (a[0], a[1], b[0], b[1]))
    h = math.sin((lat2 - lat1) / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2
    return 2 * 6371.0 * math.asin(math.sqrt(h))


def geo_graph(graph: nx.Graph) -> nx.Graph:
    """Largest connected component of a graph whose nodes carry Latitude/Longitude, as a simple graph."""
    g = nx.Graph()
    for n, d in graph.nodes(data=True):
        if "Latitude" in d and "Longitude" in d:
            g.add_node(n, lat=float(d["Latitude"]), lon=float(d["Longitude"]))
    for u, v in graph.edges():
        if u in g and v in g and u != v:
            g.add_edge(u, v)
    if g.number_of_nodes() == 0:
        return g
    keep = max(nx.connected_components(g), key=len)
    return g.subgraph(keep).copy()


def build_graph_scenario(
    seed: int,
    sample_dataset: dict,
    graph: nx.Graph,
    sla_quantiles=(0.66, 0.99),
    km_per_ms: float = 200.0,
    hop_ms: float = 1.0,
    servers_per_site: float = 1 / 3,
    users_per_site: float = 1 / 2,
    max_chain: int = 3,
    n_registries: int = 2,
) -> dict:
    """An EdgeSimPy scenario on a real network graph (for example an Internet Topology Zoo map).

    ``graph`` is the output of ``geo_graph``. Each node becomes a base station with
    a switch. Each link's delay is ``hop_ms`` plus fibre propagation over the
    great-circle distance (``km_per_ms`` km per millisecond). The two SLA classes
    sit at ``sla_quantiles`` of the network's own user-to-site delay
    distribution, which is where 25 ms and 45 ms sit on the 49-site hexagonal map.
    Server and user counts scale with the number of sites, which keeps the CPU
    load near that of the 49-site scenarios.
    """
    random.seed(seed)
    np.random.seed(seed)
    rng = random.Random(seed)
    reset_components()

    nodes = sorted(graph.nodes(), key=str)
    used, station = set(), {}
    for n in nodes:
        d = graph.nodes[n]
        c = [int(round(d["lon"] * 100)), int(round(d["lat"] * 100))]
        while tuple(c) in used:
            c[0] += 1
        used.add(tuple(c))
        bs = BaseStation()
        bs.coordinates = c
        bs.wireless_delay = 5
        bs._connect_to_network_switch(sample_switch())
        station[n] = bs

    topo = Topology()
    topo.add_nodes_from(bs.network_switch for bs in station.values())
    for u, v in sorted(graph.edges(), key=lambda e: (str(e[0]), str(e[1]))):
        su, sv = station[u].network_switch, station[v].network_switch
        km = haversine_km((graph.nodes[u]["lat"], graph.nodes[u]["lon"]), (graph.nodes[v]["lat"], graph.nodes[v]["lon"]))
        link = NetworkLink()
        link["topology"] = topo
        link["nodes"] = [su, sv]
        link["delay"] = round(hop_ms + km / km_per_ms, 2)
        link["bandwidth"] = LINK["bandwidth"]
        topo.add_edge(su, sv)
        topo._adj[su][sv] = link
        topo._adj[sv][su] = link

    lengths = dict(nx.all_pairs_dijkstra_path_length(topo, weight="delay"))
    pair_delays = sorted(5 + d for a in lengths.values() for d in a.values())
    slas = [round(float(np.quantile(pair_delays, q)), 1) for q in sla_quantiles]

    n = len(nodes)
    n_servers = max(4, round(n * servers_per_site))
    n_users = max(4, round(n * users_per_site))
    _populate(rng, sample_dataset, n_servers, n_users, max_chain, slas, n_registries, None)
    data = export_components()
    reset_components()
    return data


def load_dataset(path) -> dict:
    with open(Path(path), encoding="utf-8") as fh:
        return json.load(fh)


def describe(data: dict) -> dict:
    """Counts and load of a dataset dictionary."""
    cpu_cap = sum(s["attributes"]["cpu"] for s in data["EdgeServer"])
    cpu_svc = sum(s["attributes"]["cpu_demand"] for s in data["Service"])
    cpu_reg = sum(r["attributes"]["cpu_demand"] for r in data.get("ContainerRegistry", []))
    return {
        "base_stations": len(data["BaseStation"]),
        "links": len(data["NetworkLink"]),
        "servers": len(data["EdgeServer"]),
        "users": len(data["User"]),
        "services": len(data["Service"]),
        "cpu_load": (cpu_svc + cpu_reg) / cpu_cap if cpu_cap else float("nan"),
    }
