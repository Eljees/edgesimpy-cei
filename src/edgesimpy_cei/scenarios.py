"""Scenario builders built from EdgeSimPy's own dataset generator.

``build_scenario`` follows the construction of the tutorial sample datasets
(5 ms links at 12.5 bandwidth units, 5 ms wireless delay, Pathway mobility,
always-on circular access, the sample datasets' DockerHub images) on a larger
map. It uses the generator's hexagonal grid, its partially connected hexagonal
mesh or Barabasi-Albert topology, its six edge-server models and its worst-fit
registry placement.

The generator stores ``static_power_percentage`` in watts, while
``LinearServerPowerModel`` multiplies it by the maximum power as a fraction.
The builder converts it to the fraction the model expects, which is what the
sample datasets contain (E5430: 166 W of 265 W = 0.6264).
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np

from edge_sim_py.component_manager import ComponentManager
from edge_sim_py.components import (
    Application,
    BaseStation,
    CircularDurationAndIntervalAccessPattern,
    LinearServerPowerModel,
    Service,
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
) -> dict:
    """Build one EdgeSimPy scenario as a dataset dictionary.

    ``user_weighting="centrality"`` starts users at base stations drawn with
    probability proportional to the fourth power of the site's composite
    centrality, so that demand follows network structure (the regime the Milan
    screening study found). ``"uniform"`` draws every base station equally.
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
    if user_weighting == "centrality":
        cen = composite_centrality(topo)
        user_weights = [cen[b.network_switch] ** 4 for b in BaseStation.all()]
    elif user_weighting == "uniform":
        user_weights = None
    else:
        raise ValueError(user_weighting)

    stations = rng.sample(BaseStation.all(), n_servers)
    servers = []
    for i, bs in enumerate(stations):
        server = SERVER_MODELS[i % len(SERVER_MODELS)]()
        p = server.power_model_parameters
        p["static_power_percentage"] = p["static_power_percentage"] / p["max_power_consumption"]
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
                cpu_demand=rng.choice([1, 2]),
                memory_demand=rng.choice([1024, 2048]),
                state=0,
            )
            app.connect_to_service(svc)
        user = User()
        user.mobility_model = pathway
        if user_weights is None:
            start = rng.choice(BaseStation.all())
        else:
            start = rng.choices(BaseStation.all(), weights=user_weights, k=1)[0]
        user._set_initial_position(coordinates=start.coordinates, number_of_replicates=2)
        user._connect_to_application(app=app, delay_sla=rng.choice(list(slas)))
        CircularDurationAndIntervalAccessPattern(
            user=user, app=app, start=1, duration_values=[float("inf")], interval_values=[0]
        )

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
