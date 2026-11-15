import math

import networkx as nx
import numpy as np
import pytest

from edgesimpy_cei.scoring import composite_centrality, demand_entropy, placement_objective
from edgesimpy_cei.screening import screen, spearman


def test_composite_centrality_is_max_normalised_and_ranks_the_hub_first():
    g = nx.star_graph(5)  # node 0 is the hub
    c = composite_centrality(g)
    assert c[0] == pytest.approx(1.0)
    assert all(0.0 <= v <= 1.0 for v in c.values())
    assert all(c[0] > c[i] for i in range(1, 6))


def test_composite_centrality_matches_its_definition():
    g = nx.path_graph(4)
    pr, bw = nx.pagerank(g), nx.betweenness_centrality(g)
    dg, cl = nx.degree_centrality(g), nx.closeness_centrality(g)
    raw = {n: 0.35 * pr[n] + 0.30 * bw[n] + 0.20 * dg[n] + 0.15 * cl[n] for n in g}
    top = max(raw.values())
    c = composite_centrality(g)
    for n in g:
        assert c[n] == pytest.approx(raw[n] / top)


def test_demand_entropy_bounds():
    assert demand_entropy([]) == 0.0
    assert demand_entropy([0.5] * 20) == 0.0
    spread = [i / 10 + 0.05 for i in range(10)]
    assert demand_entropy(spread) == pytest.approx(1.0)


def test_placement_objective_matches_the_iemcon_formula():
    load = np.array([4.0, 4.0, 0.0, 0.0])
    c = np.array([1.0, 1.0, 0.2, 0.2])
    p = load / load.sum()
    h = -(p[p > 0] * np.log(p[p > 0])).sum() / math.log(4)
    phi = (c * p).sum() / c.max()
    expected = (1 - 0.35) * (h - 0.5 * phi) - 0.35 * 0.5
    assert placement_objective(load, c, 0.5) == pytest.approx(expected)


def test_objective_prefers_spreading_and_low_criticality():
    c = np.array([1.0, 0.2, 0.2])
    on_hub = placement_objective([2, 1, 1], c, 0.0)
    off_hub = placement_objective([1, 2, 1], c, 0.0)
    assert off_hub > on_hub
    assert placement_objective([1, 1, 1], [1, 1, 1], 0.0) > placement_objective([3, 0, 0], [1, 1, 1], 0.0)


def test_spearman_and_screen():
    assert spearman([1, 2, 3, 4], [10, 20, 30, 40]) == pytest.approx(1.0)
    assert math.isnan(spearman([1, 1, 1], [1, 2, 3]))

    class BS:
        def __init__(self, sw, users):
            self.network_switch, self.users = sw, users

    g = nx.star_graph(4)
    hub_heavy = [BS(0, [1] * 9)] + [BS(i, [1] * (i % 2)) for i in range(1, 5)]
    out = screen(g, hub_heavy)
    assert set(out) == {"rho", "collinear", "advice"}
    assert out["rho"] > 0.5
