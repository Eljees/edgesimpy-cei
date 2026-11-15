"""Criticality scores for edge servers on an EdgeSimPy topology.

The score is the Centrality-Entropy Index (CEI) of Pokharel (FTC 2026, IEMCON 2026):

    score_i = alpha * C_i + beta * H_i + gamma * R_i

C_i is the composite centrality of the network switch that server i is attached to
(0.35 PageRank + 0.30 betweenness + 0.20 degree + 0.15 closeness, divided by the
largest value so it lies in [0, 1]). H_i is the Shannon entropy of the server's CPU
utilisation history over 10 bins in [0, 1], divided by log2(10). R_i is an
operator-declared risk tier in [0, 1]. The default weights are 0.40, 0.35 and 0.25.

The placement objective follows the IEMCON 2026 scheduler:

    J = (1 - lam) * (H(p) / log n - g * Phi) - lam * E

p is the share of placed CPU demand on each server, Phi is the score-weighted load
share sum_i score_i * p_i / max(score), and E is the cluster power divided by the
cluster's maximum power.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

import networkx as nx
import numpy as np

DEFAULT_WEIGHTS = {"alpha": 0.40, "beta": 0.35, "gamma": 0.25}


def composite_centrality(graph: nx.Graph) -> dict:
    """0.35 PageRank + 0.30 betweenness + 0.20 degree + 0.15 closeness, max-normalised."""
    if graph.number_of_nodes() == 0:
        return {}
    plain = nx.Graph(graph.edges())
    plain.add_nodes_from(graph.nodes())
    try:
        pr = nx.pagerank(plain, alpha=0.85)
    except nx.PowerIterationFailedConvergence:
        pr = {n: 1.0 / plain.number_of_nodes() for n in plain}
    bw = nx.betweenness_centrality(plain)
    dg = nx.degree_centrality(plain)
    cl = nx.closeness_centrality(plain)
    comp = {n: 0.35 * pr[n] + 0.30 * bw[n] + 0.20 * dg[n] + 0.15 * cl[n] for n in plain}
    top = max(comp.values())
    return {n: (v / top if top > 0 else 0.0) for n, v in comp.items()}


def demand_entropy(history: Iterable[float], bins: int = 10) -> float:
    """Normalised Shannon entropy of a utilisation history with values in [0, 1]."""
    vals = np.clip(np.asarray(list(history), dtype=float), 0.0, 1.0)
    if vals.size == 0:
        return 0.0
    hist, _ = np.histogram(vals, bins=bins, range=(0.0, 1.0))
    total = hist.sum()
    if total == 0:
        return 0.0
    p = hist[hist > 0] / total
    return float(min(1.0, max(0.0, -(p * np.log2(p)).sum() / math.log2(bins))))


def server_scores(
    servers: list,
    topology: nx.Graph,
    histories: Mapping | None = None,
    risk: Mapping | None = None,
    weights: Mapping | None = None,
    centrality: Mapping | None = None,
) -> dict:
    """Criticality score of each edge server, with its parts.

    Args:
        servers: EdgeServer objects (each has ``base_station.network_switch``).
        topology: the EdgeSimPy ``Topology`` (a ``networkx.Graph`` of network switches).
        histories: server -> list of CPU utilisation values in [0, 1].
        risk: server -> operator-declared risk tier in [0, 1].
        weights: overrides for ``alpha``, ``beta`` and ``gamma``.
        centrality: precomputed ``composite_centrality(topology)``, reused when given.

    Returns:
        server -> {"score", "centrality", "entropy", "risk"}.
    """
    w = {**DEFAULT_WEIGHTS, **(weights or {})}
    cen = centrality if centrality is not None else composite_centrality(topology)
    out = {}
    for s in servers:
        c = cen.get(s.base_station.network_switch, 0.0)
        h = demand_entropy((histories or {}).get(s, []))
        r = float((risk or {}).get(s, 0.0))
        out[s] = {
            "score": w["alpha"] * c + w["beta"] * h + w["gamma"] * r,
            "centrality": c,
            "entropy": h,
            "risk": r,
        }
    return out


def placement_objective(load, criticality, energy_norm: float, lam: float = 0.35, g: float = 0.5) -> float:
    """IEMCON objective ``(1 - lam) * (H(p)/log n - g * Phi) - lam * E``."""
    load = np.asarray(load, dtype=float)
    c = np.asarray(criticality, dtype=float)
    n = len(load)
    tot = load.sum()
    p = load / tot if tot > 0 else np.zeros_like(load)
    q = p[p > 0]
    h = float(-(q * np.log(q)).sum() / math.log(n)) if n > 1 else 0.0
    cmax = c.max() if c.size else 0.0
    phi = float((c * p).sum() / cmax) if cmax > 0 else 0.0
    return (1 - lam) * (h - g * phi) - lam * energy_norm


def switch_delays(topology: nx.Graph) -> dict:
    """All-pairs shortest-path delay between network switches (link attribute ``delay``)."""
    return dict(nx.all_pairs_dijkstra_path_length(topology, weight="delay"))
