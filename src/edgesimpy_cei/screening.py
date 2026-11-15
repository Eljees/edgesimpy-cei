"""A screening check for when structure-aware placement is worth trying.

A metro mobile-edge study on the Telecom Italia Milan open data found node
centrality almost collinear with demand (r = 0.95). In that regime a placement
that weighs centrality cannot beat one that follows demand, because the two
signals carry the same information. ``screen`` measures that correlation on an
EdgeSimPy scenario before any policy is run.
"""

from __future__ import annotations

import numpy as np
from scipy.stats import spearmanr

from .scoring import composite_centrality


def spearman(x, y) -> float:
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if len(x) < 3 or np.all(x == x[0]) or np.all(y == y[0]):
        return float("nan")
    return float(spearmanr(x, y).statistic)


def screen(topology, base_stations, collinear_at: float = 0.8) -> dict:
    """Correlation between base-station centrality and the number of users attached.

    Args:
        topology: the EdgeSimPy topology.
        base_stations: BaseStation objects (each has ``network_switch`` and ``users``).
        collinear_at: |rho| at or above which centrality is treated as a proxy for demand.

    Returns:
        {"rho": Spearman rho, "collinear": bool, "advice": str}
    """
    cen = composite_centrality(topology)
    rho = spearman([cen[b.network_switch] for b in base_stations], [len(b.users) for b in base_stations])
    collinear = rho == rho and abs(rho) >= collinear_at
    advice = (
        "centrality tracks demand here, so a demand-following policy should do as well"
        if collinear
        else "centrality and demand separate here, so a structure-aware policy has room to differ"
    )
    return {"rho": rho, "collinear": bool(collinear), "advice": advice}
