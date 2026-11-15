"""Criticality-aware service placement for EdgeSimPy.

Implements the Centrality-Entropy Index (CEI) of Pokharel (FTC 2026, IEMCON 2026)
as an EdgeSimPy resource management policy, together with the tutorial
baselines, correlated failure injection and a policy-agnostic measurement harness.
"""

from .policy import CriticalityAwarePlacement, LatencyAwarePlacement
from .scoring import composite_centrality, demand_entropy, placement_objective, server_scores
from .screening import screen

__all__ = [
    "CriticalityAwarePlacement",
    "LatencyAwarePlacement",
    "composite_centrality",
    "demand_entropy",
    "placement_objective",
    "server_scores",
    "screen",
]
__version__ = "0.1.0"
