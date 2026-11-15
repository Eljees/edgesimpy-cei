# edgesimpy-cei

Criticality-aware service placement for [EdgeSimPy](https://github.com/EdgeSimPy/EdgeSimPy),
the Python edge computing simulator of Souza, Ferreto and Calheiros (FGCS 2023).

The policy scores every edge server with the Centrality-Entropy Index (CEI) and places
applications where they meet their delay SLA while keeping load spread out and off the
servers whose loss would hurt most. It plugs into EdgeSimPy as an ordinary
`resource_management_algorithm`, so no EdgeSimPy code changes.

## Install

```bash
pip install "git+https://github.com/EdgeSimPy/EdgeSimPy.git@76eb5ea"
pip install -e .
```

Tested with Python 3.12, EdgeSimPy at commit `76eb5ea` (10 Jun 2025), Mesa 1.2.1 and NetworkX 3.4.2.

## Use

```python
from edge_sim_py import Simulator
from edgesimpy_cei import CriticalityAwarePlacement

policy = CriticalityAwarePlacement(lam=0.35, g=0.5)
sim = Simulator(
    tick_duration=1,
    tick_unit="seconds",
    stopping_criterion=lambda model: model.schedule.steps == 600,
    resource_management_algorithm=policy,
)
sim.initialize(input_file="https://raw.githubusercontent.com/EdgeSimPy/edgesimpy-tutorials/master/datasets/sample_dataset2.json")
sim.run_model()
print(policy.scores())  # latest score of every server and its parts
```

`notebooks/tutorial.ipynb` walks through a full comparison on a generated 49-site scenario.

## How it works

**Server score.** For server *i*, `score_i = α·C_i + β·H_i + γ·R_i`:

- *C_i* is the composite centrality of the network switch the server hangs off (0.35 PageRank, 0.30 betweenness, 0.20 degree, 0.15 closeness, divided by the largest value). It is computed on EdgeSimPy's `Topology`, which is a `networkx.Graph`.
- *H_i* is the Shannon entropy of the server's CPU utilisation over the last 60 steps.
- *R_i* is an optional operator-declared risk tier (`risk={server: value}`).

The default weights are α = 0.40, β = 0.35 and γ = 0.25.

**Host choice.** Among the servers that keep the application within its delay SLA, the policy maximises the CEI placement objective

`J = (1 − λ)·(H(p)/log n − g·Φ) − λ·E`

where *p* is each server's share of utilisation, *Φ* is the score-weighted load share and *E* is cluster power divided by maximum power, from each server's own EdgeSimPy power model. λ = 0.35 and g = 0.5 are the defaults from the IEMCON 2026 study. When no server meets the SLA, the lowest-delay server is used.

**Chains move as units.** An EdgeSimPy application is up only when every service in its chain is up, so a chain split over three servers is exposed to three failures. The head of a chain is placed by the objective together with the rest of the chain, and each later service stays with the previous one when that host can take it within the SLA. Applications are spread across servers. The services of one application are not.

**Migration.** When an application misses its SLA (for example because its user moved) and every service in it has been still for 10 steps, the chain is re-planned and the services whose host changes are migrated, if the new plan lowers the delay. `LatencyAwarePlacement` uses the same loop and picks the lowest-delay host, so the two policies differ only in where they place.

## What else is in the package

| Module | Contents |
|---|---|
| `baselines` | First-fit (the placement tutorial), best-fit (the dataset generator's rule), worst-fit with migration (the migration tutorial) |
| `failures` | Correlated failures: most-central sites, a site and its neighbours, random sites. Analytic blast radius under the current placement, and dynamic server failure injection during a run |
| `evaluation` | A policy-agnostic harness that measures SLA violations, delay, power, migrations, failure snapshots and recovery the same way for every policy |
| `screening` | `screen()`: the correlation between site centrality and the number of users. When it is high, centrality only repeats demand and a structure-aware policy has little to add |
| `scenarios` | Larger scenarios built with EdgeSimPy's own dataset generator (hexagonal grid, hexagonal mesh or Barabási–Albert topology, its six server models) |

## Results

The experiments use 20 generated scenarios per topology: 49 sites, 16 servers, 24 users and 53 services at 60% CPU load. Each run is 1,200 one-second steps, and the most central 20% of servers fail at step 900. Comparisons are paired by seed and give the mean with a 95% confidence interval. Against the latency-aware (follow-the-user) policy:

| | Barabási–Albert topology | Hexagonal mesh |
|---|---|---|
| Users hit by a failure of the most central sites | −26% (−33% to −17%) | −11% (−20% to 0%), not significant (p = 0.08) |
| Services lost in that failure | −35% (−42% to −28%) | −20% (−25% to −14%) |
| Users hit by a random site failure | −8% (−11% to −4%) | −7% (−11% to −2%) |
| SLA violations, normal operation | 0.04% vs 0.44% | 1.7% vs 5.4% |
| Mean delay | no difference | no difference |
| Power (servers stay on, EdgeSimPy default) | −2.1% | no difference |
| Outage after a central failure (user-steps) | −56% | +27%, not significant |

Where it loses: first-fit and best-fit pack services onto fewer servers. If idle servers could be switched off, this policy would draw 14–15% more power than first-fit, though first-fit violates the SLA for 10–25% of users. Without chain affinity the objective does worse than the latency-aware policy on random failures. Raising `g` lowers the central-failure blast radius further (BA: 0.29 at g = 0 to 0.20 at g = 2) at a 2–3% power cost.

## Citation

If you use this package, please cite the CEI papers and EdgeSimPy:

- P. Pokharel, "Self-Tuning Governance of the Energy–Resilience Tradeoff in GPU Cluster Scheduling: A Production-Trace and Grid-Carbon Study," IEEE IEMCON 2026, Berkeley, CA. To appear in IEEE Xplore.
- P. Pokharel, "Evaluation of the CEI Framework Enterprise Cloud Governance in Multi-Tier Distributed Environments," Future Technologies Conference (FTC) 2026.
- P. S. Souza, T. Ferreto and R. N. Calheiros, "EdgeSimPy: Python-based modeling and simulation of edge computing resource management policies," Future Generation Computer Systems, 2023. doi:10.1016/j.future.2023.06.013.

## Licence

GPL-3.0-or-later, the same licence as EdgeSimPy, which this package imports. `tests/data/sample_dataset2.json` is copied unchanged from the EdgeSimPy tutorials repository (GPL-3.0).
