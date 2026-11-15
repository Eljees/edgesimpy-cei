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
| `policy` | Besides the CEI policy: `LatencyAwarePlacement`, and `SLAFilteredPlacement` with `rule="balanced"` or `rule="least_central"`, which share the CEI policy's SLA filter and chain units |
| `mobility` | `central_pathway`: Pathway mobility with destinations drawn in proportion to centrality^k |
| `failures` | Correlated failures: most-central sites, a site and its neighbours, random sites. Analytic blast radius under the current placement, and dynamic server failure injection during a run |
| `evaluation` | A policy-agnostic harness that measures SLA violations, delay, power, migrations, failure snapshots and recovery the same way for every policy |
| `screening` | `screen()`: the correlation between site centrality and the number of users. When it is high, centrality only repeats demand and a structure-aware policy has little to add |
| `scenarios` | Larger scenarios built with EdgeSimPy's own dataset generator (hexagonal grid, hexagonal mesh or Barabási–Albert topology, its six server models), and `build_graph_scenario` for any geocoded network graph, such as an Internet Topology Zoo map |

## Results

Three rounds, about 26,300 simulations in all (including a superseded first pass of round 1). Every comparison is paired by scenario and given as the change with a 95% CI. "Central failure" means the most central 20% of servers fail.

**Against latency-aware (follow-the-user) placement.** Round 2 used 100 new generated scenarios per topology and 28 real operator networks from the Internet Topology Zoo:

| | Barabási–Albert, 49 sites | Hexagonal mesh, 49 sites | 28 real networks |
|---|---|---|---|
| Users hit by a central failure | −29% (−32% to −25%) | −20% (−24% to −16%) | −6% (−8% to −4%), better in 26 of 28 |
| Users hit by a random site failure | −9% | −7% | −1%, not significant |
| SLA violations | −73% | −76% | −51% |
| Mean delay | −2% | −4% | −5% |
| Power (servers stay on) | −2% | −1% | −1% |

**Against two baselines that share this package's SLA filter and chain units:**

| CEI vs | Users hit, central failure (BA / hex / real) | Users hit, random failure | Mean delay | Power |
|---|---|---|---|---|
| SLA filter + least-loaded | −13% / −13% / −2% (not significant) | about 0 | about 0 | −7% / −5% / −4% |
| SLA filter + least-central | **+125% / +109% / +15%** | +6% / +5% / −0.5% (not significant) | −4% / −5% / −2% | −4% / −3% / −2.5% |

**Governance tiers (round 3).** `CriticalityAwarePlacement(centrality_bands=k)` uses CEI's governance term as hard tiers. It splits servers by centrality into k tiers and places each chain in the least central tier that can host it within its SLA. The CEI objective chooses within the tier. Each setting was picked on development seeds and tested on seeds never used before. Against SLA filter + least-central (BA / hex / real networks):

| Tiers | Users hit, central failure | Users hit, random failure | Power | Least-central significantly better? |
|---|---|---|---|---|
| 0 (rounds 1–2) | +125% / +109% / +15% | +6% / +5% / −0.5% | −4% / −3% / −2.5% | yes |
| 3 | +11% / +9% / +2% (n.s.) | +2% / +2% / +1% (n.s.) | −1% / −2% / −2% | on the generated maps only |
| 16 | 0% / +2% (n.s.) / 0% | 0% / 0% / 0% | about 0 | no |

Against latency-aware placement, 3 tiers hit 62% (BA), 51% (hex) and 17% (real networks) fewer users in a central failure, with 61–91% fewer SLA violations.

**Which setting to use.**

- To match least-central's resilience everywhere, use as many tiers as servers. That is least-central's ordering, with CEI breaking ties.
- On real-network-like topologies, `centrality_bands=3` matches least-central and uses about 2% less power.
- The original objective (`centrality_bands=0`) has the lowest delay and power, at a clear cost in failure exposure.

**Where the advantage holds and where it fades.**

- It holds with link delays of 2–10 ms, with stateful services and on a 225-site map.
- It does not shrink when user demand follows centrality, up to ρ = 0.8. The Milan study's regime, ρ = 0.95 against demand-based k-median placement, was not reached.
- It grows with SLA slack and shrinks with load. At about 90% CPU load on the hexagonal mesh it is gone.
- If idle servers could be switched off, first-fit would draw about 13% less power, though it violates the SLA for 10–26% of users.

## Citation

If you use this package, please cite the CEI papers and EdgeSimPy:

- P. Pokharel, "Self-Tuning Governance of the Energy–Resilience Tradeoff in GPU Cluster Scheduling: A Production-Trace and Grid-Carbon Study," IEEE IEMCON 2026, Berkeley, CA. To appear in IEEE Xplore.
- P. Pokharel, "Evaluation of the CEI Framework Enterprise Cloud Governance in Multi-Tier Distributed Environments," Future Technologies Conference (FTC) 2026.
- P. S. Souza, T. Ferreto and R. N. Calheiros, "EdgeSimPy: Python-based modeling and simulation of edge computing resource management policies," Future Generation Computer Systems, 2023. doi:10.1016/j.future.2023.06.013.
- If you use the real-network scenarios: S. Knight, H. X. Nguyen, N. Falkner, R. Bowden and M. Roughan, "The Internet Topology Zoo," IEEE JSAC 29(9), 2011. The maps (CC BY 4.0) are not included; get them from github.com/mroughan/InternetTopologyZoo.

## Licence

GPL-3.0-or-later, the same licence as EdgeSimPy, which this package imports. `tests/data/sample_dataset2.json` is copied unchanged from the EdgeSimPy tutorials repository (GPL-3.0).
