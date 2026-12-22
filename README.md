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

After installing the project, run `python examples/tutorial.py` from the
repository root for a smaller, offline version. It reads the bundled test
scenario, builds a small map, screens it, compares the same seven policies,
and prints a breakdown of the top CEI server scores. The short run is a
smoke test, not a reproduction of the benchmark results.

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

`examples/failure_aware_tutorial_maps.py` compares least-central, closest-server and first-fit placement on ten generated 49-site maps under central, neighbourhood and single-site failures, with 25/45 ms and 15/25 ms delay SLAs.

## Results

Three rounds, about 26,300 simulations in all (including a superseded first pass of round 1). Every comparison is paired by scenario and given as the change with a 95% CI. "Central failure" means the most central 20% of servers fail.

### Against latency-aware placement

Latency-aware placement puts each application on the lowest-delay server and follows the user. Round 2 used 100 new generated scenarios per topology and 28 real operator networks from the Internet Topology Zoo:

| | Barabási–Albert, 49 sites | Hexagonal mesh, 49 sites | 28 real networks |
|---|---|---|---|
| Users hit by a central failure | −29% (−32% to −25%) | −20% (−24% to −16%) | −6% (−8% to −4%), better in 26 of 28 |
| Users hit by a random site failure | −9% | −7% | −1%, not significant |
| SLA violations | −73% | −76% | −51% |
| Mean delay | −2% | −4% | −5% |
| Power, servers on | −2% | −1% | −1% |
| Power, idle servers off | −1%, not significant | −1%, not significant | **+3%** |
| Migrations | −75% | **+28%** | **+100%** |

### Against SLA filter + least-central

This rule matches or beats every CEI variant on failure reach. It places each application on the least central server that meets its SLA, using this package's SLA filter and chain units. Change for CEI (BA / hex / real networks; n.s. = not significant):

| CEI variant | Users hit, central failure | Users hit, random failure | SLA violations | Mean delay | Power, servers on | Power, idle off |
|---|---|---|---|---|---|---|
| Untiered (default) | +125% / +109% / +15% | +6% / +5% / −0.5% n.s. | +166% / +8% n.s. / +23% | −4% / −5% / −2% | −4% / −3% / −2.5% | +10% / +1% / +2% |
| `centrality_bands=3` | +11% / +9% / +2% n.s. | +2% / +2% / +1% n.s. | −9% n.s. / +33% / +6% n.s. | about 0 | −1% / −2% / −2% | about 0 / about 0 / −1% |
| `centrality_bands=8` | +3% n.s. / +7% / +2% | about 0 | n.s. | about 0 | −0.4% / −0.7% / −0.8% | about 0 / −1% / −1% |
| `centrality_bands=16` | 0% / +2% n.s. / 0% | about 0 | n.s. | about 0 | about 0 | about 0 |

The same holds outside the main scenarios: with 2–10 ms links untiered CEI hits 87% (BA) and 63% (hex) more users in a central failure than least-central, and 50% more at 225 sites.

### Governance tiers (round 3)

`centrality_bands=k` uses CEI's governance term as hard tiers. Each chain goes to the least central of k centrality tiers that can host it within its SLA, and the CEI objective chooses within the tier.

- 3 tiers was chosen on development seeds and tested once on fresh seeds. It came within the 5% non-inferiority margin of least-central on the real networks (about 2% worse), but not on the generated maps. It uses less power, and its delay is no lower.
- 8 and 16 tiers were added after that test, on another set of fresh seeds. 16 tiers had no development run. Their pre-registered non-inferiority tests were not met.
- 16 tiers reproduces least-central's ordering (identical central-failure results in 97 of 100 BA scenarios, and 37 of 100 on the hexagonal mesh, where equally central servers break ties differently), so it is a sanity check, not a method.

### Which policy to use

- For the lowest failure exposure, use `SLAFilteredPlacement(rule="least_central")`.
- `CriticalityAwarePlacement(centrality_bands=3)` is about 2% worse than that on real-network-like topologies and 9–11% worse on the generated maps, for 1–2% less power with servers on.
- The untiered objective has the lowest delay and up to 4% less power than least-central, at a much higher failure exposure (still well below latency-aware placement).
- In the round-1 sweep, λ = 0.9 was at least as good as the default λ = 0.35 everywhere, and significantly better on random-failure reach (by 6–9%) and power (by 5–8%). It has not been tested on fresh seeds.

### Where the advantage over latency-aware placement holds

- It holds with link delays of 2–10 ms, with stateful services and on a 225-site map. Against least-central it does not hold in any of these.
- It does not shrink when user demand follows centrality, up to ρ = 0.8. The Milan study's regime, ρ = 0.95 against demand-based k-median placement, was not reached.
- It grows with SLA slack and shrinks with load. At about 90% CPU load on the hexagonal mesh it is gone.
- If idle servers could be switched off, first-fit would draw about 13% less power than CEI on the generated maps and 9% less on the real networks, but 10–27% of its user-application steps miss the SLA.

## Citation

If you use this package, please cite the CEI papers and EdgeSimPy:

- P. Pokharel, "Self-Tuning Governance of the Energy–Resilience Tradeoff in GPU Cluster Scheduling: A Production-Trace and Grid-Carbon Study," IEEE IEMCON 2026, Berkeley, CA. To appear in IEEE Xplore.
- P. Pokharel, "Evaluation of the CEI Framework Enterprise Cloud Governance in Multi-Tier Distributed Environments," Future Technologies Conference (FTC) 2026.
- P. S. Souza, T. Ferreto and R. N. Calheiros, "EdgeSimPy: Python-based modeling and simulation of edge computing resource management policies," Future Generation Computer Systems, 2023. doi:10.1016/j.future.2023.06.013.
- If you use the real-network scenarios: S. Knight, H. X. Nguyen, N. Falkner, R. Bowden and M. Roughan, "The Internet Topology Zoo," IEEE JSAC 29(9), 2011. The maps (CC BY 4.0) are not included; get them from github.com/mroughan/InternetTopologyZoo.

## Contributing

Contributions are welcome: bug reports, results from your own system, and pull requests. See [CONTRIBUTING.md](CONTRIBUTING.md) and the issues labelled [`good first issue`](https://github.com/prawalpokharel/edgesimpy-cei/labels/good%20first%20issue). I review pull requests within a few days.

## Licence

GPL-3.0-or-later, the same licence as EdgeSimPy, which this package imports. `tests/data/sample_dataset2.json` is copied unchanged from the EdgeSimPy tutorials repository (GPL-3.0).
