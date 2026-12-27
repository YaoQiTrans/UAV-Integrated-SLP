# Optimal layout of a UAV-integrated sensing network for time-varying path flow observability

**[Yao Qi](https://github.com/YaoQiTrans)**, **Qi Cao** and **Gang Ren**

[Related research](#related-research) · [Data sources](#data-sources) · [Run the Berlin case](#run-the-berlin-case) · [Reproduce the experiments](#reproduce-the-experiments)

We model each unmanned aerial vehicle (UAV) as an **area-based sensor**. During each observation period, the UAV hovers at a fixed location and continuously tracks vehicles on the road links within its field of view.

![A hovering UAV observes a local road network. The model represents the visible part of each vehicle trajectory as a sequence of road links.](assets/area-sensing.svg)

[Barmpounakis and Geroliminis (2020)](https://doi.org/10.1016/j.trc.2019.11.023) used this operating mode in the pNEUMA field experiment. Ten UAVs hovered simultaneously over different parts of central Athens, recording video from which the researchers reconstructed nearly half a million vehicle trajectories.

## Point-based AVI and area-based UAV observations

Fixed **automatic vehicle identification (AVI) sensors** record vehicle passages at individual points. We match vehicle IDs across these points to infer paths. A **hovering UAV** observes a continuous local trajectory, which we represent as an ordered sequence of road links.

![Comparison of fixed AVI sensors and a hovering UAV, showing their layouts, recorded data and use in path flow reconstruction.](assets/avi-and-uav.svg)

For full path flow observability, every candidate path must produce a unique, nonempty observation pattern. We jointly optimize sensor and dock locations, fleet size and UAV assignments to meet this requirement in every period at minimum cost.

## Multi-period UAV deployment on the pNEUMA network in Athens

For this scenario, we select 200 paths per period from the pNEUMA data. The optimal plan keeps three AVI sensors and four docks fixed while redeploying 12 UAVs across 29 distinct hovering locations over three periods.

![Optimal UAV deployment in Athens over three periods. AVI sensors and docks remain fixed while UAV hovering locations and dock assignments vary.](assets/athens-deployment.svg)

## Structure-based presolve for path distinguishability constraints

Our **Hierarchical Constraint Reduction Algorithm (HCRA)** is a presolve procedure tailored to full path flow observability. It removes redundant constraints in two stages before we pass the model to Gurobi.

1. **Physical overlap reduction.** HCRA skips path pairs that share no directed link because the coverage constraints already guarantee their distinguishability.
2. **Set inclusion dominance.** If every sensing option that distinguishes one path pair also distinguishes another, the first constraint implies the second. HCRA can omit the second constraint.

In the three-period pNEUMA benchmark with 1,000 paths per period, HCRA reduces the number of path-pair constraints from **1,498,500 to 673** without changing the feasible set or the optimal cost.

[Constraint reduction](src/algorithms/constraint_reduction.py) · [Static model](src/models/static_solver.py) · [Multi-period model](src/models/mp_agslm_solver.py)

## Related research

Building on [Castillo et al. (2008)](https://doi.org/10.1016/j.trb.2007.09.004) and [Gentili & Mirchandani (2012)](https://doi.org/10.1016/j.trc.2012.01.004), we extend the **network sensor location problem (NSLP)** for path flow observability to coordinated air–ground sensing.

We observe that the classical AVI-based NSLP for a fixed set of paths reduces to the **test cover problem (TCP)**, a fundamental problem in combinatorial optimization. Also known as the *test collection problem*, TCP asks for the fewest binary *tests* that distinguish every pair of *items* ([de Bontridder et al., 2003](https://doi.org/10.1007/s10107-003-0414-6)).

Each path is an item. An AVI test records whether a path traverses a given link, while a UAV test returns the ordered sequence of links in view. To handle both binary and multivalued tests, HCRA adapts the two-stage filtering strategy we developed for [sparse test collections](https://github.com/YaoQiTrans/NA-TCP) in [*Computers & Operations Research* (2026)](https://doi.org/10.1016/j.cor.2026.107707).

For burst identification in water networks, we represent burst locations (*items*) as rows of a pressure response matrix and sensors (*tests*) as columns.

- **[Stochastic TCP](https://github.com/YaoQiTrans/WDN-Stochastic-TCP)** models uncertainty in *item signatures*. Changes in water demand can alter the pressure readings in a given row.
- **[Reliable TCP](https://github.com/YaoQiTrans/WDN-Reliable-TCP)** models uncertainty in *test availability*. A sensor failure removes an entire column, potentially making two rows indistinguishable.

## Data sources

- **[pNEUMA](https://open-traffic.epfl.ch/)** provides vehicle trajectories for Athens. We use three consecutive half-hour sessions from 08:00 to 09:30 on 29 October 2018, one per model period.
- The **[TNTP repository](https://github.com/bstabler/TransportationNetworks)** provides road networks and origin–destination demand for Berlin-MPF, Sioux Falls, Chicago-Sketch and Terrassa-Asymmetric. All four [benchmark datasets](data/TransportationNetworks/) are included in this repository.

## Run the Berlin case

Use Python 3.10+ and a Gurobi license that supports the model size. Run these commands in PowerShell from the repository root.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONHASHSEED = '0'
python experiments/network_benchmarks/run_berlin.py --case k1000_hcra
```

## Reproduce the experiments

Run the commands in each group in order, using the same PowerShell session. All Athens experiments require the pNEUMA inputs. Results go to `output/`.

<details>
<summary><strong>Athens · Prepare the pNEUMA inputs</strong></summary>

Map-match the [pNEUMA trajectories](https://open-traffic.epfl.ch/) to the network in `data/pneuma_node.csv` and `data/pneuma_link.csv`. Save one CSV per vehicle in the corresponding folder below. List links in travel order using endpoint pairs in the `matchlink` column, e.g. `(77, 250714051)`.

```text
data/trajectory/20181029_dX_0800_0830/
data/trajectory/20181029_dX_0830_0900/
data/trajectory/20181029_dX_0900_0930/
```

```powershell
python experiments/data_preparation/prepare_pneuma.py
python experiments/data_preparation/prepare_period_scenarios.py
```

</details>

<details>
<summary><strong>Athens · UAV deployment and constraint reduction</strong></summary>

```powershell
python experiments/case_studies/run_multi_period.py --key balanced_k200_d50_mp
python experiments/computational/run_hcra_benchmarks.py --case 1000 full_hcra
```

Run either script without arguments for its full set of experiments.

</details>

<details>
<summary><strong>Athens · Static layout and path identification</strong></summary>

```powershell
python experiments/case_studies/run_static.py
python experiments/observability/run_identifiability.py
python experiments/observability/run_association_sensitivity.py
python experiments/observability/run_information_loss.py
python experiments/observability/run_path_holdout.py
```

</details>

<details>
<summary><strong>Athens · Existing AVI sensors and path structure</strong></summary>

```powershell
python experiments/case_studies/run_existing_avi_baseline.py
python experiments/case_studies/run_existing_avi_random.py
```

For path structure and traffic-based layouts, archive the `trajectory/` folder with its three session folders as `data/trajectory.rar`.

```powershell
python experiments/computational/run_path_structure.py
python experiments/case_studies/run_existing_avi_traffic.py
```

Add `--prepare-only` to `run_path_structure.py` to build the path pool without solving the path-structure cases.

</details>

<details>
<summary><strong>Network benchmarks · Berlin and Castillo-type comparisons</strong></summary>

Run all Berlin configurations using the included data.

```powershell
python experiments/network_benchmarks/run_berlin.py
```

For the Castillo-type benchmarks, prepare the pNEUMA inputs first.

```powershell
python experiments/data_preparation/prepare_tntp_paths.py
python experiments/network_benchmarks/run_castillo_hcra.py
```

</details>

[MIT license](LICENSE)
