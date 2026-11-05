# UAV_Integrated_SLP

Experiment code for **Optimal layout of a UAV-integrated sensing network for
time-varying path flow observability**.

The project implements static AGSLM, multi-period MP-AGSLM, budget-constrained
planning, and the Hierarchical Constraint Reduction Algorithm (HCRA).

## Layout

```text
src/                             Models, HCRA, geometry and data loaders
experiments/data_preparation/    pNEUMA, period scenarios and benchmark inputs
experiments/computational/       HCRA ablation, path counts and path structures
experiments/case_studies/        Static, multi-period and existing-AVI layouts
experiments/observability/       Identifiability and observation sensitivity
experiments/network_benchmarks/  Castillo-type and Berlin comparisons
experiments/common/              Shared experiment utilities
data/                            Compact network inputs
output/                          Generated data and numerical results
```

## Environment

Python 3.10 or newer and a working Gurobi installation/license are required.

```powershell
python -m pip install -r requirements.txt
$env:PYTHONHASHSEED='0'
```

Run all commands from the project root. Experiment parameters are defined in
the corresponding scripts.

## Data preparation

The pNEUMA dataset is available from the
[official pNEUMA website](https://open-traffic.epfl.ch/).

The compact pNEUMA network is included as `data/pneuma_node.csv` and
`data/pneuma_link.csv`. The prepared per-vehicle trajectory CSVs belong in:

```text
data/trajectory/20181029_dX_0800_0830/
data/trajectory/20181029_dX_0830_0900/
data/trajectory/20181029_dX_0900_0930/
```

The scripts require map-matched per-vehicle CSVs. Prepare the pNEUMA trajectories
in this format and place them in the session folders above. The path-structure
experiment reads these records from `data/trajectory.rar`.

```powershell
python experiments/data_preparation/prepare_pneuma.py
python experiments/data_preparation/prepare_period_scenarios.py
```

The second command prepares the 15 equal-path-count scenarios used for the
multi-period experiments.

TNTP data included in this project:

| Network | Experiment | Files used |
| --- | --- | --- |
| SiouxFalls | Castillo-type benchmark | net, trips |
| Chicago-Sketch | Castillo-type benchmark | net, trips |
| Terrassa-Asymmetric | Castillo-type benchmark | net, trips |
| Berlin-Mitte-Prenzlauerberg-Friedrichshain-Center | Multi-period comparison | net, trips, node coordinates |

Network data sources are documented alongside each dataset.

## Numerical experiments

| Experiment | Entry point under `experiments/` |
| --- | --- |
| HCRA ablation and path-count results | `computational/run_hcra_benchmarks.py` |
| Length-matched path structures | `computational/run_path_structure.py` |
| Static layout and cost/FOV sensitivity | `case_studies/run_static.py` |
| Multi-period, budget and infrastructure sensitivity | `case_studies/run_multi_period.py` |
| Existing AVI: baseline, random and traffic-volume layouts | `case_studies/run_existing_avi_baseline.py`, `run_existing_avi_random.py`, `run_existing_avi_traffic.py` |
| Local versus cross-domain identifiability | `observability/run_identifiability.py` |
| Missing associations and identity swaps | `observability/run_association_sensitivity.py` |
| Unavailable UAV link information | `observability/run_information_loss.py` |
| Path omission | `observability/run_path_holdout.py` |
| Castillo-type network benchmarks | `network_benchmarks/run_castillo_hcra.py` |
| Berlin multi-period comparison | `network_benchmarks/run_berlin.py` |

Run the main computational and case-study experiments:

```powershell
python experiments/computational/run_hcra_benchmarks.py
python experiments/case_studies/run_static.py
python experiments/case_studies/run_multi_period.py
```

The identifiability, association-sensitivity and information-loss experiments
use the saved static layout. Run identifiability before association sensitivity:

```powershell
python experiments/observability/run_identifiability.py
python experiments/observability/run_association_sensitivity.py --repeats 100
python experiments/observability/run_information_loss.py
python experiments/observability/run_path_holdout.py
```

For existing AVI, run the baseline layouts before the random layouts. The
traffic-volume layouts use the path pool prepared by the path-structure command:

```powershell
python experiments/computational/run_path_structure.py --prepare-only
python experiments/case_studies/run_existing_avi_baseline.py
python experiments/case_studies/run_existing_avi_random.py
python experiments/case_studies/run_existing_avi_traffic.py
```

Prepare and run the additional network experiments:

```powershell
python experiments/data_preparation/prepare_berlin_paths.py
python experiments/network_benchmarks/run_berlin.py
python experiments/data_preparation/prepare_tntp_paths.py
python experiments/network_benchmarks/run_castillo_hcra.py
```

For Castillo-type benchmarks, `--network all` selects pNEUMA plus SiouxFalls,
Chicago-Sketch and Terrassa in the solver script. `--network` and `--sizes`
select individual benchmarks. Berlin uses its own preparation and run commands.
The default Castillo command runs all 32 network/path-count instances used in
the paper. TNTP preparation uses five paths per OD pair for SiouxFalls and
three for Chicago-Sketch and Terrassa; `--max-paths-per-od` overrides this setting.

Results are saved under `output/` as case records and CSV/JSON tables.
Time-limited budget runs report the feasible solution, objective bound and gap.

Useful command-line options:

- `computational/run_hcra_benchmarks.py --export-only` exports existing cases.
- `case_studies/run_multi_period.py --family export` exports current case tables.
- `computational/run_path_structure.py --prepare-only` builds its path pool and instances.
- `observability/run_association_sensitivity.py --repeats N` sets repetitions.
- The Berlin commands accept `--output-dir`; the runner also accepts `--case` and `--export-only`.

