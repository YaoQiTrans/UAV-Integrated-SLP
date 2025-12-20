# Optimal Layout of a UAV-Integrated Sensing Network

This repository contains the official implementation of the optimization framework proposed in the paper: **"Optimal Layout of a UAV-Integrated Sensing Network for Time-Varying Traffic Flow Observability"**.

## 📖 Abstract

Reconstructing vehicle path flows is critical for urban traffic management. This project proposes a unified optimization framework that integrates the high mobility and area-based observation capabilities of **Unmanned Aerial Vehicles (UAVs)** with traditional fixed ground sensors (**AVIs**).

Key contributions include:

  * **AGSLM (Static)**: A unified model co-optimizing ground and aerial sensors for cost minimization.
  * **D-AGSLM (Dynamic)**: A dynamic model resolving the inter-temporal coupling between permanent infrastructure and flexible UAV dispatching.
  * **HCRA Algorithm**: A Hierarchical Constraint Reduction Algorithm that exploits spatial sparsity to reduce distinguishability constraints by \>90%.

## 📂 Project Structure

The codebase is organized to mirror the methodology and experimental sections of the manuscript:

```text
.
├── data/                      # pNEUMA dataset and configuration files
├── src/                       # Source code
│   ├── algorithms/            # Implementation of Solution Methodology (Sec. 5)
│   │   ├── constraint_reduction.py  # HCRA (Geometric + Logical Sieve)
│   │   └── heuristics.py            # IFE-RG Heuristic
│   ├── models/                # Optimization Models (Sec. 4)
│   │   ├── static_solver.py         # AGSLM, GSLM, ASLM
│   │   ├── dagslm_solver.py         # D-AGSLM (Dynamic)
│   │   └── bdagslm_solver.py        # BD-AGSLM (Budget-Constrained)
│   ├── core/                  # Core logic (Trajectory, Geometry, Observability)
│   └── utils/                 # Graph utilities and Synthetic generators
├── experiments/               # Scripts to reproduce paper results (Sec. 6)
│   ├── 00_data_preparation/
│   ├── 01_constraint_reduction_performance/
│   ├── 02_greedy_algorithm_performance/
│   └── 03_managerial_insights/
│   └── 04_appendix/
└── output/                    # Logs, preprocessed data, and results
```

## 🚀 Getting Started

### Prerequisites

  * **Python 3.9+**
  * **Gurobi Optimizer**: A valid license is required to solve the MIP models.
  * Required Python packages:
    ```bash
    pip install pandas numpy scipy networkx tqdm gurobipy
    ```

### Data Preparation

The project uses the **pNEUMA** dataset (Athens, Greece).

1.  Ensure `pneuma_link.csv` and `pneuma_node.csv` are in the `data/` directory.

2.  **Unzip the trajectory data**: Extract `data/trajectory.rar` into `data/trajectory/`.

      * Structure should look like: `data/trajectory/20181029_dX_0800_0830/*.csv`

3.  **Run Preprocessing**:
    Generate the path sets, incidence matrices, and coverage parameters used by all models.

    ```bash
    python experiments/00_data_preparation/run_preprocessing.py
    ```

## 📊 Reproduction of Results

The following scripts reproduce the specific tables and figures presented in Section 6 of the paper.

### 1\. Algorithm Performance (Sec 6.2)

**Ablation Study (Table 4 & Fig 5)**
Evaluate the efficiency of the Hierarchical Constraint Reduction Algorithm (HCRA).

```bash
# Compare Mode A (Baseline), B (Geometric), C (Logical), and D (HCRA)
python experiments/01_constraint_reduction_performance/run_ablation.py
```

**Scalability Stress Test (Fig 6)**
Compare the Exact Solver (w/ HCRA) vs. Heuristic (IFE-RG) on synthetic grids and dense path sets.

```bash
# Spatial Scalability (Grid size increase)
python experiments/02_greedy_algorithm_performance/run_spatial_scalability.py

# Path Density Scalability (Top-K paths increase)
python experiments/02_greedy_algorithm_performance/run_generate_pneuma_scales.py # Step 1: Gen Data
python experiments/02_greedy_algorithm_performance/run_density_scalability.py    # Step 2: Run Benchmark
```

### 2\. Case Studies & Managerial Insights (Sec 6.3)

**Synergy Analysis (Fig 7 & Fig 8)**
Analyze the economic advantage of Air-Ground collaboration (AGSLM) vs. single-mode systems (GSLM/ASLM) under varying cost ratios.

```bash
python experiments/03_managerial_insights/run_synergy_analysis.py
```

**Value of Dynamic Deployment (Fig 9)**
Quantify the cost savings of dynamic UAV dispatching (D-AGSLM) compared to static deployment.

```bash
python experiments/03_managerial_insights/run_dynamic_value.py
```

**Budgetary Planning (Fig 10)**
Generate the Pareto frontier for observability under budget constraints (BD-AGSLM).

```bash
python experiments/03_managerial_insights/run_budget_pareto.py
```

## ⚙️ Configuration

Key parameters are defined in `src/config.py`:

  * **Economic Parameters**:
      * `COST_AVI`: 1.0 (Base unit)
      * `COST_UAV`: 7.0
      * `COST_NEST`: 10.0
  * **UAV Capabilities**:
      * `UAV_FOV`: 300m x 300m coverage area.
      * `NEST_SERVICE_RADIUS`: 500m.

## 📄 License

This project is licensed under the MIT License - see the LICENSE file for details.