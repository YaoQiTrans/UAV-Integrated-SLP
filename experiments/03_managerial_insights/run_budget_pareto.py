# Section 6.3.3
import os
import sys
import pickle
import pandas as pd
import argparse
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)
from src.config import Config
from src.models.bdagslm_solver import BDAGSLMSolver

def load_preprocessed_data(cfg):
    data_path = os.path.join(cfg.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"Data bundle not found: {data_path}\n"
            "Please run 'experiments/00_data_preparation/run_preprocessing.py' first!"
        )
    print(f"Loading data from: {data_path}")
    with open(data_path, 'rb') as f:
        bundle = pickle.load(f)
    print("Data loaded successfully.")
    return bundle

def run_budget_experiment():
    parser = argparse.ArgumentParser(description="Run Budget Pareto Frontier Analysis")
    parser.add_argument(
        '--budgets', 
        nargs='+', 
        type=int, 
        default=[80, 90],  # note: High budgets solve faster due to looser constraints. For full test, let default=[10, 20, 30, 40, 50, 60, 70, 80, 90]
        help='List of budget levels to test'
    )
    args, unknown = parser.parse_known_args()
    
    cfg = Config()
    cfg.COST_AVI = 1.0
    cfg.COST_UAV = 5.0 # considering the extra cost of nest, decrease COST_UAV from 7.0 to 5.0, to make a relative equal test
    cfg.COST_NEST = 10.0

    print("\n Starting Budgetary Planning Analysis...")
    print(f" Cost Settings: AVI={cfg.COST_AVI}, UAV={cfg.COST_UAV}, Dock={cfg.COST_NEST}")

    data = load_preprocessed_data(cfg)
    budgets = sorted(args.budgets)
    results = []
    print(f"Target Budgets: {budgets}")

    solver = BDAGSLMSolver(data, cfg)
    for b in tqdm(budgets, desc="Computing Pareto Frontier"):
        res = solver.solve(budget=b)
        breakdown = res.get('cost_breakdown', {})
        record = {
            "Budget Limit": b,
            "Actual Cost": res.get('budget_used', 0),
            "Total Benefit": res.get('total_benefit', 0),
            "Observed Count": res.get('observed_paths_count', 0),
            "AVI Count": breakdown.get('avi_count', 0),
            "UAV Fleet": breakdown.get('fleet_size', 0),
            "Dock Count": breakdown.get('dock_count', 0),
            "Solve Time": res['solve_time'],
            "Status": res['status']
        }
        results.append(record)
        
        if res['status'] == 2: # Optimal
            tqdm.write(f"   [Budget={b}] Benefit: {record['Total Benefit']:.0f} | "
                       f"Mix: {record['AVI Count']} AVI + {record['UAV Fleet']} UAV + {record['Dock Count']} Dock")

    df_res = pd.DataFrame(results)
    output_dir = os.path.join(cfg.RESULTS_DIR, "managerial_insights")
    os.makedirs(output_dir, exist_ok=True)
    suffix = "_partial" if len(budgets) < 9 else ""
    csv_path = os.path.join(output_dir, f"budget_pareto_results{suffix}.csv")
    df_res.to_csv(csv_path, index=False)
    
    print(f"\n Results saved to:\n   {csv_path}")
    print("\n=== Investment Strategy Insights ===")
    print(df_res[['Budget Limit', 'Total Benefit', 'AVI Count', 'UAV Fleet', 'Dock Count']].to_string(index=False))

if __name__ == "__main__":
    run_budget_experiment()