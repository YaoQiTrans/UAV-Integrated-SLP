# Section 6.2.2 Path Density Test
import os
import sys
import pickle
import time
import pandas as pd
import argparse
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.algorithms.constraint_reduction import ConstraintReducer
from src.algorithms.heuristics import IterativeFleetExpansionSolver
from src.models.dagslm_solver import DAGSLMSolver

def load_data_for_scale(k, cfg):
    filename = f"preprocessed_data_k{k}.pkl"
    path = os.path.join(cfg.PREPROCESSED_DIR, "scales", filename)
    if not os.path.exists(path):
        return None
    with open(path, 'rb') as f:
        bundle = pickle.load(f)
    return bundle

def run_benchmark():
    parser = argparse.ArgumentParser(description="Run Heuristic vs Exact Benchmark")
    parser.add_argument('--scales', nargs='+', type=int, 
                        default=[50, 100, 200, 300, 500, 1000, 2500],
                        help='Scales (Top-K) to test')
    args, _ = parser.parse_known_args()
    cfg = Config()
    cfg.COST_AVI = 1.0
    cfg.COST_UAV = 7.0 
    results = []
    print("\n Starting Greedy Algorithm Benchmark")
    print(f"   Scales to test: {args.scales}")
    print(f"   Time Limit for Gurobi: {cfg.TIME_LIMIT}s")
    
    for k in args.scales:
        print(f"\n" + "="*40)
        print(f"Testing Scale K={k}")
        print("="*40)
        
        bundle = load_data_for_scale(k, cfg)
        if not bundle:
            print(f"Data for K={k} not found. Skipping. (Run run_generate_scales.py first)")
            continue
            
        inc_by_period = bundle['dynamic_params']['inc_matrix_by_period']
        L_j = bundle['L_j']
        candidate_ids = bundle['subnetwork_data']['df_candidate_nodes_sub']['node_id'].tolist()
        periods = list(inc_by_period.keys())
        num_total_paths = sum(inc_by_period[p].shape[0] for p in periods)
        print(f"[Data Info] Scale K={k} | Total Actual Paths: {num_total_paths}")
        
        # Round 1: Heuristic Algorithm
        print(f"[Heuristic] Running...")
        t_heur_start = time.time()
        constraints_by_period = {}
        total_constraints_count = 0
        
        for p_name in periods:
            inc_mat = inc_by_period[p_name]
            reducer = ConstraintReducer(inc_mat, L_j, candidate_ids)
            constraints = reducer.run(logical_reduction=True)
            constraints_by_period[p_name] = constraints
            total_constraints_count += len(constraints)
            
        heuristic_solver = IterativeFleetExpansionSolver(constraints_by_period, cfg)
        heur_res = heuristic_solver.solve()
        
        t_heur_end = time.time()
        heur_time = t_heur_end - t_heur_start
        
        if heur_res:
            print(f"Found Solution: Cost={heur_res['total_cost']:.2f}, Time={heur_time:.2f}s")
            results.append({
                "Scale": k,
                "Total_Paths": num_total_paths,
                "Method": "Greedy Heuristic",
                "Cost": heur_res['total_cost'],
                "Time": heur_time,
                "Fleet": heur_res['fleet_size'],
                "AVI": len(heur_res['avi_solution']),
                "Constraints": total_constraints_count,
                "Gap": None
            })
            heur_cost = heur_res['total_cost']
        else:
            print("Failed to find solution.")
            heur_cost = None

        # Round 2: Exact Solver (MIP)
        print(f"[Exact MIP] Running (TimeLimit={cfg.TIME_LIMIT}s)...")
        mip_solver = DAGSLMSolver(bundle, cfg)
        mip_res = mip_solver.solve(warm_start=False)
        results.append({
            "Scale": k,
            "Total_Paths": num_total_paths,
            "Method": "Exact MIP",
            "Cost": mip_res['obj_val'],
            "Time": mip_res['solve_time'],
            "Fleet": mip_res['fleet_size'],
            "AVI": len(mip_res['avi_deployment']),
            "Constraints": total_constraints_count,
            "Gap": 0.0
        })
        exact_cost = mip_res['obj_val']
        
        # Comparison & Gap Calculation
        if heur_cost and exact_cost > 0 and exact_cost != float('inf'):
            gap = (heur_cost - exact_cost) / exact_cost * 100
            print(f"\n Comparison (K={k}):")
            print(f"   Heuristic Cost: {heur_cost:.2f}")
            print(f"   Exact Cost:     {exact_cost:.2f}")
            print(f"   Optimality Gap: {gap:.2f}%")
            results[-2]['Gap'] = gap
        else:
            print("\n Comparison skipped (Exact solver timed out or no solution).")
    df_res = pd.DataFrame(results)
    output_path = os.path.join(cfg.RESULTS_DIR, "algorithm_benchmark_results.csv")
    df_res.to_csv(output_path, index=False)
    print(f"\n Benchmark complete. Results saved to:\n   {output_path}")
    print("\n=== Summary Table ===")
    print(df_res[['Scale', 'Method', 'Cost', 'Time', 'Gap']].to_string(index=False))

if __name__ == "__main__":
    run_benchmark()