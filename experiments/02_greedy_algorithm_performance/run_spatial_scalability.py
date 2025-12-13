# Section 6.2.2 Spatial Scale Test
import os
import sys
import time
import pandas as pd
import argparse
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.utils.synthetic_generator import SyntheticGenerator
from src.algorithms.constraint_reduction import ConstraintReducer
from src.algorithms.heuristics import IterativeFleetExpansionSolver
from src.models.dagslm_solver import DAGSLMSolver

def run_scalability_experiment():
    parser = argparse.ArgumentParser(description="Spatial Scalability Stress Test")
    parser.add_argument('--grids', nargs='+', type=int, default=[5, 10, 15, 20, 25, 30, 35, 40],
                        help='Grid side lengths to test (e.g. 10 20 30 40)')
    parser.add_argument('--exact_limit', type=int, default=20, 
                        help='Max grid side length to run exact solver (Gurobi).')
    parser.add_argument('--batch_size', type=int, default=50000, 
                        help='Batch size for constraint reduction. Lower (e.g. 20000) for less RAM usage.')
    args, _ = parser.parse_known_args()

    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV = 1.0, 7.0
    cfg.TIME_LIMIT = 3600 
    results = []
    print("\n Starting Spatial Scalability Stress Test (Stable Mode)")
    print(f"   Grid Sizes: {args.grids}")
    print(f"   Exact Solver Limit: Grid <= {args.exact_limit}x{args.exact_limit}")
    print(f"   Batch Size: {args.batch_size}")
    
    generator = SyntheticGenerator(node_spacing=300)
    for side_len in args.grids:
        num_nodes = side_len * side_len
        print(f"\n" + "="*60)
        print(f"Grid Size: {side_len}x{side_len} (N={num_nodes})")
        print("="*60)
        
        t_gen_start = time.time()
        bundle = generator.create_bundle(side_len, paths_per_node_ratio=2.0, num_periods=3)
        gen_time = time.time() - t_gen_start
        
        inc_by_period = bundle['dynamic_params']['inc_matrix_by_period']
        L_j = bundle['L_j']
        candidate_ids = bundle['subnetwork_data']['df_candidate_nodes_sub']['node_id'].tolist()
        periods = list(inc_by_period.keys())
        
        num_paths_total = sum(m.shape[0] for m in inc_by_period.values())
        print(f"[Data] Generated in {gen_time:.2f}s | Total Paths: {num_paths_total}")
        
        # Round 1: Greedy Heuristic (IFE-RG)
        print(f"[Heuristic] Running...")
        t_heur_start = time.time() 
        constraints_for_heur = {}
        for p_name in periods:
            reducer = ConstraintReducer(inc_by_period[p_name], L_j, candidate_ids)
            # logical_reduction=False
            constraints_for_heur[p_name] = reducer.run(
                logical_reduction=False, 
                batch_size=args.batch_size
            )
        # Greedy Search
        heuristic_solver = IterativeFleetExpansionSolver(constraints_for_heur, cfg)
        heur_res = heuristic_solver.solve()
        t_heur_end = time.time()
        heur_time = t_heur_end - t_heur_start
        heur_cost = heur_res['total_cost'] if heur_res else None
        print(f"Heuristic Total Time: {heur_time:.2f}s | Cost: {heur_cost}")

        # Round 2: Exact MIP (Gurobi)
        print(f"[Exact MIP] Checking feasibility (Limit={args.exact_limit})...")
        exact_time = None
        exact_cost = None
        status_str = "Skipped"
        if side_len <= args.exact_limit:
            print(f"Running MIP (TimeLimit={cfg.TIME_LIMIT}s)...")
            mip_solver = DAGSLMSolver(bundle, cfg)
            mip_res = mip_solver.solve(warm_start=False)
            exact_time = mip_res['solve_time']
            exact_cost = mip_res['obj_val']
            
            if mip_res['status'] == 2:
                status_str = "Optimal"
            elif mip_res['status'] == 9:
                status_str = "TimeLimit"
            else:
                status_str = f"Code {mip_res['status']}"
                
            print(f"Exact Total Time: {exact_time:.2f}s | Cost: {exact_cost} | Status: {status_str}")
        else:
            print(f"Skipped (Grid {side_len} > Limit {args.exact_limit}). Too large for Exact Solver.")

        # Record Results
        gap = None
        if exact_cost is not None and heur_cost is not None and exact_cost > 0 and exact_cost != float('inf'):
            gap = (heur_cost - exact_cost) / exact_cost * 100
        results.append({
            "Grid Side": side_len,
            "Nodes": num_nodes,
            "Total Paths": num_paths_total,
            "Heuristic Time": heur_time,
            "Heuristic Cost": heur_cost,
            "Exact Time": exact_time,
            "Exact Cost": exact_cost,
            "Gap (%)": gap,
            "Exact Status": status_str
        })

    # Save Results
    df = pd.DataFrame(results)
    csv_path = os.path.join(cfg.RESULTS_DIR, "algorithm_validation", "spatial_scalability_results_stable.csv")
    os.makedirs(os.path.dirname(csv_path), exist_ok=True)
    df.to_csv(csv_path, index=False)
    print(f"\n Scalability Experiment Complete. Results saved to:\n   {csv_path}")
    print("\n=== Summary (Time vs Scale) ===")
    print(df[['Nodes', 'Heuristic Time', 'Exact Time', 'Gap (%)', 'Exact Status']].round(2).to_string(index=False))

if __name__ == "__main__":
    run_scalability_experiment()