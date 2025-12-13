# Figure 6. Scalability of constraint reduction strategies across two dimensions.
# serve as subprocess in run_all_isolated.py
import os
import sys
import time
import pandas as pd
import itertools
import pickle
import argparse
import gc
import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.algorithms.constraint_reduction import ConstraintReducer
from src.utils.synthetic_generator import SyntheticGenerator

def load_data(scale_str, cfg):
    if scale_str.startswith("grid_"):
        n = int(scale_str.split("_")[1])
        print(f"[Grid] Generating {n}x{n} Synthetic Network...")
        generator = SyntheticGenerator(node_spacing=300)
        bundle = generator.create_bundle(n, paths_per_node_ratio=2.0, num_periods=1)
    else:
        k = int(scale_str)
        print(f"[pNEUMA] Loading scale K={k}...")
        data_path = os.path.join(cfg.PREPROCESSED_DIR, "scales", f"preprocessed_data_k{k}.pkl")
        with open(data_path, 'rb') as f:
            bundle = pickle.load(f)
            
    inc_by_period = bundle['dynamic_params']['inc_matrix_by_period']
    period_0 = list(inc_by_period.keys())[0]
    inc_matrix = inc_by_period[period_0]
    L_j = bundle['L_j']
    candidates = bundle['subnetwork_data']['df_candidate_nodes_sub']['node_id'].tolist()
    return inc_matrix, L_j, candidates

def run_isolated_test(inc_matrix, L_j, candidates, mode_char):
    reducer = ConstraintReducer(inc_matrix, L_j, candidates)
    t_start = time.time()
    
    try:
        if mode_char == 'A':
            all_pairs = itertools.combinations(range(inc_matrix.shape[0]), 2)
            count = 0
            for p, q in all_pairs:
                if (abs(inc_matrix[p] - inc_matrix[q])).nnz > 0:
                    count += 1
            constrs_count = count
        elif mode_char == 'B':
            constrs = reducer.run(logical_reduction=False)
            constrs_count = len(constrs)
        elif mode_char == 'C':
            all_pairs = list(itertools.combinations(range(inc_matrix.shape[0]), 2))
            uav_sets = {uid: set(links) for uid, links in reducer.L_j.items()}
            path_indices = [reducer.path_uav_matrix.indices[reducer.path_uav_matrix.indptr[i]:reducer.path_uav_matrix.indptr[i+1]] for i in range(reducer.num_paths)]
            raw = reducer._generate_distinguishing_sets_batch([p[0] for p in all_pairs], [p[1] for p in all_pairs], uav_sets, path_indices)
            constrs = reducer._logical_sieve_strict(raw)
            constrs_count = len(constrs)
        elif mode_char == 'D':
            constrs = reducer.run(logical_reduction=True)
            constrs_count = len(constrs)
    except Exception as e:
        print(f"Error in Mode {mode_char}: {e}")
        return None, None
        
    return time.time() - t_start, constrs_count

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, required=True, choices=['A', 'B', 'C', 'D'])
    parser.add_argument('--scale', type=str, required=True, help="e.g. '50' or 'grid_20'")
    args = parser.parse_args()
    
    cfg = Config()
    inc, lj, cand = load_data(args.scale, cfg)
    
    print(f"Running Isolated Benchmark: Mode {args.mode} | Scale {args.scale}")
    duration, count = run_isolated_test(inc, lj, cand, args.mode)
    
    if duration is not None:
        df = pd.DataFrame([{
            "Experiment": "Spatial" if "grid" in args.scale else "Density",
            "Scale_Label": args.scale,
            "Mode": f"Mode {args.mode}",
            "Time (s)": duration,
            "Constraints": count,
            "Num_Paths": inc.shape[0]
        }])
        csv_path = os.path.join(cfg.RESULTS_DIR, "algorithm_validation", "hcra_isolated_results.csv")
        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        df.to_csv(csv_path, mode='a', header=not os.path.exists(csv_path), index=False)
        print(f"Finished: {duration:.4f}s")