# Table 4. Ablation Study of Constraint Reduction Strategies.
import sys
import os
import time
import pandas as pd
import itertools
import pickle
import gurobipy as gp
from gurobipy import GRB

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import config
from src.algorithms.constraint_reduction import ConstraintReducer

def prepare_data():
    print("\n--- Loading Preprocessed Data Bundle for Ablation ---")
    bundle_path = os.path.join(config.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    if not os.path.exists(bundle_path):
        raise FileNotFoundError(
            f"Data bundle not found: {bundle_path}\n"
            "   Please run 'experiments/00_data_preparation/run_preprocessing.py' first!"
        )
    with open(bundle_path, 'rb') as f:
        bundle = pickle.load(f)
    sub_data = bundle['subnetwork_data']
    
    data_bundle = {
        'sub_incidence_matrix': bundle['sub_incidence_matrix'],
        'L_j': bundle['L_j'],
        'df_link_sub': sub_data['df_link_sub'],
        'df_candidate_nodes_sub': sub_data['df_candidate_nodes_sub']
    }
    print(f"Data loaded successfully from: {bundle_path}")
    print(f"   Paths: {data_bundle['sub_incidence_matrix'].shape[0]}, "
          f"Links: {len(data_bundle['df_link_sub'])}, "
          f"Candidates: {len(data_bundle['df_candidate_nodes_sub'])}")
    
    return data_bundle

def run_mode_experiment(mode_name, data_bundle):
    """
    Mode A: Baseline (Full Constraints) 
    Mode B: Geometric Only 
    Mode C: Logical Only 
    Mode D: Ours (Geo + Log)
    """
    print(f"\n>>> Running Ablation Mode: {mode_name}")
    inc_matrix = data_bundle['sub_incidence_matrix']
    L_j = data_bundle['L_j']
    candidates = data_bundle['df_candidate_nodes_sub']['node_id'].tolist()
    num_paths = inc_matrix.shape[0]
    
    reducer = ConstraintReducer(inc_matrix, L_j, candidates)
    
    t_prep_start = time.time()
    constraints = []
    try:
        # --- Mode A: Baseline (All Pairs, No Reduction) ---
        if mode_name == "Mode A (Baseline)":
            print("   Generating ALL pairs (O(N^2))... This may take a while.")
            all_pairs = itertools.combinations(range(num_paths), 2)
            constraints = reducer._generate_distinguishing_sets(all_pairs)
            
        # --- Mode B: Geometric Only (Physical Overlap) ---
        elif mode_name == "Mode B (Geometric)":
            constraints = reducer.run(logical_reduction=False)
            
        # --- Mode C: Logical Only (Douek-Pinkovich 2021 Style) ---
        elif mode_name == "Mode C (Logical)":
            print("   Generating ALL pairs for Logical Sieve... This involves O(N^2) checks.")
            all_pairs = itertools.combinations(range(num_paths), 2)
            raw_constraints = reducer._generate_distinguishing_sets(all_pairs)
            constraints = reducer._logical_sieve(raw_constraints)
            
        # --- Mode D: Ours (Geometric + Logical) ---
        elif mode_name == "Mode D (Ours)":
            constraints = reducer.run(logical_reduction=True)
            
    except MemoryError:
        return None
        
    t_prep_end = time.time()
    prep_time = t_prep_end - t_prep_start
    num_constrs = len(constraints)
    print(f"   Generated {num_constrs} constraints. Prep Time: {prep_time:.4f}s")
    
    # --- solve MIP ---
    t_solve_start = time.time()
    model = gp.Model(f"Exp_{mode_name}")
    model.Params.OutputFlag = 0
    model.Params.TimeLimit = 3600
    model.Params.Threads = 8 
    
    num_links = len(data_bundle['df_link_sub'])
    num_uavs = len(candidates)
    z = model.addVars(num_links, vtype=GRB.BINARY)
    u = model.addVars(num_uavs, vtype=GRB.BINARY)
    
    model.setObjective(z.sum() + 7 * u.sum(), GRB.MINIMIZE)
    
    for r in range(num_paths):
        links = inc_matrix.getrow(r).indices
        expr_cov = gp.LinExpr()
        # Ground
        for l in links: expr_cov += z[l]
        # Aerial
        path_link_set = set(links)
        for j, uid in enumerate(candidates):
            if not path_link_set.isdisjoint(L_j.get(uid, [])):
                expr_cov += u[j]
        
        model.addConstr(expr_cov >= 1)
            
    for c_set in constraints:
        expr = gp.LinExpr()
        for tag, idx in c_set:
            if tag == 'l': expr += z[idx]
            elif tag == 'u': expr += u[idx]
        model.addConstr(expr >= 1)
        
    model.optimize()
    t_solve_end = time.time()
    solve_time = t_solve_end - t_solve_start
    
    return {
        "Mode": mode_name,
        "Constraints": num_constrs,
        "Prep_Time": prep_time,
        "Solve_Time": solve_time,
        "Total_Time": prep_time + solve_time,
        "Obj": model.ObjVal if model.status == GRB.OPTIMAL else -1
    }


if __name__ == "__main__":
    try:
        data = prepare_data()
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    
    results = []
    modes = [
        "Mode A (Baseline)", 
        "Mode B (Geometric)", 
        "Mode C (Logical)", 
        "Mode D (Ours)"
    ]
    print("\nWarning: Mode A and Mode C involve O(N^2) operations.")
    print("If the dataset is large (>5000 paths), this might take minutes.")
    
    for m in modes:
        try:
            res = run_mode_experiment(m, data)
            if res:
                results.append(res)
        except Exception as e:
            print(f"Error running {m}: {e}")
    df_res = pd.DataFrame(results)
    
    if not df_res.empty and "Mode A (Baseline)" in df_res['Mode'].values:
        base_count = df_res[df_res['Mode'] == "Mode A (Baseline)"]['Constraints'].values[0]
        if base_count > 0:
            df_res['Reduction_Rate'] = (1 - df_res['Constraints'] / base_count) * 100
        else:
            df_res['Reduction_Rate'] = 0.0
    print("\n=== Ablation Results ===")
    print(df_res)
    output_path = os.path.join(config.RESULTS_DIR, "ablation_results_full.csv")
    df_res.to_csv(output_path, index=False)
    print(f"Results saved to {output_path}")