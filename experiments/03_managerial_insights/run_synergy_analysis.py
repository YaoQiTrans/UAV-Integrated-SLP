# Section 6.3.1
import os
import sys
import pandas as pd
import pickle
import time
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)
from src.config import Config
from src.models.static_solver import StaticSolver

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
    sub_data = bundle['subnetwork_data']
    flat_data = {
        'sub_incidence_matrix': bundle['sub_incidence_matrix'],
        'L_j': bundle['L_j'],
        'd_jpq': bundle.get('d_jpq'),
        'df_link_sub': sub_data['df_link_sub'],
        'df_candidate_nodes_sub': sub_data['df_candidate_nodes_sub'],
        'df_path_sub': sub_data.get('df_path_sub'), 
        'df_node_sub': sub_data.get('df_node_sub')
    }
    
    print("Data loaded and flattened successfully.")
    return flat_data

def run_synergy_experiment():
    cfg = Config()
    if hasattr(cfg, 'set_static_mode_params'):
        cfg.set_static_mode_params()
    try:
        data = load_preprocessed_data(cfg)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # R = Cost_UAV / Cost_AVI
    R_values = list(range(1, 22)) 

    model_types = ['GSLM', 'ASLM', 'AGSLM']
    
    results = []
    print(f"\n Starting Synergy & Sensitivity Analysis...")
    print(f"Testing Cost Ratios (R): {min(R_values)} -> {max(R_values)}")

    for r in tqdm(R_values, desc="Sensitivity Analysis"):
        # Cost_AVI = 1.0
        current_uav_cost = cfg.COST_AVI * r
        cfg.COST_UAV = current_uav_cost

        solver = StaticSolver(data, cfg)
        
        for m_type in model_types:
            if m_type == 'GSLM' and r > 1:
                base_res = next((item for item in results if item['model'] == 'GSLM' and item['cost_ratio_R'] == 1), None)
                if base_res:
                    res_record = base_res.copy()
                    res_record['cost_ratio_R'] = r 
                    results.append(res_record)
                    continue

            solution = solver.solve(model_type=m_type)

            res_record = {
                "cost_ratio_R": r,
                "model": m_type,
                "total_cost": solution['obj_val'],
                "avi_count": solution['avi_count'],
                "uav_count": solution['uav_count'],
                "solve_time": solution['solve_time'],
                "status": solution['status']
            }
            
            if r == 7 and solution['status'] == 2: # 2 = GRB.OPTIMAL
                tqdm.write(f"   [R={r}, {m_type}] Cost: {solution['obj_val']:.2f} (AVI: {solution['avi_count']}, UAV: {solution['uav_count']})")

            results.append(res_record)

    df_results = pd.DataFrame(results)
    output_dir = os.path.join(cfg.RESULTS_DIR, "managerial_insights")
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "synergy_sensitivity_results.csv")
    df_results.to_csv(output_file, index=False)
    print(f"\n Results saved to:\n   {output_file}")
    print("\n=== Validation against Paper Claims (at R=7) ===")
    baseline_df = df_results[df_results['cost_ratio_R'] == 7]
    
    if not baseline_df.empty:
        summary = baseline_df[['model', 'total_cost', 'avi_count', 'uav_count']].set_index('model')
        print(summary)
        gslm_cost = summary.loc['GSLM', 'total_cost']
        agslm_cost = summary.loc['AGSLM', 'total_cost']
        saving = (gslm_cost - agslm_cost) / gslm_cost * 100
        print(f"\n Economic Benefit: AGSLM reduces cost by {saving:.1f}% compared to GSLM.")

if __name__ == "__main__":
    run_synergy_experiment()