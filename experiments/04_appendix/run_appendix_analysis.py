import os
import sys
import pickle
import numpy as np
import pandas as pd
import scipy.sparse as sp
import networkx as nx
import gurobipy as gp
from gurobipy import GRB
import matplotlib.pyplot as plt
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.models.static_solver import StaticSolver
from src.algorithms.constraint_reduction import ConstraintReducer

def load_data(cfg):
    path = os.path.join(cfg.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    with open(path, 'rb') as f: 
        bundle = pickle.load(f)
    return bundle['subnetwork_data'], bundle['sub_incidence_matrix'], bundle['L_j']

class AppendixAnalyzer:
    def __init__(self, sub_data, inc_matrix, L_j, solution):
        self.inc_matrix = inc_matrix
        self.num_paths = inc_matrix.shape[0]
        self.L_j = L_j
        link_id_map = {lid: i for i, lid in enumerate(sub_data['df_link_sub']['link_id'])}
        self.sel_avi_set = set([link_id_map[lid] for lid in solution['avi_solution']])
        self.sel_uav = solution['uav_solution']
        self.path_link_sets = [set(inc_matrix.getrow(r).indices) for r in range(self.num_paths)]
        self.A_refined = None

    def build_refined_matrix(self):
        rows, cols, data = [], [], []
        row_ptr = 0
        
        # AVI Constraints
        avi_groups = {}
        for p_idx in range(self.num_paths):
            intersect = self.path_link_sets[p_idx].intersection(self.sel_avi_set)
            if intersect:
                sig = tuple(sorted(list(intersect)))
                if sig not in avi_groups: avi_groups[sig] = []
                avi_groups[sig].append(p_idx)
        for p_list in avi_groups.values():
            for p_idx in p_list: 
                rows.append(row_ptr); cols.append(p_idx); data.append(1)
            row_ptr += 1
            
        # UAV Constraints
        for uid in self.sel_uav:
            links = set(self.L_j.get(uid, []))
            if not links: continue
            sub_groups = {}
            for p_idx in range(self.num_paths):
                inter = self.path_link_sets[p_idx].intersection(links)
                if inter:
                    sig = frozenset(inter)
                    if sig not in sub_groups: sub_groups[sig] = []
                    sub_groups[sig].append(p_idx)
            for p_list in sub_groups.values():
                for p_idx in p_list: 
                    rows.append(row_ptr); cols.append(p_idx); data.append(1)
                row_ptr += 1
                
        self.A_refined = sp.csr_matrix((data, (rows, cols)), shape=(row_ptr, self.num_paths))
        return self.A_refined

    def select_minimal_targets(self, random_seed=None):
        """
        Modified to support Randomized Basis Selection
        """
        reducer = ConstraintReducer(self.inc_matrix, {}, [])
        r, c = reducer._geometric_sieve()
        G = nx.Graph()
        G.add_nodes_from(range(self.num_paths))
        G.add_edges_from(zip(r, c))
        components = list(nx.connected_components(G))
        
        # Use a local RandomState for reproducibility without affecting global state
        rng = np.random.RandomState(random_seed) if random_seed is not None else None
        
        minimal_targets = []
        # We don't need tqdm here if we run this multiple times in the outer loop
        for comp in components:
            comp_paths = sorted(list(comp))
            
            # CRITICAL CHANGE: Shuffle the candidate paths to select a random basis
            if rng:
                rng.shuffle(comp_paths)
                
            n_comp = len(comp_paths)
            A_sub = self.A_refined[:, comp_paths].toarray()
            rank = np.linalg.matrix_rank(A_sub)
            nullity = n_comp - rank
            
            if nullity > 0:
                current_basis = A_sub
                added = 0
                for local_p in range(n_comp):
                    if added == nullity: break
                    new_row = np.zeros((1, n_comp)); new_row[0, local_p] = 1
                    # Greedy selection: if adding this path increases rank, select it
                    if np.linalg.matrix_rank(np.vstack([current_basis, new_row])) > rank:
                        minimal_targets.append(comp_paths[local_p])
                        current_basis = np.vstack([current_basis, new_row])
                        rank += 1; added += 1
        return minimal_targets

    def run_sensitivity_simulation(self, target_paths, noise_levels, f_gt):
        """
        Modified to accept fixed f_gt for consistent comparison
        """
        results = []
        y_phys_true = self.A_refined @ f_gt
        
        m = gp.Model("Sensitivity"); m.Params.OutputFlag = 0
        f_vars = m.addVars(self.num_paths, lb=0, name="f")
        A_coo = self.A_refined.tocoo()
        for i in range(self.A_refined.shape[0]):
            mask = (A_coo.row == i)
            expr = gp.LinExpr()
            expr.addTerms(A_coo.data[mask], [f_vars[j] for j in A_coo.col[mask]])
            m.addConstr(expr == y_phys_true[i])
            
        for sigma in noise_levels:
            mape_global_list, mape_target_list = [], []
            # Run multiple noise realizations for THIS basis
            # Reducing inner loop slightly if we have many basis trials
            for _ in range(10): 
                noise = np.random.normal(0, sigma, len(target_paths))
                y_reid = f_gt[target_paths] * (1 + noise)
                
                obj = gp.QuadExpr()
                for idx, val in zip(target_paths, y_reid): 
                    obj += (f_vars[idx] - val)**2
                m.setObjective(obj, GRB.MINIMIZE)
                m.optimize()
                
                if m.status == GRB.OPTIMAL:
                    f_est = np.array([v.X for v in f_vars.values()])
                    global_err = np.mean(np.abs(f_est - f_gt) / f_gt) * 100
                    target_err = np.mean(np.abs(f_est[target_paths] - f_gt[target_paths]) / f_gt[target_paths]) * 100
                    mape_global_list.append(global_err)
                    mape_target_list.append(target_err)
            
            results.append({
                "noise_sigma": sigma, 
                "global_mape": np.mean(mape_global_list), 
                "target_mape": np.mean(mape_target_list)
            })
        return pd.DataFrame(results)

def plot_aggregated_results(df_agg, output_dir):
    """
    New plotting function to show Mean + Min/Max Band
    """
    # Group by noise level
    grouped = df_agg.groupby('noise_sigma')
    x = grouped['noise_sigma'].mean().values * 100
    
    # Global Error Statistics
    global_mean = grouped['global_mape'].mean().values
    global_min = grouped['global_mape'].min().values
    global_max = grouped['global_mape'].max().values
    
    # Target Error Statistics
    target_mean = grouped['target_mape'].mean().values
    
    plt.rcParams['font.family'] = 'Times New Roman'
    plt.rcParams['font.size'] = 11
    plt.figure(figsize=(7, 5))
    
    # 1. Baseline
    plt.plot([0, 55], [0, 55], '--', color='gray', alpha=0.6, linewidth=1.5, 
             label='Input Noise Level ($y=x$)')
    
    # 2. Local Error (Mean)
    plt.plot(x, target_mean, '^-', color='#1f77b4', markersize=6, linewidth=1.5, 
             label='Local Error (Target Paths, Mean)')
    
    # 3. Global Error (Mean)
    plt.plot(x, global_mean, 'o-', color='#d62728', markersize=6, linewidth=2, 
             label='Global Reconstruction Error (Mean)')
    
    # 4. Global Error Band (Robustness Proof)
    plt.fill_between(x, global_min, global_max, color='#d62728', alpha=0.2,
                     label='Basis Selection Uncertainty (Min-Max)')
    
    # 5. Attenuation Area
    plt.fill_between(x, x, global_max, color='#2ca02c', alpha=0.1, 
                     label='Constraint-Induced Error Attenuation')

    plt.xlabel('Input Re-ID Noise ($\sigma$) [%]', fontweight='bold')
    plt.ylabel('Mean Absolute Percentage Error (MAPE) [%]', fontweight='bold')
    
    plt.xlim(0, 52); plt.ylim(0, 52)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.legend(loc='upper left', fontsize=10, framealpha=0.95)
    
    save_path = os.path.join(output_dir, "figure_appendix_sensitivity_robust.pdf")
    plt.tight_layout()
    plt.savefig(save_path)

def run():
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV = 1, 7
    
    sub, inc, Lj = load_data(cfg)
    data_pkg = {
        'subnetwork_data': sub, 
        'sub_incidence_matrix': inc, 
        'L_j': Lj, 
        'df_link_sub': sub['df_link_sub'], 
        'df_candidate_nodes_sub': sub['df_candidate_nodes_sub']
    }

    print("Solving AGSLM...")
    solver = StaticSolver(data_pkg, cfg)
    sol = solver.solve("AGSLM", use_sieve=True)
    
    if sol['status'] != 2:
        print("Model not optimal, skipping analysis.")
        return

    analyzer = AppendixAnalyzer(sub, inc, Lj, sol)
    analyzer.build_refined_matrix()
    
    # 1. Generate Ground Truth ONCE
    np.random.seed(2025)
    f_gt = np.random.uniform(50, 150, analyzer.num_paths)
    
    # 2. Monte Carlo Basis Selection
    NUM_TRIALS = 20 
    all_results = []
    
    print(f"Starting Monte Carlo Analysis with {NUM_TRIALS} trials...")
    
    for i in tqdm(range(NUM_TRIALS), desc="Basis Trials"):
        targets = analyzer.select_minimal_targets(random_seed=i) 
        if len(targets) > 0:
            noise_range = [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5]
            df = analyzer.run_sensitivity_simulation(targets, noise_range, f_gt)
            df['trial_id'] = i
            all_results.append(df)
            
    if all_results:
        final_df = pd.concat(all_results, ignore_index=True)
        
        out_dir = os.path.join(cfg.RESULTS_DIR, "appendix")
        os.makedirs(out_dir, exist_ok=True)
        
        # Save raw data
        csv_path = os.path.join(out_dir, "appendix_robustness_results.csv")
        final_df.to_csv(csv_path, index=False)
        
        # Plot
        plot_aggregated_results(final_df, out_dir)
        
        print("\n" + "="*60)
        print("QUANTITATIVE SUMMARY FOR PAPER (Averaged over all trials)")
        print("="*60)
        
        # Group by noise level and calculate Mean and Std
        summary = final_df.groupby('noise_sigma').agg({
            'target_mape': ['mean', 'std'],
            'global_mape': ['mean', 'std', 'max'] # Adding max to see worst case
        })
        
        # Rename columns for clarity
        summary.columns = ['Local_Mean', 'Local_Std', 'Global_Mean', 'Global_Std', 'Global_Max']
        
        # Print header
        print(f"{'Noise(%)':<10} | {'Local Error(%)':<15} | {'Global Error(%)':<15} | {'Global Max(%)':<15}")
        print("-" * 65)
        
        for sigma in summary.index:
            row = summary.loc[sigma]
            print(f"{sigma*100:<10.0f} | {row['Local_Mean']:<6.2f} ± {row['Local_Std']:<6.2f} | "
                  f"{row['Global_Mean']:<6.2f} ± {row['Global_Std']:<6.2f} | {row['Global_Max']:<6.2f}")
            
        print("="*60)
        
        # Export this summary table specifically for LaTeX creation
        summary_path = os.path.join(out_dir, "appendix_summary_stats.csv")
        summary.to_csv(summary_path)
        print(f"Summary statistics saved to {summary_path}")
        print(f"Done. Robustness results saved to {out_dir}")

if __name__ == "__main__":
    run()