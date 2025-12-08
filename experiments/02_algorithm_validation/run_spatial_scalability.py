# run_spatial_scalability.py
import os
import sys
import time
import pandas as pd
import argparse
from tqdm import tqdm

# --- 环境设置 ---
# 确保可以引用到 src 目录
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
    # --- 参数解析 ---
    parser = argparse.ArgumentParser(description="Spatial Scalability Stress Test")
    
    # Grid Sizes: 建议从小到大测试。
    # 注意：40x40 是 Python 处理能力的物理临界点，可能会运行较慢，但不会崩。
    parser.add_argument('--grids', nargs='+', type=int, default=[5, 10, 15, 20, 25, 30, 35, 40],
                        help='Grid side lengths to test (e.g. 10 20 30 40)')
    
    # Exact Solver Limit: 超过此规模将跳过 MIP 求解，仅跑 Heuristic
    parser.add_argument('--exact_limit', type=int, default=15, 
                        help='Max grid side length to run exact solver (Gurobi).')
    
    # Batch Size: 控制内存占用的核心参数
    parser.add_argument('--batch_size', type=int, default=50000, 
                        help='Batch size for constraint reduction. Lower (e.g. 20000) for less RAM usage.')
    
    args, _ = parser.parse_known_args()

    # --- Config 设置 ---
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV = 1.0, 7.0
    cfg.TIME_LIMIT = 3600  # Exact solver 超时时间
    
    results = []
    
    print("\n🚀 Starting Spatial Scalability Stress Test (Stable Mode)")
    print(f"   Grid Sizes: {args.grids}")
    print(f"   Exact Solver Limit: Grid <= {args.exact_limit}x{args.exact_limit}")
    print(f"   Batch Size: {args.batch_size}")
    
    generator = SyntheticGenerator(node_spacing=300)

    for side_len in args.grids:
        num_nodes = side_len * side_len
        print(f"\n" + "="*60)
        print(f"   🧪 Grid Size: {side_len}x{side_len} (N={num_nodes})")
        print("="*60)
        
        # --- Step 0: 数据生成 (Data Generation) ---
        t_gen_start = time.time()
        # 创建数据集：2.0 path/node 是一个适中的密度
        bundle = generator.create_bundle(side_len, paths_per_node_ratio=2.0, num_periods=3)
        gen_time = time.time() - t_gen_start
        
        # 解包数据
        inc_by_period = bundle['dynamic_params']['inc_matrix_by_period']
        L_j = bundle['L_j']
        candidate_ids = bundle['subnetwork_data']['df_candidate_nodes_sub']['node_id'].tolist()
        periods = list(inc_by_period.keys())
        
        num_paths_total = sum(m.shape[0] for m in inc_by_period.values())
        print(f"   [Data] Generated in {gen_time:.2f}s | Total Paths: {num_paths_total}")
        
        # ==========================================
        # Round 1: Greedy Heuristic (IFE-RGH)
        # ==========================================
        print(f"🏃 [Heuristic] Running...")
        t_heur_start = time.time() 
        
        # 1.1 约束生成 (Constraint Reduction) 
        constraints_for_heur = {}
        for p_name in periods:
            reducer = ConstraintReducer(inc_by_period[p_name], L_j, candidate_ids)
            
            # [CRITICAL CONFIGURATION]
            # logical_reduction=False: 
            #    贪婪算法不需要完美的最小约束集，只需要去重即可。
            #    这样可以避开 O(N^2) 的子集检查，大幅提升大网格下的速度。
            # batch_size=args.batch_size:
            #    防止 Grid=40/50 时内存溢出。
            constraints_for_heur[p_name] = reducer.run(
                logical_reduction=False, 
                batch_size=args.batch_size
            )
            
        # 1.2 贪婪求解 (Greedy Search)
        # 使用去重后的几何约束集进行迭代求解
        heuristic_solver = IterativeFleetExpansionSolver(constraints_for_heur, cfg)
        heur_res = heuristic_solver.solve()
        
        t_heur_end = time.time()
        heur_time = t_heur_end - t_heur_start
        
        heur_cost = heur_res['total_cost'] if heur_res else None
        print(f"   -> Heuristic Total Time: {heur_time:.2f}s | Cost: {heur_cost}")

        # ==========================================
        # Round 2: Exact MIP (Gurobi)
        # ==========================================
        print(f"🧠 [Exact MIP] Checking feasibility (Limit={args.exact_limit})...")
        
        exact_time = None
        exact_cost = None
        status_str = "Skipped"

        if side_len <= args.exact_limit:
            print(f"   -> Running MIP (TimeLimit={cfg.TIME_LIMIT}s)...")
            # 注意：Exact Solver 通常会在内部处理约束，或者使用全量矩阵
            # 这里我们传入 bundle，让 Solver 自己决定如何建模
            mip_solver = DAGSLMSolver(bundle, cfg)
            mip_res = mip_solver.solve(warm_start=False)
            
            exact_time = mip_res['solve_time']
            exact_cost = mip_res['obj_val']
            
            # 解析 Gurobi 状态码
            if mip_res['status'] == 2:
                status_str = "Optimal"
            elif mip_res['status'] == 9:
                status_str = "TimeLimit"
            else:
                status_str = f"Code {mip_res['status']}"
                
            print(f"   -> Exact Total Time: {exact_time:.2f}s | Cost: {exact_cost} | Status: {status_str}")
        else:
            print(f"   -> ⏭️ Skipped (Grid {side_len} > Limit {args.exact_limit}). Too large for Exact Solver.")

        # ==========================================
        # Record Results
        # ==========================================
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
    
    print(f"\n💾 Scalability Experiment Complete. Results saved to:\n   {csv_path}")
    print("\n=== Summary (Time vs Scale) ===")
    # 打印简洁报告，方便查看
    print(df[['Nodes', 'Heuristic Time', 'Exact Time', 'Gap (%)', 'Exact Status']].round(2).to_string(index=False))

if __name__ == "__main__":
    run_scalability_experiment()