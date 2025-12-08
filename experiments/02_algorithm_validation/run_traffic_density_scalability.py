# 路径密度压力测试 (pNEUMA)
# K是从pneuma数据的每个时段中提取的最大的路径数量。根据提取规则，大部分时段的数据中，有效路径总量大概在2000+，不超过2500
import os
import sys
import pickle
import time
import pandas as pd
import argparse
from tqdm import tqdm

# --- 1. 环境设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.algorithms.constraint_reduction import ConstraintReducer
from src.algorithms.heuristics import IterativeFleetExpansionSolver
from src.models.dagslm_solver import DAGSLMSolver

def load_data_for_scale(k, cfg):
    """加载特定规模 K 的数据包"""
    filename = f"preprocessed_data_k{k}.pkl"
    path = os.path.join(cfg.PREPROCESSED_DIR, "scales", filename)
    
    if not os.path.exists(path):
        # 尝试回退到默认目录查找（兼容单文件情况）
        return None
    
    with open(path, 'rb') as f:
        bundle = pickle.load(f)
    return bundle

def run_benchmark():
    # 参数解析
    parser = argparse.ArgumentParser(description="Run Heuristic vs Exact Benchmark")
    parser.add_argument('--scales', nargs='+', type=int, 
                        default=[50, 100, 200, 300, 500, 1000, 2500],
                        help='Scales (Top-K) to test')
    args, _ = parser.parse_known_args()
    
    cfg = Config()
    # 统一成本参数 (保持与论文一致)
    cfg.COST_AVI = 1.0
    cfg.COST_UAV = 7.0 
    
    results = []
    
    print("\n🚀 Starting Greedy Algorithm Benchmark")
    print(f"   Scales to test: {args.scales}")
    print(f"   Time Limit for Gurobi: {cfg.TIME_LIMIT}s")
    
    for k in args.scales:
        print(f"\n" + "="*40)
        print(f"   Testing Scale K={k}")
        print("="*40)
        
        # 1. 加载数据
        bundle = load_data_for_scale(k, cfg)
        if not bundle:
            print(f"⚠️ Data for K={k} not found. Skipping. (Run run_generate_scales.py first)")
            continue
            
        # 解包必要数据
        inc_by_period = bundle['dynamic_params']['inc_matrix_by_period']
        L_j = bundle['L_j']
        candidate_ids = bundle['subnetwork_data']['df_candidate_nodes_sub']['node_id'].tolist()
        periods = list(inc_by_period.keys())
        
        # ==========================================
        # Round 1: Heuristic Algorithm
        # ==========================================
        print(f"🏃 [Heuristic] Running...")
        t_heur_start = time.time()
        
        # A. 约束生成 (这是算法的一部分，必须计入时间)
        # 注意：这里我们使用标准的逻辑缩减，不使用激进筛选
        constraints_by_period = {}
        total_constraints_count = 0
        
        for p_name in periods:
            inc_mat = inc_by_period[p_name]
            reducer = ConstraintReducer(inc_mat, L_j, candidate_ids)
            # Run with Logical Sieve (Standard)
            constraints = reducer.run(logical_reduction=True)
            constraints_by_period[p_name] = constraints
            total_constraints_count += len(constraints)
            
        # B. 贪婪求解
        heuristic_solver = IterativeFleetExpansionSolver(constraints_by_period, cfg)
        heur_res = heuristic_solver.solve()
        
        t_heur_end = time.time()
        heur_time = t_heur_end - t_heur_start
        
        if heur_res:
            print(f"   -> Found Solution: Cost={heur_res['total_cost']:.2f}, Time={heur_time:.2f}s")
            results.append({
                "Scale": k,
                "Method": "Greedy Heuristic",
                "Cost": heur_res['total_cost'],
                "Time": heur_time,
                "Fleet": heur_res['fleet_size'],
                "AVI": len(heur_res['avi_solution']),
                "Constraints": total_constraints_count,
                "Gap": None # 稍后计算
            })
            heur_cost = heur_res['total_cost']
        else:
            print("   -> Failed to find solution.")
            heur_cost = None

        # ==========================================
        # Round 2: Exact Solver (MIP)
        # ==========================================
        print(f"🧠 [Exact MIP] Running (TimeLimit={cfg.TIME_LIMIT}s)...")
        
        # 针对大规模问题动态调整时间限制 (可选)
        # if k >= 1000: cfg.TIME_LIMIT = 1200 
        
        mip_solver = DAGSLMSolver(bundle, cfg)
        # 显式禁用热启动，强制 Gurobi 从零开始搜索
        mip_res = mip_solver.solve(warm_start=False)
        
        # 记录 MIP 结果
        results.append({
            "Scale": k,
            "Method": "Exact MIP",
            "Cost": mip_res['obj_val'],
            "Time": mip_res['solve_time'],
            "Fleet": mip_res['fleet_size'],
            "AVI": len(mip_res['avi_deployment']),
            "Constraints": total_constraints_count, # 理论上是一样的
            "Gap": 0.0
        })
        
        exact_cost = mip_res['obj_val']
        
        # ==========================================
        # Comparison & Gap Calculation
        # ==========================================
        if heur_cost and exact_cost > 0 and exact_cost != float('inf'):
            gap = (heur_cost - exact_cost) / exact_cost * 100
            print(f"\n📊 Comparison (K={k}):")
            print(f"   Heuristic Cost: {heur_cost:.2f}")
            print(f"   Exact Cost:     {exact_cost:.2f}")
            print(f"   Optimality Gap: {gap:.2f}%")
            
            # 更新 Heuristic 行的 Gap
            # 找到刚刚添加的那一行记录
            results[-2]['Gap'] = gap
        else:
            print("\n⚠️ Comparison skipped (Exact solver timed out or no solution).")

    # 7. 保存最终报表
    df_res = pd.DataFrame(results)
    output_path = os.path.join(cfg.RESULTS_DIR, "algorithm_benchmark_results.csv")
    df_res.to_csv(output_path, index=False)
    
    print(f"\n💾 Benchmark complete. Results saved to:\n   {output_path}")
    print("\n=== Summary Table ===")
    print(df_res[['Scale', 'Method', 'Cost', 'Time', 'Gap']].to_string(index=False))

if __name__ == "__main__":
    run_benchmark()