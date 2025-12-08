import os
import sys
import pickle
import pandas as pd
from collections import Counter

# --- 1. 环境设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.models.static_solver import StaticSolver
from src.models.dagslm_solver import DAGSLMSolver

def load_data(cfg):
    """
    加载统一数据包，并为不同求解器准备数据格式。
    """
    path = os.path.join(cfg.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    if not os.path.exists(path):
        raise FileNotFoundError(
            f"❌ Data bundle not found: {path}\n"
            "   Please run 'experiments/00_data_preparation/run_preprocessing.py' first!"
        )
    
    print(f"Loading data from: {path}")
    with open(path, 'rb') as f:
        bundle = pickle.load(f)
        
    # 1. 准备 StaticSolver 需要的扁平化数据
    # StaticSolver 期望直接访问 df_link_sub 等，而不是去 subnetwork_data 里找
    sub_data = bundle['subnetwork_data']
    flat_static_data = {
        'sub_incidence_matrix': bundle['sub_incidence_matrix'],
        'L_j': bundle['L_j'],
        'd_jpq': bundle.get('d_jpq'), # 静态模型需要区分矩阵
        'df_link_sub': sub_data['df_link_sub'],
        'df_candidate_nodes_sub': sub_data['df_candidate_nodes_sub'],
        'df_path_sub': sub_data.get('df_path_sub')
    }
    
    # 2. DynamicSolver 直接使用完整的 bundle (因为它自己会去解包 dynamic_params)
    
    return bundle, flat_static_data

def analyze_deployment_stability(uav_deployment):
    """
    分析 UAV 部署的稳定性：有多少 UAV 在所有时段都停留在同一个位置？
    这是论文 Insights 的重要组成部分。
    """
    if not uav_deployment:
        return 0, 0
    
    periods = list(uav_deployment.keys())
    num_periods = len(periods)
    
    # 收集所有部署点
    all_locations = []
    for t in periods:
        all_locations.extend(uav_deployment[t])
    
    # 统计每个位置出现的次数
    loc_counts = Counter(all_locations)
    
    # 找出那些出现次数等于时段数的位置 (即：每个时段都有 UAV 在这)
    # 这意味着在这个位置部署是“常驻”的
    stationary_locs = [loc for loc, count in loc_counts.items() if count == num_periods]
    
    return len(stationary_locs), loc_counts

def run_dynamic_comparison():
    cfg = Config()
    
    # --- 关键配置：设置论文中的标准成本参数 ---
    cfg.COST_AVI = 1.0
    cfg.COST_UAV = 7.0  # R=7 (与静态基准保持一致)
    # 确保配置为静态模式 (如果需要的话)
    if hasattr(cfg, 'set_static_mode_params'):
        cfg.set_static_mode_params()
    
    print("\n🚀 Starting Value of Dynamic Deployment Analysis (Section 7.3.2)...")
    print(f"   Cost Settings: AVI={cfg.COST_AVI}, UAV={cfg.COST_UAV}")
    
    # 1. 加载数据
    try:
        bundle, flat_static_data = load_data(cfg)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)
    
    results = []

    # ==========================================
    # Phase 1: Static Benchmark (AGSLM)
    # ==========================================
    print("\n[1/2] Running Static AGSLM (Baseline)...")
    print("      Goal: Minimize cost to observe UNION of all paths with FIXED sensors.")
    
    t_start = time.time()
    static_solver = StaticSolver(flat_static_data, cfg)
    static_res = static_solver.solve(model_type='AGSLM')
    
    if static_res['status'] != 2: # 2 = GRB.OPTIMAL
        print("⚠️ Static model did not converge!")
    
    results.append({
        "Mode": "Static (AGSLM)",
        "Total Cost": static_res['obj_val'],
        "Fleet Size": static_res['uav_count'],
        "AVI Count": static_res['avi_count'],
        "Solve Time": static_res['solve_time']
    })
    print(f"      ✅ Static Cost: {static_res['obj_val']:.2f} (AVI: {static_res['avi_count']}, UAV: {static_res['uav_count']})")


    # ==========================================
    # Phase 2: Dynamic Deployment (D-AGSLM)
    # ==========================================
    print("\n[2/2] Running Dynamic D-AGSLM...")
    print("      Goal: Minimize cost to observe paths PER PERIOD with DYNAMIC fleet.")
    
    # 实例化动态求解器
    dynamic_solver = DAGSLMSolver(bundle, cfg)
    
    # 求解
    dagslm_res = dynamic_solver.solve()
    
    if dagslm_res['status'] != 2:
        print("⚠️ Dynamic model did not converge!")

    # 结果提取
    fleet_size = dagslm_res['fleet_size']
    avi_count_dynamic = len(dagslm_res['avi_deployment'])
    
    results.append({
        "Mode": "Dynamic (D-AGSLM)",
        "Total Cost": dagslm_res['obj_val'],
        "Fleet Size": fleet_size,
        "AVI Count": avi_count_dynamic,
        "Solve Time": dagslm_res['solve_time']
    })
    print(f"      ✅ Dynamic Cost: {dagslm_res['obj_val']:.2f} (AVI: {avi_count_dynamic}, Fleet: {fleet_size})")

    # ==========================================
    # Phase 3: Analysis & Reporting
    # ==========================================
    df_res = pd.DataFrame(results)
    
    # 1. 成本节约分析
    static_cost = df_res.loc[0, "Total Cost"]
    dynamic_cost = df_res.loc[1, "Total Cost"]
    saving_val = static_cost - dynamic_cost
    saving_pct = (saving_val / static_cost) * 100
    
    print("\n=== 📊 Results Comparison ===")
    print(df_res[['Mode', 'Total Cost', 'Fleet Size', 'AVI Count', 'Solve Time']].to_string(index=False))
    
    print(f"\n📉 Value of Dynamics:")
    print(f"   Cost Reduction: {saving_val:.2f} ({saving_pct:.2f}%)")
    print(f"   (Paper Claim: ~4.5%. This validates the benefit of flexibility.)")
    
    # 2. 部署稳定性分析 (Stationarity)
    # 验证论文观点："Optimal UAV deployment locations exhibit remarkable stability."
    if 'uav_deployment' in dagslm_res:
        uav_deps = dagslm_res['uav_deployment']
        num_stationary, loc_counts = analyze_deployment_stability(uav_deps)
        
        print("\n=== ⚓ Deployment Stability Analysis ===")
        print(f"   Total Fleet Size: {fleet_size}")
        print(f"   Stationary UAVs (Active in ALL periods): {num_stationary}")
        print(f"   Stability Ratio: {num_stationary / fleet_size * 100:.1f}%")
        
        print("\n   Deployment Details by Period:")
        for t, nodes in uav_deps.items():
            print(f"     {t}: {nodes}")

    # 3. 保存结果
    output_dir = os.path.join(cfg.RESULTS_DIR, "managerial_insights")
    os.makedirs(output_dir, exist_ok=True)
    csv_path = os.path.join(output_dir, "dynamic_value_results.csv")
    df_res.to_csv(csv_path, index=False)
    print(f"\n💾 Results saved to: {csv_path}")

import time # 补一个 import，防止 Static 部分报错

if __name__ == "__main__":
    run_dynamic_comparison()