import os
import sys
import pandas as pd
import pickle
import time
from tqdm import tqdm

# --- 1. 环境设置 ---
# 动态添加项目根目录到 sys.path
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.models.static_solver import StaticSolver

def load_preprocessed_data(cfg):
    """
    加载统一的预处理数据包，并适配 StaticSolver 的接口格式。
    """
    data_path = os.path.join(cfg.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    
    if not os.path.exists(data_path):
        raise FileNotFoundError(
            f"❌ Data bundle not found: {data_path}\n"
            "   Please run 'experiments/00_data_preparation/run_preprocessing.py' first!"
        )
    
    print(f"Loading data from: {data_path}")
    with open(data_path, 'rb') as f:
        bundle = pickle.load(f)
        
    # 解包嵌套结构以匹配 StaticSolver
    # StaticSolver 期望 df_link_sub 直接在 data 字典的一级目录下
    # 而 bundle 中它被折叠在 'subnetwork_data' 里
    
    sub_data = bundle['subnetwork_data']
    
    flat_data = {
        # 1. 提取顶层对象
        'sub_incidence_matrix': bundle['sub_incidence_matrix'],
        'L_j': bundle['L_j'],
        'd_jpq': bundle.get('d_jpq'), # 带着以防万一
        
        # 2. 提取嵌套对象并展平
        'df_link_sub': sub_data['df_link_sub'],
        'df_candidate_nodes_sub': sub_data['df_candidate_nodes_sub'],
        'df_path_sub': sub_data.get('df_path_sub'), 
        'df_node_sub': sub_data.get('df_node_sub')
    }
    
    print("✅ Data loaded and flattened successfully.")
    return flat_data

def run_synergy_experiment():
    # 2. 初始化配置
    cfg = Config()
    # 显式切换到静态模型参数环境 (如果 config 中有相关逻辑)
    if hasattr(cfg, 'set_static_mode_params'):
        cfg.set_static_mode_params()
    
    # 3. 加载数据
    try:
        data = load_preprocessed_data(cfg)
    except FileNotFoundError as e:
        print(e)
        sys.exit(1)

    # 4. 定义实验参数
    # 论文 Figure 7 的横轴：UAV/AVI 成本比率 R 从 1 到 21
    # R = Cost_UAV / Cost_AVI (假设 Cost_AVI = 1)
    R_values = list(range(1, 22)) 
    
    # 需要对比的三种模型
    model_types = ['GSLM', 'ASLM', 'AGSLM']
    
    results = []
    print(f"\n🚀 Starting Synergy & Sensitivity Analysis...")
    print(f"   Testing Cost Ratios (R): {min(R_values)} -> {max(R_values)}")

    # 5. 主循环
    for r in tqdm(R_values, desc="Sensitivity Analysis"):
        # --- 关键：动态注入成本参数 ---
        # 假设 config 中 Cost_AVI = 1.0
        current_uav_cost = cfg.COST_AVI * r
        cfg.COST_UAV = current_uav_cost  # 直接修改配置对象的属性
        
        # 实例化求解器 (传入当前 cfg)
        solver = StaticSolver(data, cfg)
        
        for m_type in model_types:
            # --- 优化：跳过重复计算 ---
            # GSLM (纯地面) 的成本只取决于 AVI 数量，与 UAV 成本无关。
            # 所以 R=1 算出来的 GSLM 结果，在 R=2,3... 时是一样的，可以直接复用。
            if m_type == 'GSLM' and r > 1:
                # 查找 R=1 时的 GSLM 结果
                base_res = next((item for item in results if item['model'] == 'GSLM' and item['cost_ratio_R'] == 1), None)
                if base_res:
                    res_record = base_res.copy()
                    res_record['cost_ratio_R'] = r # 更新 R 标记以便绘图
                    results.append(res_record)
                    continue
            
            # --- 运行求解 ---
            # solver.solve() 内部会根据 m_type 自动调整约束 (Cover/Distinguish)
            solution = solver.solve(model_type=m_type)
            
            # --- 记录结果 ---
            res_record = {
                "cost_ratio_R": r,
                "model": m_type,
                "total_cost": solution['obj_val'],
                "avi_count": solution['avi_count'],
                "uav_count": solution['uav_count'],
                "solve_time": solution['solve_time'],
                "status": solution['status']
            }
            
            # 如果是 R=7 (论文基准点)，打印一下详情
            if r == 7 and solution['status'] == 2: # 2 = GRB.OPTIMAL
                tqdm.write(f"   [R={r}, {m_type}] Cost: {solution['obj_val']:.2f} (AVI: {solution['avi_count']}, UAV: {solution['uav_count']})")

            results.append(res_record)

    # 6. 保存结果
    df_results = pd.DataFrame(results)
    
    # 自动创建输出目录
    output_dir = os.path.join(cfg.RESULTS_DIR, "managerial_insights")
    os.makedirs(output_dir, exist_ok=True)
    
    output_file = os.path.join(output_dir, "synergy_sensitivity_results.csv")
    df_results.to_csv(output_file, index=False)
    print(f"\n💾 Results saved to:\n   {output_file}")
    
    # 7. 打印论文核心结论验证 (Validation)
    print("\n=== Validation against Paper Claims (at R=7) ===")
    baseline_df = df_results[df_results['cost_ratio_R'] == 7]
    
    if not baseline_df.empty:
        # 透视表展示
        summary = baseline_df[['model', 'total_cost', 'avi_count', 'uav_count']].set_index('model')
        print(summary)
        
        try:
            gslm_cost = summary.loc['GSLM', 'total_cost']
            agslm_cost = summary.loc['AGSLM', 'total_cost']
            saving = (gslm_cost - agslm_cost) / gslm_cost * 100
            print(f"\n📉 Economic Benefit: AGSLM reduces cost by {saving:.1f}% compared to GSLM.")
        except KeyError:
            print("⚠️ Could not find GSLM or AGSLM results for R=7.")

if __name__ == "__main__":
    run_synergy_experiment()