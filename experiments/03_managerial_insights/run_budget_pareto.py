import os
import sys
import pickle
import pandas as pd
import argparse  # 新增：用于解析命令行参数
from tqdm import tqdm

# --- 1. 环境设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.models.bdagslm_solver import BDAGSLMSolver

def load_preprocessed_data(cfg):
    """
    加载统一的预处理数据包。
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
    print("✅ Data loaded successfully.")
    return bundle

def run_budget_experiment():
    # --- 新增：参数解析 ---
    parser = argparse.ArgumentParser(description="Run Budget Pareto Frontier Analysis")
    parser.add_argument(
        '--budgets', 
        nargs='+', 
        type=int, 
        default=[80, 90],  # 默认值改为想要快速验证的高预算区间
        help='List of budget levels to test (e.g., --budgets 70 80 90)'
    )
    # 解析参数，如果是在 IDE 中直接运行且没传参，会使用 default
    args, unknown = parser.parse_known_args()
    
    # 2. 初始化配置
    cfg = Config()
    
    # --- 成本参数设置 ---
    cfg.COST_AVI = 1.0
    cfg.COST_UAV = 5.0
    cfg.COST_NEST = 10.0
    
    print("\n🚀 Starting Budgetary Planning Analysis (Section 7.3.3)...")
    print(f"   Cost Settings: AVI={cfg.COST_AVI}, UAV={cfg.COST_UAV}, Dock={cfg.COST_NEST}")
    
    # 3. 加载数据
    try:
        data = load_preprocessed_data(cfg)
    except FileNotFoundError as e:
        print(e)
        return

    # 4. 确定要测试的预算
    budgets = sorted(args.budgets)
    results = []
    
    print(f"   🎯 Target Budgets: {budgets}")
    print("   (Note: High budgets solve faster due to looser constraints.)")

    # 5. 实例化求解器
    solver = BDAGSLMSolver(data, cfg)

    # 6. 主循环
    for b in tqdm(budgets, desc="Computing Pareto Frontier"):
        # 求解
        res = solver.solve(budget=b)
        
        breakdown = res.get('cost_breakdown', {})
        
        record = {
            "Budget Limit": b,
            "Actual Cost": res.get('budget_used', 0),
            "Total Benefit": res.get('total_benefit', 0),
            "Observed Count": res.get('observed_paths_count', 0),
            "AVI Count": breakdown.get('avi_count', 0),
            "UAV Fleet": breakdown.get('fleet_size', 0),
            "Dock Count": breakdown.get('dock_count', 0),
            "Solve Time": res['solve_time'],
            "Status": res['status']
        }
        results.append(record)
        
        if res['status'] == 2: # Optimal
            tqdm.write(f"   [Budget={b}] Benefit: {record['Total Benefit']:.0f} | "
                       f"Mix: {record['AVI Count']} AVI + {record['UAV Fleet']} UAV + {record['Dock Count']} Dock")

    # 7. 保存结果
    df_res = pd.DataFrame(results)
    
    output_dir = os.path.join(cfg.RESULTS_DIR, "managerial_insights")
    os.makedirs(output_dir, exist_ok=True)
    
    # 文件名加上后缀以防覆盖全量跑的结果
    suffix = "_partial" if len(budgets) < 9 else ""
    csv_path = os.path.join(output_dir, f"budget_pareto_results{suffix}.csv")
    df_res.to_csv(csv_path, index=False)
    
    print(f"\n💾 Results saved to:\n   {csv_path}")
    
    # 8. 简报
    print("\n=== 📈 Investment Strategy Insights ===")
    print(df_res[['Budget Limit', 'Total Benefit', 'AVI Count', 'UAV Fleet', 'Dock Count']].to_string(index=False))

if __name__ == "__main__":
    run_budget_experiment()