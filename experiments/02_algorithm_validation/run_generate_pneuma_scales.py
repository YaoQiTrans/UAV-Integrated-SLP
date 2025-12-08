# 生成 pNEUMA 不同 K 的数据
import os
import sys
import pickle
import pandas as pd
import scipy.sparse
from tqdm import tqdm

# --- 1. 环境设置 ---
current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.core import trajectory, geometry, observability

# --- 2. 辅助函数 (复用自 run_preprocessing.py) ---

def create_subnetwork_data(df_paths, df_link, df_node):
    """构建子网络基础数据"""
    all_links_in_paths = set()
    for path_set in df_paths['path_links_set']:
        all_links_in_paths.update(path_set)
    
    df_link_sub = df_link[df_link['link_id'].isin(all_links_in_paths)].copy().reset_index(drop=True)
    all_nodes_in_links = set(df_link_sub['u_node_id']).union(set(df_link_sub['v_node_id']))
    df_node_sub = df_node[df_node['node_id'].isin(all_nodes_in_links)].copy().reset_index(drop=True)
    df_candidate_nodes_sub = df_node_sub[df_node_sub['node_id'].astype(str).str.len() >= 8].copy()

    return {
        "df_path_sub": df_paths,
        "df_link_sub": df_link_sub,
        "df_node_sub": df_node_sub,
        "df_candidate_nodes_sub": df_candidate_nodes_sub
    }

def prepare_dynamic_params(cfg, link_id_to_idx, num_links, current_k):
    """
    [动态参数生成] 
    针对特定的 K 值，提取分时段路径并构建关联矩阵。
    """
    link_uv_map = trajectory.load_link_file_map(cfg.LINK_FILE)
    paths_by_period = {}
    inc_matrix_by_period = {}
    
    for period_name, dir_path in cfg.TRAJ_DIRS.items():
        # 提取 Top-K
        df_period = trajectory.extract_top_paths_from_dir(
            dir_path, link_uv_map, current_k, cfg.MIN_PATH_LENGTH
        )
        # 重置索引，防止稀疏矩阵越界
        df_period = df_period.reset_index(drop=True)
        paths_by_period[period_name] = df_period
        
        # 构建矩阵
        rows, cols, data = [], [], []
        for r_idx, row in df_period.iterrows():
            for lid in row['path_links_set']:
                if lid in link_id_to_idx:
                    rows.append(r_idx)
                    cols.append(link_id_to_idx[lid])
                    data.append(1)
        
        inc_mat = scipy.sparse.csr_matrix(
            (data, (rows, cols)), 
            shape=(len(df_period), num_links)
        )
        inc_matrix_by_period[period_name] = inc_mat
        
    return {
        "paths_by_period": paths_by_period,
        "inc_matrix_by_period": inc_matrix_by_period
    }

def generate_bundle_for_scale(k, cfg, df_link, df_node):
    """
    生成特定规模 K 的数据包
    """
    print(f"\n⚡ Generating Data Bundle for K={k} ...")
    
    # 1. 静态/并集路径提取 (定义物理网络范围)
    # 注意：这里我们强制不使用缓存 (use_cache=False)，因为我们要针对不同的 K 生成不同的并集
    df_unified_paths = trajectory.extract_paths_union(
        cfg.TRAJ_DIRS, cfg.LINK_FILE, top_k=k, min_length=cfg.MIN_PATH_LENGTH, use_cache=False
    )
    
    if df_unified_paths.empty:
        print(f"⚠️ Warning: No paths found for K={k}. Skipping.")
        return None

    # 2. 构建子网络
    sub_data = create_subnetwork_data(df_unified_paths, df_link, df_node)
    print(f"   [K={k}] Subnetwork: {len(df_unified_paths)} unique paths, {len(sub_data['df_link_sub'])} links.")
    
    # 3. 计算静态关联矩阵
    link_id_to_idx = {lid: i for i, lid in enumerate(sub_data['df_link_sub']['link_id'])}
    rows, cols, data = [], [], []
    for r_idx, row in sub_data['df_path_sub'].iterrows():
        for lid in row['path_links_set']:
            if lid in link_id_to_idx:
                rows.append(r_idx)
                cols.append(link_id_to_idx[lid])
                data.append(1)
    sub_incidence_matrix = scipy.sparse.csr_matrix(
        (data, (rows, cols)), 
        shape=(len(sub_data['df_path_sub']), len(sub_data['df_link_sub']))
    )

    # 4. 计算几何覆盖 (L_j)
    L_j = geometry.calculate_uav_coverage(
        sub_data['df_candidate_nodes_sub'], sub_data['df_link_sub'], sub_data['df_node_sub'], 
        cfg.UAV_FOV[0], cfg.UAV_FOV[1]
    )
    
    d_jpq = None
    print("Skipped static d_jpq (not needed for Dynamic Benchmarks).")

    # 6. 准备动态参数 (Per Period)
    dynamic_params = prepare_dynamic_params(cfg, link_id_to_idx, len(sub_data['df_link_sub']), k)

    # 7. 打包
    bundle = {
        "scale_k": k,
        "subnetwork_data": sub_data,
        "sub_incidence_matrix": sub_incidence_matrix,
        "L_j": L_j,
        "d_jpq": d_jpq,
        "dynamic_params": dynamic_params
    }
    
    return bundle

def main():
    cfg = Config()
    
    # 定义要生成的规模梯度
    # 建议包含：小规模调试，中规模基准，大规模压力测试，以及全量
    # 注意：2000+ 对应 Full
    scales = [50, 100, 200, 300, 500, 1000, 2500] 
    
    print(f"🚀 Starting Multi-Scale Data Generation")
    print(f"   Scales (Top-K): {scales}")
    
    # 加载基础路网 (只加载一次)
    try:
        df_link = pd.read_csv(cfg.LINK_FILE)
        df_node = pd.read_csv(cfg.NODE_FILE)
    except FileNotFoundError:
        print(f"❌ Critical Error: Base files not found.")
        return

    output_dir = os.path.join(cfg.PREPROCESSED_DIR, "scales")
    os.makedirs(output_dir, exist_ok=True)

    for k in scales:
        bundle = generate_bundle_for_scale(k, cfg, df_link, df_node)
        
        if bundle:
            filename = f"preprocessed_data_k{k}.pkl"
            save_path = os.path.join(output_dir, filename)
            with open(save_path, 'wb') as f:
                pickle.dump(bundle, f)
            print(f"   💾 Saved: {filename}")

    print("\n✅ All scales generated successfully.")

if __name__ == "__main__":
    main()