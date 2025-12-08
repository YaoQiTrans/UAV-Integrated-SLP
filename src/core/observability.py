# src/core/observability.py
# 负责计算 $d_{jpq}$ (Distinguishability)：即在某个无人机位置下，哪两对路径是可以被区分的
import numpy as np
import scipy.sparse
import itertools
from tqdm import tqdm

def calculate_path_distinguishability(candidate_nodes_df, df_path_sub, df_link_sub, L_j):
    """
    计算路径区分度矩阵 d_jpq。
    
    Args:
        candidate_nodes_df: 候选 UAV 节点
        df_path_sub: 路径集合 DataFrame
        df_link_sub: 路段集合 DataFrame
        L_j: 也就是 calculate_uav_coverage 的输出结果
        
    Returns:
        dict: {uav_node_id: scipy.sparse.csr_matrix}
    """
    print("🔍 Calculating Path Distinguishability (d_jpq)...")
    
    num_paths = len(df_path_sub)
    d_jpq = {}
    
    # 辅助映射：从索引找回 Link ID
    idx_to_link_id_map = {i: lid for i, lid in enumerate(df_link_sub['link_id'])}
    
    for _, uav_node in tqdm(candidate_nodes_df.iterrows(), total=len(candidate_nodes_df), desc="Computing d_jpq"):
        uav_id = uav_node['node_id']
        
        # 初始化稀疏矩阵
        d_matrix = scipy.sparse.dok_matrix((num_paths, num_paths), dtype=np.int8)
        
        # 获取该 UAV 覆盖的 Link ID 集合
        covered_indices = L_j.get(uav_id, [])
        if not covered_indices:
            d_jpq[uav_id] = d_matrix.tocsr()
            continue
            
        links_in_fov_ids = {idx_to_link_id_map[idx] for idx in covered_indices}
        
        # 计算所有路径在该 UAV 视野下的 "Trace" (子路径)
        # Trace = 路径所有 Link 与 FOV 内 Link 的交集
        traces = {}
        for r_idx, path_row in df_path_sub.iterrows():
            # intersection 能够保留集合特性，用于判断是否相同
            traces[r_idx] = path_row['path_links_set'].intersection(links_in_fov_ids)
            
        # 核心逻辑：两两比较路径
        # 如果两条路径的 Trace 不一样，说明该 UAV 能区分它们 (d=1)
        for r1, r2 in itertools.combinations(range(num_paths), 2):
            if traces[r1] != traces[r2]:
                d_matrix[r1, r2] = 1
                
        d_jpq[uav_id] = d_matrix.tocsr() # 转为 CSR 格式节省内存
        
    return d_jpq