# src/core/geometry.py
# 计算 $L_j$ (Coverage)：即给定一个无人机位置，它能覆盖哪些路段
import pandas as pd

def calculate_uav_coverage(candidate_nodes_df, df_link_sub, df_node_sub, fov_width, fov_height):
    """
    计算每个候选 UAV 节点的覆盖范围 L_j。
    
    Args:
        candidate_nodes_df: 候选 UAV 节点数据
        df_link_sub: 子网络路段数据
        df_node_sub: 子网络节点数据 (用于获取坐标)
        fov_width, fov_height: 无人机视野宽高
        
    Returns:
        dict: {uav_node_id: [link_indices_in_df_link_sub]}
    """
    print("📐 Calculating UAV Coverage (L_j)...")
    
    # 建立 Link ID 到 索引 的映射
    link_id_to_idx_map = {lid: i for i, lid in enumerate(df_link_sub['link_id'])}
    
    # 建立 Node ID 到 坐标 的映射
    node_id_to_coords = {
        row['node_id']: (row['x_coord'], row['y_coord']) 
        for _, row in df_node_sub.iterrows()
    }
    
    L_j = {}
    
    # 遍历每个候选 UAV 点
    for _, uav_node in candidate_nodes_df.iterrows():
        uav_id = uav_node['node_id']
        u_x, u_y = uav_node['x_coord'], uav_node['y_coord']
        
        # 计算 FOV 边界
        x_min, x_max = u_x - fov_width / 2, u_x + fov_width / 2
        y_min, y_max = u_y - fov_height / 2, u_y + fov_height / 2
        
        covered_indices = []
        
        # 检查每一条 Link 是否在 FOV 内 (只要有一个端点在范围内即视为覆盖)
        # 注意：这里可以优化性能，目前保持与原逻辑一致
        for _, link in df_link_sub.iterrows():
            u_node_id = link['u_node_id']
            v_node_id = link['v_node_id']
            
            # 检查 u 端点
            u_coords = node_id_to_coords.get(u_node_id)
            if u_coords and (x_min <= u_coords[0] <= x_max) and (y_min <= u_coords[1] <= y_max):
                covered_indices.append(link_id_to_idx_map[link['link_id']])
                continue # 如果 u 端点在，就不用检查 v 了
            
            # 检查 v 端点
            v_coords = node_id_to_coords.get(v_node_id)
            if v_coords and (x_min <= v_coords[0] <= x_max) and (y_min <= v_coords[1] <= y_max):
                covered_indices.append(link_id_to_idx_map[link['link_id']])
        
        L_j[uav_id] = covered_indices
        
    return L_j