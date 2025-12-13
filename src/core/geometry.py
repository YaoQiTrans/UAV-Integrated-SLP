# src/core/geometry.py
# Calculate L_j (Coverage)
import pandas as pd

def calculate_uav_coverage(candidate_nodes_df, df_link_sub, df_node_sub, fov_width, fov_height):
    """
    Returns: dict: {uav_node_id: [link_indices_in_df_link_sub]}
    """
    print("Calculating UAV Coverage (L_j)...")
    link_id_to_idx_map = {lid: i for i, lid in enumerate(df_link_sub['link_id'])}
    node_id_to_coords = {
        row['node_id']: (row['x_coord'], row['y_coord']) 
        for _, row in df_node_sub.iterrows()
    }
    L_j = {}
    for _, uav_node in candidate_nodes_df.iterrows():
        uav_id = uav_node['node_id']
        u_x, u_y = uav_node['x_coord'], uav_node['y_coord']
        
        x_min, x_max = u_x - fov_width / 2, u_x + fov_width / 2
        y_min, y_max = u_y - fov_height / 2, u_y + fov_height / 2
        
        covered_indices = []
        for _, link in df_link_sub.iterrows():
            u_node_id = link['u_node_id']
            v_node_id = link['v_node_id']
            
            u_coords = node_id_to_coords.get(u_node_id)
            if u_coords and (x_min <= u_coords[0] <= x_max) and (y_min <= u_coords[1] <= y_max):
                covered_indices.append(link_id_to_idx_map[link['link_id']])
                continue 
            
            v_coords = node_id_to_coords.get(v_node_id)
            if v_coords and (x_min <= v_coords[0] <= x_max) and (y_min <= v_coords[1] <= y_max):
                covered_indices.append(link_id_to_idx_map[link['link_id']])
        
        L_j[uav_id] = covered_indices
        
    return L_j