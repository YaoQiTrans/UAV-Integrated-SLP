# src/core/observability.py
# Calculate d_jpq (Distinguishability)
import numpy as np
import scipy.sparse
import itertools
from tqdm import tqdm

def calculate_path_distinguishability(candidate_nodes_df, df_path_sub, df_link_sub, L_j):
    """
    Returns: dict: {uav_node_id: scipy.sparse.csr_matrix}
    """
    print("Calculating Path Distinguishability (d_jpq)...")
    num_paths = len(df_path_sub)
    d_jpq = {}
    idx_to_link_id_map = {i: lid for i, lid in enumerate(df_link_sub['link_id'])}
    
    for _, uav_node in tqdm(candidate_nodes_df.iterrows(), total=len(candidate_nodes_df), desc="Computing d_jpq"):
        uav_id = uav_node['node_id']
        
        d_matrix = scipy.sparse.dok_matrix((num_paths, num_paths), dtype=np.int8)
        
        covered_indices = L_j.get(uav_id, [])
        if not covered_indices:
            d_jpq[uav_id] = d_matrix.tocsr()
            continue
            
        links_in_fov_ids = {idx_to_link_id_map[idx] for idx in covered_indices}
        
        traces = {}
        for r_idx, path_row in df_path_sub.iterrows():
            traces[r_idx] = path_row['path_links_set'].intersection(links_in_fov_ids)
            
        for r1, r2 in itertools.combinations(range(num_paths), 2):
            if traces[r1] != traces[r2]:
                d_matrix[r1, r2] = 1
                
        d_jpq[uav_id] = d_matrix.tocsr() 
        
    return d_jpq