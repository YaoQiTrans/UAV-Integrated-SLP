import os
import sys
import pickle
import pandas as pd
import scipy.sparse
from tqdm import tqdm

current_dir = os.path.dirname(os.path.abspath(__file__))
project_root = os.path.dirname(os.path.dirname(current_dir))
if project_root not in sys.path:
    sys.path.append(project_root)

from src.config import Config
from src.core import trajectory, geometry, observability

def create_subnetwork_data(df_paths, df_link, df_node):
    print("\n--- Building Subnetwork Data ---")
    all_links_in_paths = set()
    for path_set in df_paths['path_links_set']:
        all_links_in_paths.update(path_set)
    
    df_link_sub = df_link[df_link['link_id'].isin(all_links_in_paths)].copy().reset_index(drop=True)
    all_nodes_in_links = set(df_link_sub['u_node_id']).union(set(df_link_sub['v_node_id']))
    df_node_sub = df_node[df_node['node_id'].isin(all_nodes_in_links)].copy().reset_index(drop=True)
    df_candidate_nodes_sub = df_node_sub[df_node_sub['node_id'].astype(str).str.len() >= 8].copy()

    print(f"Subnetwork: {len(df_paths)} paths, {len(df_link_sub)} links, {len(df_candidate_nodes_sub)} candidate nodes.")
    return {
        "df_path_sub": df_paths,
        "df_link_sub": df_link_sub,
        "df_node_sub": df_node_sub,
        "df_candidate_nodes_sub": df_candidate_nodes_sub
    }

def prepare_dynamic_params(cfg, link_id_to_idx, num_links):
    print("\n--- Preparing Dynamic Parameters (Per Period) ---")
    
    from src.core.trajectory import extract_top_paths_from_dir, load_link_file_map
    
    link_uv_map = load_link_file_map(cfg.LINK_FILE)
    paths_by_period = {}
    inc_matrix_by_period = {}
    
    for period_name, dir_path in cfg.TRAJ_DIRS.items():
        print(f"   Processing period: {period_name}...")
        df_period = extract_top_paths_from_dir(dir_path, link_uv_map, cfg.NUM_TOP_PATHS, cfg.MIN_PATH_LENGTH)
        df_period = df_period.reset_index(drop=True)
        paths_by_period[period_name] = df_period
        
        # create Incidence Matrix
        rows, cols, data = [], [], []
        for r_idx, row in df_period.iterrows():
            for lid in row['path_links_set']:
                if lid in link_id_to_idx:
                    rows.append(r_idx)
                    cols.append(link_id_to_idx[lid])
                    data.append(1)
        
        # shape:(number of paths in this period, number of links)
        inc_mat = scipy.sparse.csr_matrix(
            (data, (rows, cols)), 
            shape=(len(df_period), num_links)
        )
        inc_matrix_by_period[period_name] = inc_mat
        
    return {
        "paths_by_period": paths_by_period,
        "inc_matrix_by_period": inc_matrix_by_period
    }

def main():
    cfg = Config()
    print(f"Loading base network data...")
    try:
        df_link = pd.read_csv(cfg.LINK_FILE)
        df_node = pd.read_csv(cfg.NODE_FILE)
    except FileNotFoundError:
        print(f"Critical Error: Base files not found.")
        return

    print("\n Extracting Union Paths (Static Baseline)...")
    path_pkl = os.path.join(cfg.PREPROCESSED_DIR, "paths_union_top200_len2.pkl")
    if os.path.exists(path_pkl):
        with open(path_pkl, 'rb') as f:
            df_unified_paths = pickle.load(f)
    else:
        print("   Generating paths from scratch...")
        df_unified_paths = trajectory.extract_paths_union(cfg.TRAJ_DIRS, cfg.LINK_FILE, cfg.NUM_TOP_PATHS)
    sub_data = create_subnetwork_data(df_unified_paths, df_link, df_node)
    
    print("\n Calculating Static Incidence Matrix...")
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

    L_j = geometry.calculate_uav_coverage(
        sub_data['df_candidate_nodes_sub'], sub_data['df_link_sub'], sub_data['df_node_sub'], 
        cfg.UAV_FOV[0], cfg.UAV_FOV[1]
    )
    
    d_jpq = observability.calculate_path_distinguishability(
        sub_data['df_candidate_nodes_sub'], sub_data['df_path_sub'], sub_data['df_link_sub'], L_j
    )

    dynamic_params = prepare_dynamic_params(cfg, link_id_to_idx, len(sub_data['df_link_sub']))

    final_bundle = {
        "subnetwork_data": sub_data,
        "sub_incidence_matrix": sub_incidence_matrix,
        "L_j": L_j,
        "d_jpq": d_jpq,
        "dynamic_params": dynamic_params
    }
    
    output_path = os.path.join(cfg.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    with open(output_path, 'wb') as f:
        pickle.dump(final_bundle, f)
    print(f"\n Full Bundle (Static + Dynamic) saved to:\n   {output_path}")

if __name__ == "__main__":
    main()