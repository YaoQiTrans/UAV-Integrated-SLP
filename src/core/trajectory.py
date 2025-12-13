import os
import pandas as pd
import ast
import pickle
from tqdm import tqdm

import sys
project_root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if project_root not in sys.path:
    sys.path.append(project_root)
try:
    from src.config import config
    PREPROCESSED_DIR = config.PREPROCESSED_DIR
except ImportError:
    PREPROCESSED_DIR = "."

def safe_str_to_list(s):
    try:
        return ast.literal_eval(s)
    except (ValueError, SyntaxError):
        return []

def load_link_file_map(link_file_path):
    """
    construct mapping (u, v) -> link_id
    undirected: A->B and B->A share the same ID
    """
    if not os.path.exists(link_file_path):
        print(f"Error: Link file not found at {link_file_path}")
        return {}
        
    try:
        df_link = pd.read_csv(link_file_path)
        # use tuple(sorted(...)) to ensure undirected matched
        link_uv_to_id_map = {
            tuple(sorted((row.u_node_id, row.v_node_id))): row.link_id 
            for _, row in df_link.iterrows()
        }
        return link_uv_to_id_map
    except Exception as e:
        print(f"Error reading link file: {e}")
        return {}

def reconstruct_path(df_traj, link_uv_to_id_map, min_length=2):
    if df_traj.empty or 'matchlink' not in df_traj.columns:
        return None
    
    node_pairs = [tuple(safe_str_to_list(l)) for l in df_traj['matchlink'] if safe_str_to_list(l)]
    
    link_ids = {link_uv_to_id_map.get(tuple(sorted(uv))) for uv in node_pairs}
    link_ids.discard(None)
    
    if len(link_ids) >= min_length:
        return frozenset(link_ids)
    return None

def extract_top_paths_from_dir(traj_dir, link_uv_to_id_map, top_k=200, min_length=2):
    if not os.path.isdir(traj_dir):
        print(f"Warning: Directory not found: {traj_dir}")
        return pd.DataFrame()

    path_counts = {}
    traj_files = [f for f in os.listdir(traj_dir) if f.endswith('.csv')]
    
    if not traj_files:
        return pd.DataFrame()

    desc = f"Processing {os.path.basename(traj_dir)}"
    for filename in tqdm(traj_files, desc=desc, leave=False):
        filepath = os.path.join(traj_dir, filename)
        try:
            df_traj = pd.read_csv(filepath)
            path_set = reconstruct_path(df_traj, link_uv_to_id_map, min_length)
            if path_set:
                path_counts[path_set] = path_counts.get(path_set, 0) + 1
        except Exception:
            continue
            
    path_list = [{'path_links_set': k, 'flow_count': v} for k, v in path_counts.items()]
    df_paths = pd.DataFrame(path_list)
    
    if df_paths.empty:
        return df_paths
        
    return df_paths.nlargest(min(top_k, len(df_paths)), 'flow_count')

def extract_paths_union(traj_dirs, link_file_path, top_k=200, min_length=2, use_cache=True):
    cache_filename = f"paths_union_top{top_k}_len{min_length}.pkl"
    cache_path = os.path.join(PREPROCESSED_DIR, cache_filename)
    
    if use_cache and os.path.exists(cache_path):
        print(f"Found cached path data: {cache_path}")
        try:
            with open(cache_path, 'rb') as f:
                df = pickle.load(f)
            print(f"Loaded {len(df)} unique paths from cache.")
            return df
        except Exception as e:
            print(f"Cache load failed ({e}), re-processing...")

    print(f"Starting Union Path Extraction (Top {top_k} per period)...")
    
    link_uv_to_id_map = load_link_file_map(link_file_path)
    if not link_uv_to_id_map:
        return pd.DataFrame()

    all_unique_paths = set()
    
    for period_name, directory in traj_dirs.items():
        df_period = extract_top_paths_from_dir(directory, link_uv_to_id_map, top_k, min_length)
        
        if not df_period.empty:
            for path_set in df_period['path_links_set']:
                all_unique_paths.add(path_set)
    final_df = pd.DataFrame([{'path_links_set': p} for p in all_unique_paths])
    
    print(f"Path Union Complete. Total unique paths: {len(final_df)}")
    
    if use_cache:
        try:
            with open(cache_path, 'wb') as f:
                pickle.dump(final_df, f)
            print(f"Saved paths to cache: {cache_path}")
        except Exception as e:
            print(f"Cache save failed: {e}")
            
    return final_df