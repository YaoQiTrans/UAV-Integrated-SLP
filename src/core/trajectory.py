import ast
import os
import pickle
from typing import Dict, List, Optional, Sequence, Tuple, Union

import pandas as pd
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


PathSequence = Tuple[int, ...]
NodePair = Tuple[Union[int, str], Union[int, str]]


def _normalize_node_token(value):
    if isinstance(value, str):
        value = value.strip()
        try:
            numeric = float(value)
            if numeric.is_integer():
                return int(numeric)
            return numeric
        except ValueError:
            return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    return value


def parse_matchlink(value) -> Optional[NodePair]:
    if pd.isna(value):
        return None

    parsed = value
    if isinstance(value, str):
        try:
            parsed = ast.literal_eval(value)
        except (ValueError, SyntaxError):
            return None

    if not isinstance(parsed, (list, tuple)) or len(parsed) != 2:
        return None

    u, v = parsed
    return (_normalize_node_token(u), _normalize_node_token(v))


def load_link_file_map(link_file_path: str) -> Dict[Tuple[Union[int, str], Union[int, str]], int]:
    if not os.path.exists(link_file_path):
        print(f"Error: Link file not found at {link_file_path}")
        return {}

    df_link = pd.read_csv(link_file_path)
    return {
        tuple(sorted((_normalize_node_token(row.u_node_id), _normalize_node_token(row.v_node_id)))): row.link_id
        for _, row in df_link.iterrows()
    }


def reconstruct_path(
    df_traj: pd.DataFrame,
    link_uv_to_id_map: Dict[Tuple[Union[int, str], Union[int, str]], int],
    min_length: int = 2,
) -> Optional[PathSequence]:
    if df_traj.empty or "matchlink" not in df_traj.columns:
        return None

    ordered_links: List[int] = []
    for raw_pair in df_traj["matchlink"]:
        node_pair = parse_matchlink(raw_pair)
        if node_pair is None:
            continue

        link_id = link_uv_to_id_map.get(tuple(sorted(node_pair)))
        if link_id is None:
            continue

        if not ordered_links or ordered_links[-1] != link_id:
            ordered_links.append(link_id)

    if len(ordered_links) < min_length:
        return None
    return tuple(ordered_links)


def _paths_to_frame(path_counts: Dict[PathSequence, int]) -> pd.DataFrame:
    if not path_counts:
        return pd.DataFrame(columns=["path_links", "path_links_set", "flow_count"])

    records = []
    for path_links, flow_count in path_counts.items():
        records.append(
            {
                "path_links": path_links,
                "path_links_set": frozenset(path_links),
                "flow_count": flow_count,
            }
        )
    return pd.DataFrame(records)


def extract_top_paths_from_dir(
    traj_dir: str,
    link_uv_to_id_map: Dict[Tuple[Union[int, str], Union[int, str]], int],
    top_k: int = 200,
    min_length: int = 2,
) -> pd.DataFrame:
    if not os.path.isdir(traj_dir):
        print(f"Warning: Directory not found: {traj_dir}")
        return pd.DataFrame(columns=["path_links", "path_links_set", "flow_count"])

    traj_files = [f for f in os.listdir(traj_dir) if f.endswith(".csv")]
    if not traj_files:
        print(f"Warning: No CSV files found in {traj_dir}")
        return pd.DataFrame(columns=["path_links", "path_links_set", "flow_count"])

    path_counts: Dict[PathSequence, int] = {}
    valid_paths = 0
    desc = f"Processing {os.path.basename(traj_dir)}"

    for filename in tqdm(traj_files, desc=desc, leave=False):
        filepath = os.path.join(traj_dir, filename)
        try:
            df_traj = pd.read_csv(filepath)
        except Exception:
            continue

        path_links = reconstruct_path(df_traj, link_uv_to_id_map, min_length)
        if path_links is None:
            continue

        valid_paths += 1
        path_counts[path_links] = path_counts.get(path_links, 0) + 1

    print(f"  {os.path.basename(traj_dir)}: {len(traj_files)} files, {valid_paths} valid trajectories, {len(path_counts)} unique paths")

    df_paths = _paths_to_frame(path_counts)
    if df_paths.empty:
        return df_paths
    return df_paths.nlargest(min(top_k, len(df_paths)), "flow_count").reset_index(drop=True)


def extract_paths_union(
    traj_dirs: Dict[str, str],
    link_file_path: str,
    top_k: int = 200,
    min_length: int = 2,
    use_cache: bool = True,
) -> pd.DataFrame:
    cache_filename = f"paths_union_v2_top{top_k}_len{min_length}.pkl"
    cache_path = os.path.join(PREPROCESSED_DIR, cache_filename)

    if use_cache and os.path.exists(cache_path):
        print(f"Found cached path data: {cache_path}")
        try:
            with open(cache_path, "rb") as file_obj:
                df_paths = pickle.load(file_obj)
            print(f"Loaded {len(df_paths)} unique paths from cache.")
            return df_paths
        except Exception as exc:
            print(f"Cache load failed ({exc}), re-processing...")

    print(f"Starting Union Path Extraction (Top {top_k} per period)...")
    link_uv_to_id_map = load_link_file_map(link_file_path)
    if not link_uv_to_id_map:
        return pd.DataFrame(columns=["path_links", "path_links_set"])

    unique_paths = set()
    for period_name, directory in traj_dirs.items():
        print(f"Extracting paths from {period_name}...")
        df_period = extract_top_paths_from_dir(directory, link_uv_to_id_map, top_k, min_length)
        if df_period.empty:
            print(f"  {period_name}: no valid paths extracted")
            continue
        unique_paths.update(df_period["path_links"].tolist())

    df_paths = pd.DataFrame({"path_links": list(unique_paths)})
    if not df_paths.empty:
        df_paths["path_links_set"] = df_paths["path_links"].map(frozenset)

    print(f"Path Union Complete. Total unique paths: {len(df_paths)}")

    if use_cache and not df_paths.empty:
        try:
            with open(cache_path, "wb") as file_obj:
                pickle.dump(df_paths, file_obj)
            print(f"Saved paths to cache: {cache_path}")
        except Exception as exc:
            print(f"Cache save failed: {exc}")

    return df_paths.reset_index(drop=True)
