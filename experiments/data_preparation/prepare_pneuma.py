from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import os
import pickle
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import scipy.sparse as sp
from scipy.spatial.distance import cdist


from src.config import Config
from src.core import geometry, observability, trajectory


def add_path_ids(df_paths: pd.DataFrame, prefix: str) -> pd.DataFrame:
    df_out = df_paths.copy().reset_index(drop=True)
    df_out.insert(0, "path_id", [f"{prefix}_{idx}" for idx in range(len(df_out))])
    return df_out


def create_subnetwork_data(
    df_paths: pd.DataFrame,
    df_link: pd.DataFrame,
    df_node: pd.DataFrame,
    dock_ratio: float,
) -> Dict[str, pd.DataFrame]:
    print("\n--- Building Subnetwork Data ---")

    all_links_in_paths = set()
    for path_links in df_paths["path_links"]:
        all_links_in_paths.update(path_links)

    df_link_sub = df_link[df_link["link_id"].isin(all_links_in_paths)].copy().reset_index(drop=True)
    all_nodes_in_links = set(df_link_sub["u_node_id"]).union(df_link_sub["v_node_id"])
    df_node_sub = df_node[df_node["node_id"].isin(all_nodes_in_links)].copy().reset_index(drop=True)

    df_hover_nodes = df_node_sub[df_node_sub["node_id"].astype(str).str.len() >= 8].copy()
    df_dock_candidates = df_hover_nodes.sample(frac=dock_ratio, random_state=42).copy()

    print(f"Subnetwork: {len(df_paths)} paths, {len(df_link_sub)} links.")
    print(
        f"Nodes: {len(df_hover_nodes)} hover candidates, "
        f"{len(df_dock_candidates)} dock candidates."
    )

    return {
        "df_path_sub": df_paths,
        "df_link_sub": df_link_sub,
        "df_node_sub": df_node_sub,
        "df_candidate_nodes_sub": df_hover_nodes,
        "df_dock_candidates": df_dock_candidates,
    }


def calculate_dock_coverage(
    hover_nodes_df: pd.DataFrame,
    dock_nodes_df: pd.DataFrame,
    service_radius: float,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    print(f"\n--- Calculating Dock Reachability (radius={service_radius}m) ---")

    hover_ids = hover_nodes_df["node_id"].tolist()
    dock_ids = dock_nodes_df["node_id"].tolist()

    hover_coords = hover_nodes_df[["x_coord", "y_coord"]].to_numpy()
    dock_coords = dock_nodes_df[["x_coord", "y_coord"]].to_numpy()
    dist_matrix = cdist(dock_coords, hover_coords, metric="euclidean")

    d_j = {hover_id: [] for hover_id in hover_ids}
    n_d = {dock_id: [] for dock_id in dock_ids}

    for dock_idx, dock_id in enumerate(dock_ids):
        reachable = np.where(dist_matrix[dock_idx] <= service_radius)[0]
        for hover_idx in reachable:
            hover_id = hover_ids[hover_idx]
            n_d[dock_id].append(hover_id)
            d_j[hover_id].append(dock_id)

    active_docks = sum(1 for hover_list in n_d.values() if hover_list)
    covered_hover_nodes = sum(1 for dock_list in d_j.values() if dock_list)
    print(f"Reachable docks with non-empty service region: {active_docks}/{len(dock_ids)}")
    print(f"Hover nodes covered by at least one dock: {covered_hover_nodes}/{len(hover_ids)}")

    return d_j, n_d


def build_path_link_incidence_matrix(
    path_link_sequences: Sequence[Tuple[int, ...]],
    num_links: int,
) -> sp.csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    data: List[int] = []

    for path_idx, path_links in enumerate(path_link_sequences):
        for link_idx in sorted(set(path_links)):
            rows.append(path_idx)
            cols.append(link_idx)
            data.append(1)

    return sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(path_link_sequences), num_links),
        dtype=np.int8,
    )


def prepare_period_data(
    cfg: Config,
    link_id_to_idx: Dict[int, int],
    hover_ids: Sequence[int],
    l_j: Dict[int, List[int]],
) -> Dict[str, object]:
    print("\n--- Preparing Period-Specific Data ---")
    link_uv_map = trajectory.load_link_file_map(cfg.LINK_FILE)

    period_frames: Dict[str, pd.DataFrame] = {}
    path_link_sequences_by_period: Dict[str, List[Tuple[int, ...]]] = {}
    inc_matrix_by_period: Dict[str, sp.csr_matrix] = {}
    uav_signatures_by_period: Dict[str, Dict[int, List[Tuple[int, ...]]]] = {}
    eta_by_period: Dict[str, sp.csr_matrix] = {}

    num_links = len(link_id_to_idx)

    for period_name, dir_path in cfg.TRAJ_DIRS.items():
        print(f"Processing period: {period_name}")
        df_period = trajectory.extract_top_paths_from_dir(
            dir_path,
            link_uv_map,
            cfg.NUM_TOP_PATHS,
            cfg.MIN_PATH_LENGTH,
        )
        df_period = add_path_ids(df_period, prefix=period_name)

        path_link_sequences = observability.build_path_link_sequences(df_period, link_id_to_idx)
        inc_matrix = build_path_link_incidence_matrix(path_link_sequences, num_links)
        uav_signatures = observability.build_uav_signatures(path_link_sequences, hover_ids, l_j)
        eta_matrix = observability.build_eta_matrix(hover_ids, uav_signatures)

        period_frames[period_name] = df_period
        path_link_sequences_by_period[period_name] = path_link_sequences
        inc_matrix_by_period[period_name] = inc_matrix
        uav_signatures_by_period[period_name] = uav_signatures
        eta_by_period[period_name] = eta_matrix

        print(
            f"  Paths={len(df_period)}, "
            f"IncShape={inc_matrix.shape}, "
            f"EtaShape={eta_matrix.shape}"
        )

    return {
        "period_frames": period_frames,
        "path_link_sequences_by_period": path_link_sequences_by_period,
        "inc_matrix_by_period": inc_matrix_by_period,
        "uav_signatures_by_period": uav_signatures_by_period,
        "eta_by_period": eta_by_period,
    }


def main() -> None:
    cfg = Config()

    print("Loading base network data...")
    try:
        df_link = pd.read_csv(cfg.LINK_FILE)
        df_node = pd.read_csv(cfg.NODE_FILE)
    except FileNotFoundError:
        print(f"Critical error: base files not found at {cfg.LINK_FILE} or {cfg.NODE_FILE}")
        return

    print("\n--- Extracting Union Paths ---")
    df_union_paths = trajectory.extract_paths_union(
        cfg.TRAJ_DIRS,
        cfg.LINK_FILE,
        top_k=cfg.NUM_TOP_PATHS,
        min_length=cfg.MIN_PATH_LENGTH,
        use_cache=True,
    )
    if df_union_paths.empty:
        print("Critical error: no union paths were generated.")
        return

    df_union_paths = add_path_ids(df_union_paths, prefix="union")
    sub_data = create_subnetwork_data(df_union_paths, df_link, df_node, cfg.DOCK_CANDIDATE_RATIO)

    link_id_to_idx = {
        link_id: idx for idx, link_id in enumerate(sub_data["df_link_sub"]["link_id"].tolist())
    }
    hover_ids = sub_data["df_candidate_nodes_sub"]["node_id"].tolist()
    dock_ids = sub_data["df_dock_candidates"]["node_id"].tolist()

    l_j = geometry.calculate_uav_coverage(
        sub_data["df_candidate_nodes_sub"],
        sub_data["df_link_sub"],
        sub_data["df_node_sub"],
        cfg.UAV_FOV[0],
        cfg.UAV_FOV[1],
    )

    union_path_link_sequences = observability.build_path_link_sequences(
        sub_data["df_path_sub"],
        link_id_to_idx,
    )
    incidence_matrix = build_path_link_incidence_matrix(
        union_path_link_sequences,
        len(sub_data["df_link_sub"]),
    )
    union_uav_signatures = observability.build_uav_signatures(
        union_path_link_sequences,
        hover_ids,
        l_j,
    )
    eta_matrix = observability.build_eta_matrix(hover_ids, union_uav_signatures)

    d_j, n_d = calculate_dock_coverage(
        sub_data["df_candidate_nodes_sub"],
        sub_data["df_dock_candidates"],
        cfg.DOCK_SERVICE_RADIUS,
    )

    period_data = prepare_period_data(
        cfg,
        link_id_to_idx,
        hover_ids,
        l_j,
    )

    final_bundle = {
        "subnetwork_data": sub_data,
        "incidence_matrix": incidence_matrix,
        "sub_incidence_matrix": incidence_matrix,
        "eta_matrix": eta_matrix,
        "inc_matrix_by_period": period_data["inc_matrix_by_period"],
        "eta_by_period": period_data["eta_by_period"],
        "path_link_sequences": union_path_link_sequences,
        "path_link_sequences_by_period": period_data["path_link_sequences_by_period"],
        "uav_signatures": union_uav_signatures,
        "uav_signatures_by_period": period_data["uav_signatures_by_period"],
        "candidate_uav_nodes": hover_ids,
        "hover_ids": hover_ids,
        "dock_ids": dock_ids,
        "L_j": l_j,
        "D_j": d_j,
        "N_d": n_d,
        "dynamic_params": {
            "period_frames": period_data["period_frames"],
            "inc_matrix_by_period": period_data["inc_matrix_by_period"],
            "eta_by_period": period_data["eta_by_period"],
            "path_link_sequences_by_period": period_data["path_link_sequences_by_period"],
            "uav_signatures_by_period": period_data["uav_signatures_by_period"],
        },
        "metadata": {
            "num_union_paths": int(incidence_matrix.shape[0]),
            "num_links": int(incidence_matrix.shape[1]),
            "num_hover_nodes": len(hover_ids),
            "num_docks": len(dock_ids),
            "periods": list(cfg.TRAJ_DIRS.keys()),
            "num_top_paths_per_period": cfg.NUM_TOP_PATHS,
            "min_path_length": cfg.MIN_PATH_LENGTH,
        },
    }

    output_path = os.path.join(cfg.PREPROCESSED_DIR, "preprocessed_data_bundle.pkl")
    with open(output_path, "wb") as file_obj:
        pickle.dump(final_bundle, file_obj)

    print("\n--- Preprocessing Complete ---")
    print(f"Bundle saved to: {output_path}")
    print(f"Union incidence shape: {incidence_matrix.shape}")
    print(f"Union eta shape: {eta_matrix.shape}")
    for period_name, inc_matrix_period in period_data["inc_matrix_by_period"].items():
        print(
            f"  {period_name}: incidence={inc_matrix_period.shape}, "
            f"eta={period_data['eta_by_period'][period_name].shape}"
        )


if __name__ == "__main__":
    main()
