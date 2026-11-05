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


# ============================================================
# Scenario configuration
# ============================================================

CANDIDATE_POOL_K = 5000

BALANCED_K_VALUES = [200, 400, 600, 800, 1000]
DISTINCT_SHARES = [0.0, 0.25, 0.5]

SCENARIO_MANIFEST_NAME = "mp_preprocessing_scenario_manifest.csv"


def make_period_config(
    path_counts: Tuple[int, int, int], distinct_share: float
) -> Dict[str, Dict[str, int]]:
    periods = ["period_1", "period_2", "period_3"]
    period_config = {}

    for period, top_k in zip(periods, path_counts):
        distinct_quota = int(round(top_k * distinct_share))
        high_flow_quota = top_k - distinct_quota
        period_config[period] = {
            "top_k": int(top_k),
            "high_flow_quota": int(high_flow_quota),
            "distinct_quota": int(distinct_quota),
        }

    return period_config


def make_scenarios() -> List[Dict]:
    scenarios = []

    for k in BALANCED_K_VALUES:
        for share in DISTINCT_SHARES:
            share_pct = int(round(share * 100))
            scenarios.append(
                {
                    "scenario_name": f"balanced_k{k}_d{share_pct}",
                    "scenario_type": "balanced",
                    "path_counts": (k, k, k),
                    "distinct_share": share,
                    "period_config": make_period_config((k, k, k), share),
                }
            )

    return scenarios


SCENARIOS = make_scenarios()


# ============================================================
# Basic builders
# ============================================================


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
    used_links = set()
    for path_links in df_paths["path_links"]:
        used_links.update(path_links)

    df_link_sub = df_link[df_link["link_id"].isin(used_links)].copy().reset_index(drop=True)
    used_nodes = set(df_link_sub["u_node_id"]).union(df_link_sub["v_node_id"])
    df_node_sub = df_node[df_node["node_id"].isin(used_nodes)].copy().reset_index(drop=True)

    df_hover_nodes = (
        df_node_sub[df_node_sub["node_id"].astype(str).str.len() >= 8].copy().reset_index(drop=True)
    )
    df_dock_candidates = (
        df_hover_nodes.sample(frac=dock_ratio, random_state=42).copy().reset_index(drop=True)
    )

    print(f"Subnetwork: {len(df_paths)} union paths, {len(df_link_sub)} links")
    print(f"Hover candidates: {len(df_hover_nodes)}, dock candidates: {len(df_dock_candidates)}")

    return {
        "df_path_sub": df_paths,
        "df_link_sub": df_link_sub,
        "df_node_sub": df_node_sub,
        "df_candidate_nodes_sub": df_hover_nodes,
        "df_dock_candidates": df_dock_candidates,
    }


def build_path_link_incidence_matrix(
    path_link_sequences: Sequence[Tuple[int, ...]],
    num_links: int,
) -> sp.csr_matrix:
    rows, cols, data = [], [], []
    for path_idx, path_links in enumerate(path_link_sequences):
        for link_idx in sorted(set(path_links)):
            rows.append(path_idx)
            cols.append(link_idx)
            data.append(1)
    return sp.csr_matrix(
        (data, (rows, cols)), shape=(len(path_link_sequences), num_links), dtype=np.int8
    )


def calculate_dock_coverage(
    hover_nodes_df: pd.DataFrame,
    dock_nodes_df: pd.DataFrame,
    service_radius: float,
) -> Tuple[Dict[int, List[int]], Dict[int, List[int]]]:
    hover_ids = hover_nodes_df["node_id"].tolist()
    dock_ids = dock_nodes_df["node_id"].tolist()

    hover_coords = hover_nodes_df[["x_coord", "y_coord"]].to_numpy()
    dock_coords = dock_nodes_df[["x_coord", "y_coord"]].to_numpy()
    distance_matrix = cdist(dock_coords, hover_coords, metric="euclidean")

    d_j = {hover_id: [] for hover_id in hover_ids}
    n_d = {dock_id: [] for dock_id in dock_ids}

    for dock_idx, dock_id in enumerate(dock_ids):
        reachable_hover_indices = np.where(distance_matrix[dock_idx] <= service_radius)[0]
        for hover_idx in reachable_hover_indices:
            hover_id = hover_ids[hover_idx]
            n_d[dock_id].append(hover_id)
            d_j[hover_id].append(dock_id)

    return d_j, n_d


# ============================================================
# Path selection
# ============================================================


def path_key(path_links: Sequence[int]) -> Tuple[int, ...]:
    return tuple(path_links)


def select_heterogeneous_paths(
    period_frames_raw: Dict[str, pd.DataFrame],
    period_config: Dict[str, Dict[str, int]],
) -> Dict[str, pd.DataFrame]:
    selected_by_period: Dict[str, pd.DataFrame] = {}
    path_sets = {
        period: set(df["path_links"].map(path_key)) for period, df in period_frames_raw.items()
    }

    for period, df_raw in period_frames_raw.items():
        cfg_period = period_config[period]
        top_k = cfg_period["top_k"]
        high_flow_quota = cfg_period["high_flow_quota"]
        distinct_quota = cfg_period["distinct_quota"]

        other_sets = [path_sets[p] for p in period_frames_raw if p != period]

        df = df_raw.copy().reset_index(drop=True)
        df["path_key"] = df["path_links"].map(path_key)
        df["distinct_score"] = df["path_key"].map(
            lambda p: sum(1 for other_set in other_sets if p not in other_set)
        )

        high_flow = df.sort_values("flow_count", ascending=False).head(high_flow_quota).copy()
        high_flow["selection_group"] = "high_flow"

        remaining = df.drop(index=high_flow.index)
        distinct = (
            remaining.sort_values(["distinct_score", "flow_count"], ascending=[False, False])
            .head(distinct_quota)
            .copy()
        )
        distinct["selection_group"] = "period_distinct"

        selected = pd.concat([high_flow, distinct], ignore_index=True)
        if len(selected) < top_k:
            fill_count = top_k - len(selected)
            selected_keys = set(selected["path_key"])
            fill = (
                df[~df["path_key"].isin(selected_keys)]
                .sort_values("flow_count", ascending=False)
                .head(fill_count)
                .copy()
            )
            fill["selection_group"] = "fill"
            selected = pd.concat([selected, fill], ignore_index=True)

        selected = selected.head(top_k).drop(columns=["path_key"])
        selected_by_period[period] = add_path_ids(selected, prefix=period)
        print(
            f"{period}: selected {len(selected_by_period[period])} paths "
            f"({high_flow_quota} high-flow, {distinct_quota} period-distinct)"
        )

    return selected_by_period


def build_union_paths(selected_by_period: Dict[str, pd.DataFrame]) -> pd.DataFrame:
    seen = set()
    records = []
    for period in selected_by_period:
        for _, row in selected_by_period[period].iterrows():
            key = path_key(row["path_links"])
            if key in seen:
                continue
            seen.add(key)
            records.append(
                {
                    "path_links": key,
                    "path_links_set": frozenset(key),
                    "source_period": period,
                    "flow_count": int(row["flow_count"]),
                }
            )
    return add_path_ids(pd.DataFrame(records), prefix="union")


# ============================================================
# Diagnostics
# ============================================================


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    return len(a & b) / len(a | b)


def pathset_diagnostics(
    selected_by_period: Dict[str, pd.DataFrame],
    scenario: Dict,
) -> Dict:
    periods = list(selected_by_period.keys())
    sets = {
        period: set(df["path_links"].map(path_key)) for period, df in selected_by_period.items()
    }

    union_set = set().union(*sets.values())
    shared_all = set.intersection(*sets.values()) if sets else set()
    unique_to_one = {p for p in union_set if sum(p in sets[period] for period in periods) == 1}

    path_counts = np.array([len(sets[period]) for period in periods], dtype=float)
    pairwise_jaccards = []

    diagnostics = {
        "scenario": scenario["scenario_name"],
        "scenario_type": scenario["scenario_type"],
        "path_count_pattern": "/".join(str(k) for k in scenario["path_counts"]),
        "distinct_share": scenario["distinct_share"],
        "candidate_pool_k": CANDIDATE_POOL_K,
        "num_union_paths": len(union_set),
        "shared_by_all_periods_count": len(shared_all),
        "shared_by_all_periods_pct": len(shared_all) / len(union_set) if union_set else 0.0,
        "unique_to_one_period_count": len(unique_to_one),
        "unique_to_one_period_pct": len(unique_to_one) / len(union_set) if union_set else 0.0,
        "h_scale": float(path_counts.std() / path_counts.mean()),
        "b_union_mean": float(len(union_set) / path_counts.mean()),
        "b_union_max": float(len(union_set) / path_counts.max()),
    }

    for period in periods:
        cfg_period = scenario["period_config"][period]
        diagnostics[f"num_paths_{period}"] = int(path_counts[periods.index(period)])
        diagnostics[f"high_flow_quota_{period}"] = cfg_period["high_flow_quota"]
        diagnostics[f"distinct_quota_{period}"] = cfg_period["distinct_quota"]

    for i, period_i in enumerate(periods):
        for period_j in periods[i + 1 :]:
            value = jaccard(sets[period_i], sets[period_j])
            diagnostics[f"jaccard_{period_i}_{period_j}"] = value
            pairwise_jaccards.append(value)

    diagnostics["h_comp"] = float(1.0 - np.mean(pairwise_jaccards))
    return diagnostics


def write_diagnostics(
    selected_by_period: Dict[str, pd.DataFrame],
    output_dir: str,
    scenario: Dict,
) -> Dict:
    scenario_name = scenario["scenario_name"]
    diagnostics = pathset_diagnostics(selected_by_period, scenario)

    pd.DataFrame([diagnostics]).to_csv(
        os.path.join(output_dir, f"{scenario_name}_pathset_diagnostics.csv"),
        index=False,
    )

    selected_rows = []
    for period, df in selected_by_period.items():
        cols = ["path_id", "flow_count", "distinct_score", "selection_group", "path_links"]
        temp = df[cols].copy()
        temp.insert(0, "period", period)
        selected_rows.append(temp)

    pd.concat(selected_rows, ignore_index=True).to_csv(
        os.path.join(output_dir, f"{scenario_name}_selected_paths.csv"),
        index=False,
    )

    return diagnostics


# ============================================================
# Scenario builder
# ============================================================


def build_scenario_bundle(
    scenario: Dict,
    period_frames_raw: Dict[str, pd.DataFrame],
    df_link: pd.DataFrame,
    df_node: pd.DataFrame,
    cfg: Config,
) -> Dict:
    scenario_name = scenario["scenario_name"]
    period_config = scenario["period_config"]

    print(f"\n=== Scenario: {scenario_name} ===")
    print(f"Path counts: {scenario['path_counts']}, distinct share: {scenario['distinct_share']}")

    selected_by_period = select_heterogeneous_paths(period_frames_raw, period_config)
    df_union_paths = build_union_paths(selected_by_period)
    diagnostics = write_diagnostics(selected_by_period, cfg.PREPROCESSED_DIR, scenario)

    print("\n--- Building network and sensing data ---")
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

    union_sequences = observability.build_path_link_sequences(df_union_paths, link_id_to_idx)
    incidence_matrix = build_path_link_incidence_matrix(
        union_sequences, len(sub_data["df_link_sub"])
    )
    union_uav_signatures = observability.build_uav_signatures(union_sequences, hover_ids, l_j)
    eta_matrix = observability.build_eta_matrix(hover_ids, union_uav_signatures)

    d_j, n_d = calculate_dock_coverage(
        sub_data["df_candidate_nodes_sub"],
        sub_data["df_dock_candidates"],
        cfg.DOCK_SERVICE_RADIUS,
    )

    inc_by_period = {}
    eta_by_period = {}
    sequences_by_period = {}
    signatures_by_period = {}

    for period, df_period in selected_by_period.items():
        sequences = observability.build_path_link_sequences(df_period, link_id_to_idx)
        inc_matrix = build_path_link_incidence_matrix(sequences, len(sub_data["df_link_sub"]))
        signatures = observability.build_uav_signatures(sequences, hover_ids, l_j)
        eta = observability.build_eta_matrix(hover_ids, signatures)

        sequences_by_period[period] = sequences
        inc_by_period[period] = inc_matrix
        signatures_by_period[period] = signatures
        eta_by_period[period] = eta

        print(f"{period}: incidence={inc_matrix.shape}, eta={eta.shape}")

    final_bundle = {
        "subnetwork_data": sub_data,
        "incidence_matrix": incidence_matrix,
        "sub_incidence_matrix": incidence_matrix,
        "eta_matrix": eta_matrix,
        "inc_matrix_by_period": inc_by_period,
        "eta_by_period": eta_by_period,
        "path_link_sequences": union_sequences,
        "path_link_sequences_by_period": sequences_by_period,
        "uav_signatures": union_uav_signatures,
        "uav_signatures_by_period": signatures_by_period,
        "candidate_uav_nodes": hover_ids,
        "hover_ids": hover_ids,
        "dock_ids": dock_ids,
        "L_j": l_j,
        "D_j": d_j,
        "N_d": n_d,
        "dynamic_params": {
            "period_frames": selected_by_period,
            "inc_matrix_by_period": inc_by_period,
            "eta_by_period": eta_by_period,
            "path_link_sequences_by_period": sequences_by_period,
            "uav_signatures_by_period": signatures_by_period,
        },
        "metadata": {
            "scenario": scenario_name,
            "scenario_type": scenario["scenario_type"],
            "path_count_pattern": "/".join(str(k) for k in scenario["path_counts"]),
            "distinct_share": scenario["distinct_share"],
            "num_union_paths": int(incidence_matrix.shape[0]),
            "num_links": int(incidence_matrix.shape[1]),
            "num_hover_nodes": len(hover_ids),
            "num_docks": len(dock_ids),
            "periods": list(cfg.TRAJ_DIRS.keys()),
            "period_config": period_config,
            "candidate_pool_k": CANDIDATE_POOL_K,
            "pathset_diagnostics": diagnostics,
            "min_path_length": cfg.MIN_PATH_LENGTH,
        },
    }

    output_path = os.path.join(
        cfg.PREPROCESSED_DIR, f"preprocessed_data_bundle_{scenario_name}.pkl"
    )
    with open(output_path, "wb") as file_obj:
        pickle.dump(final_bundle, file_obj)

    print(f"Bundle saved to: {output_path}")
    print(f"Union incidence shape: {incidence_matrix.shape}")
    print(f"Union eta shape: {eta_matrix.shape}")

    return diagnostics


# ============================================================
# Main
# ============================================================


def main() -> None:
    cfg = Config()
    os.makedirs(cfg.PREPROCESSED_DIR, exist_ok=True)

    df_link = pd.read_csv(cfg.LINK_FILE)
    df_node = pd.read_csv(cfg.NODE_FILE)
    link_uv_map = trajectory.load_link_file_map(cfg.LINK_FILE)

    print("\n--- Scenario list ---")
    for scenario in SCENARIOS:
        print(
            f"{scenario['scenario_name']}: "
            f"K={scenario['path_counts']}, distinct_share={scenario['distinct_share']}"
        )

    print("\n--- Extracting candidate paths once ---")
    period_frames_raw = {
        period: trajectory.extract_top_paths_from_dir(
            traj_dir=traj_dir,
            link_uv_to_id_map=link_uv_map,
            top_k=CANDIDATE_POOL_K,
            min_length=cfg.MIN_PATH_LENGTH,
        )
        for period, traj_dir in cfg.TRAJ_DIRS.items()
    }

    manifest_rows = []
    for scenario in SCENARIOS:
        diagnostics = build_scenario_bundle(
            scenario=scenario,
            period_frames_raw=period_frames_raw,
            df_link=df_link,
            df_node=df_node,
            cfg=cfg,
        )
        manifest_rows.append(diagnostics)

    manifest_path = os.path.join(cfg.PREPROCESSED_DIR, SCENARIO_MANIFEST_NAME)
    pd.DataFrame(manifest_rows).to_csv(manifest_path, index=False)

    print("\n--- Multi-scenario preprocessing complete ---")
    print(f"Generated scenarios: {len(SCENARIOS)}")
    print(f"Scenario manifest saved to: {manifest_path}")


if __name__ == "__main__":
    main()
