"""Shared utilities for Section 6.3 case-study scripts.

Scope: this file only supports the bundle schema produced by the current
`run_preprocessing.py` for this paper. It intentionally avoids legacy schema
compatibility and generic solver abstractions.
"""

from __future__ import annotations


import json
import math
import os
import pickle
import re
from datetime import datetime
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import pandas as pd
import scipy.sparse as sp


# -----------------------------------------------------------------------------
# IO
# -----------------------------------------------------------------------------


def load_bundle(cfg: Any, bundle_filename: str = "preprocessed_data_bundle.pkl") -> Dict[str, Any]:
    bundle_path = os.path.join(cfg.PREPROCESSED_DIR, bundle_filename)
    with open(bundle_path, "rb") as file_obj:
        return pickle.load(file_obj)


def make_output_dir(cfg: Any, name: str) -> str:
    path = os.path.join(cfg.RESULTS_DIR, "case_study", name)
    os.makedirs(path, exist_ok=True)
    return path


def sanitize_tag(tag: str) -> str:
    return re.sub(r"[^A-Za-z0-9_-]+", "_", str(tag).strip()).strip("_")


def now() -> str:
    return datetime.now().isoformat(timespec="seconds")


def write_outputs(
    *,
    output_dir: str,
    stem: str,
    payload: Mapping[str, Any],
    tables: Mapping[str, pd.DataFrame],
) -> Dict[str, str]:
    """Write tables as CSV plus one JSON and one PKL payload."""
    paths: Dict[str, str] = {}

    for name, table in tables.items():
        csv_path = os.path.join(output_dir, f"{stem}_{name}.csv")
        table.to_csv(csv_path, index=False)
        paths[f"{name}_csv"] = csv_path

    json_path = os.path.join(output_dir, f"{stem}_payload.json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(json_safe(payload), f, indent=2, ensure_ascii=False)
    paths["json"] = json_path

    pkl_path = os.path.join(output_dir, f"{stem}_payload.pkl")
    with open(pkl_path, "wb") as f:
        pickle.dump(payload, f)
    paths["pkl"] = pkl_path

    return paths


# -----------------------------------------------------------------------------
# Small conversions
# -----------------------------------------------------------------------------


def to_csr(x: Any) -> sp.csr_matrix:
    return x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)


def finite_or_none(x: Any) -> Optional[float]:
    if x is None:
        return None
    if hasattr(x, "item"):
        x = x.item()
    return float(x) if isinstance(x, (int, float)) and math.isfinite(float(x)) else None


def norm_id(x: Any) -> Any:
    if hasattr(x, "item"):
        x = x.item()
    if isinstance(x, float) and x.is_integer():
        return int(x)
    return x


def json_safe(x: Any) -> Any:
    if isinstance(x, Mapping):
        return {str(k): json_safe(v) for k, v in x.items()}
    if isinstance(x, pd.DataFrame):
        return json_safe(x.to_dict(orient="records"))
    if isinstance(x, pd.Series):
        return json_safe(x.to_dict())
    if isinstance(x, (list, tuple)):
        return [json_safe(v) for v in x]
    if isinstance(x, (set, frozenset)):
        return [json_safe(v) for v in sorted(x, key=str)]
    if isinstance(x, float):
        return x if math.isfinite(x) else None
    if hasattr(x, "item"):
        return json_safe(x.item())
    if isinstance(x, pd.Timestamp):
        return x.isoformat()
    return x


def pct_saving(baseline: Any, candidate: Any) -> Optional[float]:
    b = finite_or_none(baseline)
    c = finite_or_none(candidate)
    if b in (None, 0) or c is None:
        return None
    return float((b - c) / b * 100.0)


def solver_status(result: Mapping[str, Any]) -> Any:
    return result.get("solver_status", result.get("status"))


# -----------------------------------------------------------------------------
# Bundle slices used by experiments
# -----------------------------------------------------------------------------


def static_period_case(bundle: Mapping[str, Any], period: str = "period_1") -> Dict[str, Any]:
    """Build input for static GSLM/ASLM/AGSLM on one period."""
    sub = bundle["subnetwork_data"]
    inc = to_csr(bundle["inc_matrix_by_period"][period])
    eta = to_csr(bundle["eta_by_period"][period])
    path_df = bundle["dynamic_params"]["period_frames"][period].copy()

    solver_data = {
        "sub_incidence_matrix": inc,
        "eta_matrix": eta,
        "uav_signatures": bundle["uav_signatures_by_period"][period],
        "path_link_sequences": bundle["path_link_sequences_by_period"][period],
        "L_j": bundle["L_j"],
        "df_link_sub": sub["df_link_sub"],
        "df_candidate_nodes_sub": sub["df_candidate_nodes_sub"],
        "df_node_sub": sub["df_node_sub"],
        "df_path_sub": path_df,
    }

    return {
        "scenario": f"period:{period}",
        "period": period,
        "incidence_matrix": inc,
        "eta_matrix": eta,
        "path_df": path_df,
        "solver_data": solver_data,
    }


def union_static_case(bundle: Mapping[str, Any]) -> Dict[str, Any]:
    """Build input for static-over-horizon on the union path set."""
    sub = bundle["subnetwork_data"]
    return {
        "scenario": "union_static",
        "incidence_matrix": to_csr(bundle["incidence_matrix"]),
        "eta_matrix": to_csr(bundle["eta_matrix"]),
        "path_df": sub["df_path_sub"].copy(),
        "solver_bundle": dict(bundle),
    }


def period_objects(
    bundle: Mapping[str, Any]
) -> Tuple[Dict[str, sp.csr_matrix], Dict[str, sp.csr_matrix], Dict[str, pd.DataFrame]]:
    inc = {p: to_csr(m) for p, m in bundle["inc_matrix_by_period"].items()}
    eta = {p: to_csr(m) for p, m in bundle["eta_by_period"].items()}
    frames = {p: df.copy() for p, df in bundle["dynamic_params"]["period_frames"].items()}
    return inc, eta, frames


# -----------------------------------------------------------------------------
# Summary rows
# -----------------------------------------------------------------------------


def static_record(
    scenario: str,
    model: str,
    result: Mapping[str, Any],
    cfg: Any,
    incidence_matrix: sp.csr_matrix,
) -> Dict[str, Any]:
    avi = int(result.get("avi_count", len(result.get("avi_solution", []))))
    uav = int(result.get("uav_count", len(result.get("uav_solution", []))))
    return {
        "scenario": scenario,
        "model": model,
        "status": solver_status(result),
        "status_code": result.get("status"),
        "total_cost": finite_or_none(result.get("obj_val")),
        "avi_count": avi,
        "uav_count": uav,
        "avi_investment": float(avi * cfg.COST_AVI),
        "uav_investment": float(uav * cfg.COST_UAV),
        "solve_time_sec": finite_or_none(result.get("solve_time_sec", result.get("solve_time"))),
        "row_preprocessing_time_sec": finite_or_none(result.get("row_preprocessing_time_sec")),
        "optimizer_time_sec": finite_or_none(result.get("optimizer_time_sec")),
        "mip_gap": finite_or_none(result.get("mip_gap")),
        "distinguishability_row_count": result.get("distinguishability_row_count"),
        "row_generation_mode": result.get("row_generation_mode"),
        "ground_model": result.get("ground_model"),
        "cerrone_raw_row_count": result.get("cerrone_raw_row_count"),
        "cerrone_reduced_row_count": result.get("cerrone_reduced_row_count"),
        "cerrone_pair_var_count": result.get("cerrone_pair_var_count"),
        "empty_distinguishability_row_count": result.get("empty_distinguishability_row_count"),
        "num_paths": int(incidence_matrix.shape[0]),
        "num_links": int(incidence_matrix.shape[1]),
        "cost_avi": float(cfg.COST_AVI),
        "cost_uav": float(cfg.COST_UAV),
        "selected_avi_links": list(result.get("avi_solution", [])),
        "selected_hover_nodes": list(result.get("uav_solution", [])),
    }


def add_static_savings(records: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    out = [dict(r) for r in records]
    costs = {r["model"]: r.get("total_cost") for r in out}
    for r in out:
        r["saving_vs_gslm_pct"] = pct_saving(costs.get("GSLM"), r.get("total_cost"))
        r["saving_vs_aslm_pct"] = pct_saving(costs.get("ASLM"), r.get("total_cost"))
    return out


def static_over_horizon_record(
    result: Mapping[str, Any], cfg: Any, union_path_count: int
) -> Dict[str, Any]:
    avi = int(result.get("avi_count", len(result.get("selected_avi_links", []))))
    dock = int(result.get("dock_count", len(result.get("selected_docks", []))))
    fleet = int(result.get("fleet_size", sum(result.get("fleet_size_by_dock", {}).values())))
    hover = int(result.get("hover_count", len(result.get("selected_hover_points", []))))
    total = finite_or_none(
        result.get("total_investment", result.get("objective_value", result.get("obj_val")))
    )

    return {
        "scenario": "union_static",
        "model": "StaticOverHorizon",
        "status": solver_status(result),
        "status_code": result.get("status"),
        "total_investment": total,
        "avi_count": avi,
        "dock_count": dock,
        "fleet_size": fleet,
        "selected_hover_count_union": hover,
        "peak_active_hover_count": hover,
        "total_hover_activations": hover,
        "dispatch_count_total": 0,
        "avi_investment": float(avi * cfg.COST_AVI),
        "dock_investment": float(dock * cfg.COST_DOCK),
        "uav_investment": float(fleet * cfg.COST_UAV),
        "solve_time_sec": finite_or_none(
            result.get("solve_time_sec", result.get("runtime", result.get("solve_time")))
        ),
        "row_preprocessing_time_sec": finite_or_none(result.get("row_preprocessing_time_sec")),
        "optimizer_time_sec": finite_or_none(result.get("optimizer_time_sec")),
        "mip_gap": finite_or_none(result.get("mip_gap")),
        "distinguishability_row_count": result.get("distinguishability_row_count"),
        "union_path_count": int(union_path_count),
        "cost_avi": float(cfg.COST_AVI),
        "cost_dock": float(cfg.COST_DOCK),
        "cost_uav": float(cfg.COST_UAV),
    }


def mp_period_summary(
    result: Mapping[str, Any], inc_by_period: Mapping[str, sp.csr_matrix]
) -> pd.DataFrame:
    rows = []
    for period, inc in inc_by_period.items():
        active = list(result.get("uav_deployment", {}).get(period, []))
        cycles = list(result.get("micro_cycles", {}).get(period, []))
        rows.append(
            {
                "period": period,
                "path_count": int(inc.shape[0]),
                "active_hover_count": len(active),
                "dispatch_count": len(cycles),
                "active_hover_nodes": active,
            }
        )
    return pd.DataFrame(rows)


def mp_record(
    result: Mapping[str, Any],
    cfg: Any,
    inc_by_period: Mapping[str, sp.csr_matrix],
    union_path_count: int,
) -> Dict[str, Any]:
    period_summary = mp_period_summary(result, inc_by_period)
    fleet = int(sum(int(v) for v in result.get("fleet_allocation", {}).values()))
    avi = len(result.get("avi_deployment", []))
    dock = len(result.get("dock_deployment", []))
    hover_union = {norm_id(j) for nodes in result.get("uav_deployment", {}).values() for j in nodes}
    cb = result.get("cost_breakdown", {})

    return {
        "scenario": "full_horizon",
        "model": "MP-AGSLM",
        "status": solver_status(result),
        "status_code": result.get("status"),
        "total_investment": finite_or_none(result.get("obj_val")),
        "avi_count": avi,
        "dock_count": dock,
        "fleet_size": fleet,
        "selected_hover_count_union": len(hover_union),
        "peak_active_hover_count": (
            int(period_summary["active_hover_count"].max()) if not period_summary.empty else 0
        ),
        "total_hover_activations": (
            int(period_summary["active_hover_count"].sum()) if not period_summary.empty else 0
        ),
        "dispatch_count_total": (
            int(period_summary["dispatch_count"].sum()) if not period_summary.empty else 0
        ),
        "avi_investment": finite_or_none(cb.get("avi_cost")) or float(avi * cfg.COST_AVI),
        "dock_investment": finite_or_none(cb.get("dock_cost")) or float(dock * cfg.COST_DOCK),
        "uav_investment": finite_or_none(cb.get("uav_cost")) or float(fleet * cfg.COST_UAV),
        "solve_time_sec": finite_or_none(result.get("solve_time_sec", result.get("solve_time"))),
        "row_preprocessing_time_sec": finite_or_none(result.get("row_preprocessing_time_sec")),
        "optimizer_time_sec": finite_or_none(result.get("optimizer_time_sec")),
        "mip_gap": finite_or_none(result.get("mip_gap")),
        "distinguishability_row_count": result.get("distinguishability_row_count"),
        "num_periods": len(inc_by_period),
        "union_path_count": int(union_path_count),
        "period_path_count_total": int(sum(m.shape[0] for m in inc_by_period.values())),
        "cost_avi": float(cfg.COST_AVI),
        "cost_dock": float(cfg.COST_DOCK),
        "cost_uav": float(cfg.COST_UAV),
    }


def add_dynamic_saving(
    static_row: Dict[str, Any], mp_row: Dict[str, Any]
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    s = dict(static_row)
    m = dict(mp_row)
    s["investment_saving_vs_static_pct"] = 0.0
    m["investment_saving_vs_static_pct"] = pct_saving(
        s.get("total_investment"), m.get("total_investment")
    )
    return s, m


# -----------------------------------------------------------------------------
# Layout tables
# -----------------------------------------------------------------------------


def node_xy(df_nodes: pd.DataFrame) -> Dict[Any, Tuple[Optional[float], Optional[float]]]:
    return {
        norm_id(r["node_id"]): (finite_or_none(r.get("x_coord")), finite_or_none(r.get("y_coord")))
        for _, r in df_nodes.iterrows()
    }


def link_geometry(df_links: pd.DataFrame, df_nodes: pd.DataFrame) -> pd.DataFrame:
    xy = node_xy(df_nodes)
    out = df_links.copy()
    out["u_x_coord"] = out["u_node_id"].map(lambda v: xy.get(norm_id(v), (None, None))[0])
    out["u_y_coord"] = out["u_node_id"].map(lambda v: xy.get(norm_id(v), (None, None))[1])
    out["v_x_coord"] = out["v_node_id"].map(lambda v: xy.get(norm_id(v), (None, None))[0])
    out["v_y_coord"] = out["v_node_id"].map(lambda v: xy.get(norm_id(v), (None, None))[1])
    out["mid_x_coord"] = (out["u_x_coord"] + out["v_x_coord"]) / 2.0
    out["mid_y_coord"] = (out["u_y_coord"] + out["v_y_coord"]) / 2.0
    return out


def static_layers(
    *,
    bundle: Mapping[str, Any],
    incidence_matrix: sp.csr_matrix,
    eta_matrix: sp.csr_matrix,
    path_df: pd.DataFrame,
    solution: Mapping[str, Any],
    scenario: str,
) -> Dict[str, pd.DataFrame]:
    sub = bundle["subnetwork_data"]
    selected_avi = {norm_id(x) for x in solution.get("avi_solution", [])}
    selected_hover = {norm_id(x) for x in solution.get("uav_solution", [])}

    links = link_geometry(sub["df_link_sub"], sub["df_node_sub"])
    links["is_selected_avi"] = links["link_id"].map(lambda x: norm_id(x) in selected_avi)
    links["active_path_touch_count"] = [int(v) for v in incidence_matrix.sum(axis=0).A1]
    links["is_in_active_paths"] = links["active_path_touch_count"] > 0

    hover = sub["df_candidate_nodes_sub"].copy()
    hover["is_selected_hover"] = hover["node_id"].map(lambda x: norm_id(x) in selected_hover)
    hover["covered_active_path_count"] = [int(v) for v in eta_matrix.sum(axis=1).A1]
    hover["covers_any_active_path"] = hover["covered_active_path_count"] > 0

    return {
        "links": links,
        "hover_nodes": hover,
        "paths": build_path_layer(path_df, incidence_matrix, scenario),
    }


def mp_layers(
    *,
    bundle: Mapping[str, Any],
    result: Mapping[str, Any],
    inc_by_period: Mapping[str, sp.csr_matrix],
    eta_by_period: Mapping[str, sp.csr_matrix],
    path_frames: Mapping[str, pd.DataFrame],
) -> Dict[str, pd.DataFrame]:
    sub = bundle["subnetwork_data"]
    selected_avi = {norm_id(x) for x in result.get("avi_deployment", [])}

    links = link_geometry(sub["df_link_sub"], sub["df_node_sub"])
    links["is_selected_avi"] = links["link_id"].map(lambda x: norm_id(x) in selected_avi)
    union_counts = sum(m.sum(axis=0).A1 for m in inc_by_period.values())
    links["active_path_touch_count_union"] = [int(v) for v in union_counts]
    for period, inc in inc_by_period.items():
        links[f"active_path_touch_count_{period}"] = [int(v) for v in inc.sum(axis=0).A1]

    docks = build_dock_layer(sub["df_dock_candidates"], bundle["N_d"], result)
    hover = build_mp_hover_layer(sub["df_candidate_nodes_sub"], eta_by_period, result)
    dispatches = build_dispatch_layer(
        result, sub["df_dock_candidates"], sub["df_candidate_nodes_sub"]
    )
    paths = pd.concat(
        [
            build_path_layer(path_frames[p], inc, p).assign(period=p)
            for p, inc in inc_by_period.items()
        ],
        ignore_index=True,
    )

    return {
        "links": links,
        "docks": docks,
        "hover_nodes": hover,
        "dispatches": dispatches,
        "paths": paths,
        "period_summary": mp_period_summary(result, inc_by_period),
    }


def build_path_layer(
    path_df: pd.DataFrame, incidence_matrix: sp.csr_matrix, scenario: str
) -> pd.DataFrame:
    inc = to_csr(incidence_matrix)
    out = path_df.copy().reset_index(drop=True)
    if out.empty:
        out = pd.DataFrame({"path_id": [f"{scenario}_{i}" for i in range(inc.shape[0])]})
    if "path_id" not in out.columns:
        out.insert(0, "path_id", [f"{scenario}_{i}" for i in range(len(out))])

    if "path_links" in out.columns:
        out["path_links_list"] = out["path_links"].map(
            lambda v: list(v) if isinstance(v, (list, tuple)) else []
        )
    else:
        out["path_links_list"] = [inc.getrow(i).indices.tolist() for i in range(inc.shape[0])]

    out["path_links_json"] = out["path_links_list"].map(lambda v: json.dumps(json_safe(v)))
    out["num_links"] = out["path_links_list"].map(len)
    out["path_order"] = list(range(len(out)))
    if "flow_count" not in out.columns:
        out["flow_count"] = None
    return out.drop(columns=["path_links_set"], errors="ignore")


def build_dock_layer(
    df_docks: pd.DataFrame, n_d: Mapping[Any, Sequence[Any]], result: Mapping[str, Any]
) -> pd.DataFrame:
    selected = {norm_id(x) for x in result.get("dock_deployment", [])}
    fleet = {norm_id(k): int(v) for k, v in result.get("fleet_allocation", {}).items()}
    dispatch_count: Dict[Any, int] = {}

    for cycles in result.get("micro_cycles", {}).values():
        for c in cycles:
            d = norm_id(c["dock_id"])
            dispatch_count[d] = dispatch_count.get(d, 0) + 1

    out = df_docks.copy()
    out["is_selected_dock"] = out["node_id"].map(lambda x: norm_id(x) in selected)
    out["fleet_size"] = out["node_id"].map(lambda x: fleet.get(norm_id(x), 0))
    out["reachable_hover_count"] = out["node_id"].map(lambda x: len(n_d.get(norm_id(x), [])))
    out["dispatch_count_total"] = out["node_id"].map(lambda x: dispatch_count.get(norm_id(x), 0))
    return out


def build_mp_hover_layer(
    df_hover: pd.DataFrame, eta_by_period: Mapping[str, sp.csr_matrix], result: Mapping[str, Any]
) -> pd.DataFrame:
    active = {p: {norm_id(x) for x in xs} for p, xs in result.get("uav_deployment", {}).items()}
    active_union = set().union(*active.values()) if active else set()

    out = df_hover.copy()
    out["is_selected_in_any_period"] = out["node_id"].map(lambda x: norm_id(x) in active_union)
    out["active_period_count"] = out["node_id"].map(
        lambda x: sum(norm_id(x) in s for s in active.values())
    )
    for period, eta in eta_by_period.items():
        out[f"is_active_{period}"] = out["node_id"].map(
            lambda x: norm_id(x) in active.get(period, set())
        )
        out[f"covered_path_count_{period}"] = [int(v) for v in eta.sum(axis=1).A1]
    return out


def build_dispatch_layer(
    result: Mapping[str, Any], df_docks: pd.DataFrame, df_hover: pd.DataFrame
) -> pd.DataFrame:
    dock_xy = node_xy(df_docks)
    hover_xy = node_xy(df_hover)
    rows = []
    for period, cycles in result.get("micro_cycles", {}).items():
        for order, c in enumerate(cycles):
            d = norm_id(c["dock_id"])
            h = norm_id(c["target_node"])
            dx, dy = dock_xy.get(d, (None, None))
            hx, hy = hover_xy.get(h, (None, None))
            rows.append(
                {
                    "period": period,
                    "dispatch_order": order,
                    "dock_id": d,
                    "hover_node_id": h,
                    "dock_x_coord": dx,
                    "dock_y_coord": dy,
                    "hover_x_coord": hx,
                    "hover_y_coord": hy,
                }
            )
    return pd.DataFrame(rows)
