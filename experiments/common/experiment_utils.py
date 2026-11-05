"""Shared solver variants, scenario builders and result utilities."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


from collections import Counter
import hashlib
import json
import math
import pickle
import gurobipy as gp
import numpy as np
from scipy.spatial.distance import cdist

from experiments.common.case_study_utils import json_safe, static_period_case as static_period_case
from src.config import Config as Config
from src.core.geometry import calculate_uav_coverage
from src.core.observability import build_uav_signatures, build_eta_matrix
from src.models.static_solver import StaticSolver
from src.models.static_over_horizon_solver import StaticOverHorizonSolver
from src.models.mp_agslm_solver import MPAGSLMSolver
from src.models.budget_mp_agslm_solver import BudgetMPAGSLMSolver

COSTS = {"avi": 1.0, "uav": 3.5, "dock": 1.3}
PERIOD = "period_1"
STATIC_BUNDLE = ROOT / "output/preprocessed/preprocessed_data_bundle.pkl"


def require_solution(result):
    if result.get("obj_val", result.get("objective_value")) is None:
        raise RuntimeError(
            "Solver returned no feasible solution: "
            + str(result.get("solver_status", result.get("status")))
        )


def match_parameters(saved, current, keys):
    for key in keys:
        if json_safe(saved.get(key)) != json_safe(current.get(key)):
            raise ValueError(
                f"Existing output uses different {key}; choose a separate output directory."
            )


def fingerprint(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def quality(model):
    bound = float(model.ObjBound)
    return {
        "objective_bound": bound if math.isfinite(bound) else None,
        "solution_count": int(model.SolCount),
        "max_constraint_violation": float(model.ConstrVio) if model.SolCount else None,
        "max_integrality_violation": float(model.IntVio) if model.SolCount else None,
    }


class StaticExperimentSolver(StaticSolver):

    def _extract_solution(self, **kwargs):
        return {**super()._extract_solution(**kwargs), **quality(kwargs["model"])}


class HorizonExperimentSolver(StaticOverHorizonSolver):

    def _extract_solution(self, **kwargs):
        return {**super()._extract_solution(**kwargs), **quality(kwargs["model"])}


class BudgetExperimentSolver(BudgetMPAGSLMSolver):

    def __init__(self, bundle, cfg, mode):
        super().__init__(bundle, cfg)
        self.mode = mode

    def _add_budget_observability_constraints(self, model, z, u, r):
        stats = super()._add_budget_observability_constraints(model, z, u, r)
        if self.mode == "uav_only":
            for var in z.values():
                var.UB = 0
        return stats

    def _extract_budget_solution(self, **kwargs):
        return {**super()._extract_budget_solution(**kwargs), **quality(kwargs["model"])}


def signatures(bundle, paths, av_links, hovers, ordered_ground=False):
    links = bundle["subnetwork_data"]["df_link_sub"].link_id.tolist()
    idx = {a: i for i, a in enumerate(links)}
    selected = {idx[a] for a in av_links}
    areas = [set(bundle["L_j"][j]) for j in sorted(hovers)]
    answer = []
    for path in paths:
        ground = (
            tuple((a for a in path if a in selected))
            if ordered_ground
            else tuple(sorted(set(path) & selected))
        )
        local = tuple((tuple((a for a in path if a in area)) for area in areas))
        answer.append((ground, local))
    return answer


def unique_nonempty(sigs):
    counts = Counter(sigs)
    return {i for i, s in enumerate(sigs) if (s[0] or any(s[1])) and counts[s] == 1}


class RestrictedMPSolver(MPAGSLMSolver):
    """Keep all original constraints and only fix the forbidden modality to zero."""

    def __init__(self, bundle, cfg, mode):
        super().__init__(bundle, cfg)
        self.mode = mode

    def _add_observability_constraints(self, model, z, u, rows_by_period):
        super()._add_observability_constraints(model, z, u, rows_by_period)
        if self.mode == "uav_only":
            for var in z.values():
                var.UB = 0

    def _add_dispatch_constraints(self, model, y, U, u, x):
        super()._add_dispatch_constraints(model, y, U, u, x)
        if self.mode == "avi_only":
            for variables in (y, U, u, x):
                for var in variables.values():
                    var.UB = 0

    def _extract_solution(self, **kwargs):
        model = kwargs["model"]
        result = super()._extract_solution(**kwargs)
        bound = float(model.ObjBound)
        result["objective_bound"] = bound if math.isfinite(bound) else None
        result["solution_count"] = int(model.SolCount)
        result["max_constraint_violation"] = float(model.ConstrVio) if model.SolCount else None
        result["max_integrality_violation"] = float(model.IntVio) if model.SolCount else None
        result["mode"] = self.mode
        return result


class WarmBudget(BudgetExperimentSolver):

    def __init__(self, bundle, cfg, mode, seed):
        super().__init__(bundle, cfg, mode)
        self.seed = seed

    def _add_dispatch_constraints(self, model, y, U, u, x):
        super()._add_dispatch_constraints(model, y, U, u, x)
        model.update()
        for var in model.getVars():
            var.Start = 0
        link_index = {a: i for i, a in enumerate(self.link_ids)}
        dock_index = {a: i for i, a in enumerate(self.dock_ids)}
        hover_index = {a: i for i, a in enumerate(self.hover_ids)}
        for a in self.seed["avi_deployment"]:
            model.getVarByName(f"z[{link_index[a]}]").Start = 1
        for d in self.seed["dock_deployment"]:
            y[dock_index[d]].Start = 1
        for d, size in self.seed["fleet_allocation"].items():
            U[dock_index[int(d)]].Start = size
        for t, period in enumerate(self.periods):
            for j in self.seed["uav_deployment"][period]:
                u[hover_index[j], t].Start = 1
            for c in self.seed["micro_cycles"][period]:
                x[dock_index[c["dock_id"]], hover_index[c["target_node"]], t].Start = 1
            for p in self.seed["observable_paths_by_period"][period]:
                model.getVarByName(f"r_{t}_{p}").Start = 1


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_bundle(path):
    with path.open("rb") as stream:
        return pickle.load(stream)


def infrastructure_bundle(base, radius, ratio=0.15, seed=42):
    bundle = dict(base)
    sub = dict(base["subnetwork_data"])
    hover = sub["df_candidate_nodes_sub"]
    n = round(len(hover) * ratio)
    docks = hover.sample(frac=1, random_state=seed).iloc[:n].copy()
    sub["df_dock_candidates"] = docks
    bundle["subnetwork_data"] = sub
    distances = cdist(docks[["x_coord", "y_coord"]], hover[["x_coord", "y_coord"]])
    hover_ids = hover.node_id.tolist()
    nd = {
        int(d): [int(hover_ids[j]) for j in np.where(distances[i] <= radius)[0]]
        for i, d in enumerate(docks.node_id)
    }
    bundle["N_d"] = nd
    bundle["D_j"] = {int(j): [d for d in nd if j in nd[d]] for j in hover_ids}
    return bundle


def make_fov_bundle(base, side):
    bundle = dict(base)
    sub = bundle["subnetwork_data"]
    hovers = sub["df_candidate_nodes_sub"]
    coverage = calculate_uav_coverage(hovers, sub["df_link_sub"], sub["df_node_sub"], side, side)
    signatures = build_uav_signatures(
        bundle["path_link_sequences_by_period"][PERIOD], hovers.node_id.tolist(), coverage
    )
    bundle["L_j"] = coverage
    bundle["uav_signatures_by_period"] = {PERIOD: signatures}
    bundle["eta_by_period"] = {PERIOD: build_eta_matrix(hovers.node_id.tolist(), signatures)}
    return bundle


def static_metrics(bundle, result, uav_cost):
    require_solution(result)
    avi, hovers = (result["avi_solution"], result["uav_solution"])
    lookup = {a: i for i, a in enumerate(bundle["subnetwork_data"]["df_link_sub"].link_id)}
    ground = {lookup[a] for a in avi}
    aerial = set().union(*(set(bundle["L_j"][j]) for j in hovers)) if hovers else set()
    return {
        "cost": result["obj_val"],
        "avi_count": len(avi),
        "uav_count": len(hovers),
        "status": result["solver_status"],
        "mip_gap": result["mip_gap"],
        "avi_links": len(ground),
        "uav_links": len(aerial),
        "overlap_links": len(ground & aerial),
        "observed_links_union": len(ground | aerial),
        "unique_paths": len(
            unique_nonempty(
                signatures(bundle, bundle["path_link_sequences_by_period"][PERIOD], avi, hovers)
            )
        ),
    }


def pathset_metrics(bundle: dict) -> dict:
    sequences_by_period = bundle["path_link_sequences_by_period"]
    periods = list(sequences_by_period.keys())
    path_sets = {
        period: {tuple(sequence) for sequence in sequences_by_period[period]} for period in periods
    }
    union_paths = set().union(*path_sets.values())
    counts = [len(path_sets[period]) for period in periods]
    mean_count = sum(counts) / len(counts)
    h_scale = (
        sum(((count - mean_count) ** 2 for count in counts)) / len(counts)
    ) ** 0.5 / mean_count
    pairwise_jaccards = []
    for idx, period_i in enumerate(periods):
        for period_j in periods[idx + 1 :]:
            set_i = path_sets[period_i]
            set_j = path_sets[period_j]
            pairwise_jaccards.append(len(set_i & set_j) / len(set_i | set_j))
    metrics = {
        "path_count_pattern": "/".join((str(count) for count in counts)),
        "h_comp": 1.0 - sum(pairwise_jaccards) / len(pairwise_jaccards),
        "h_scale": h_scale,
        "b_union_mean": len(union_paths) / mean_count,
        "b_union_max": len(union_paths) / max(counts),
    }
    for period, count in zip(periods, counts):
        metrics[f"num_paths_{period}"] = count
    return metrics
