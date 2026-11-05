# src/models/budget_mp_agslm_solver.py
from __future__ import annotations

import time
from typing import Any, Dict, Mapping, Optional, Tuple

import gurobipy as gp
from gurobipy import GRB
import scipy.sparse as sp

from src.models.mp_agslm_solver import MPAGSLMSolver, _status_to_string


class BudgetMPAGSLMSolver(MPAGSLMSolver):
    """
    Budget-Constrained MP-AGSLM.

    This model maximizes the number of observable path-period pairs under
    a fixed investment budget. A selected path-period pair is required to be
    covered and distinguishable from every other active path in the same period.

    The dock-dispatch and fleet-capacity constraints are inherited from
    MPAGSLMSolver. For the distinguishability layer, this implementation uses
    geometric filtering only and does not apply the logical sieve.
    """

    def solve(
        self,
        budget: float,
        output_flag: int = 1,
        solver_params: Optional[Mapping[str, Any]] = None,
    ) -> Dict[str, Any]:
        print(f"   [Solver] Initiating Budget-Constrained MP-AGSLM (B={budget:.4f})...")
        total_start = time.perf_counter()

        build_start = time.perf_counter()
        model = gp.Model("Budget_MP_AGSLM")
        model.Params.OutputFlag = int(output_flag)
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        model.Params.MIPGap = self.cfg.MIP_GAP
        applied_solver_params = self._apply_solver_params(model, solver_params)

        z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
        y = model.addVars(self.num_docks, vtype=GRB.BINARY, name="y")
        U = model.addVars(
            self.num_docks,
            vtype=GRB.INTEGER,
            lb=0,
            ub=self.fleet_limit,
            name="U",
        )
        u = model.addVars(self.num_hovers, len(self.periods), vtype=GRB.BINARY, name="u")

        r = {}
        for period_idx, period in enumerate(self.periods):
            num_paths = self.inc_by_period[period].shape[0]
            for path_idx in range(num_paths):
                r[period_idx, path_idx] = model.addVar(
                    vtype=GRB.BINARY,
                    name=f"r_{period_idx}_{path_idx}",
                )

        x = {}
        for period_idx in range(len(self.periods)):
            for dock_idx, hover_indices in self.reachable_hovers_by_dock.items():
                for hover_idx in hover_indices:
                    x[dock_idx, hover_idx, period_idx] = model.addVar(
                        vtype=GRB.BINARY,
                        name=f"x_{dock_idx}_{hover_idx}_{period_idx}",
                    )

        model.setObjective(gp.quicksum(r.values()), GRB.MAXIMIZE)

        obs_stats = self._add_budget_observability_constraints(model, z, u, r)
        self._add_dispatch_constraints(model, y, U, u, x)

        model.addConstr(
            self.cfg.COST_AVI * z.sum()
            + self.cfg.COST_DOCK * y.sum()
            + self.cfg.COST_UAV * U.sum()
            <= float(budget) + 1e-6,
            name="budget",
        )

        model_build_time = time.perf_counter() - build_start

        optimize_start = time.perf_counter()
        model.optimize()
        optimizer_time = time.perf_counter() - optimize_start
        total_time = time.perf_counter() - total_start

        return self._extract_budget_solution(
            model=model,
            z=z,
            y=y,
            U=U,
            u=u,
            x=x,
            r=r,
            budget=float(budget),
            observability_stats=obs_stats,
            model_build_time_sec=model_build_time,
            optimizer_time_sec=optimizer_time,
            total_time_sec=total_time,
            solver_params=applied_solver_params,
        )

    def _add_budget_observability_constraints(self, model, z, u, r) -> Dict[str, Dict[str, int]]:
        stats: Dict[str, Dict[str, int]] = {}

        for period_idx, period in enumerate(self.periods):
            num_paths = self.inc_by_period[period].shape[0]

            for path_idx, path_links in enumerate(self.path_link_sets_by_period[period]):
                hover_indices = self.path_hover_sets_by_period[period][path_idx]
                model.addConstr(
                    gp.quicksum(z[link_idx] for link_idx in path_links)
                    + gp.quicksum(u[hover_idx, period_idx] for hover_idx in hover_indices)
                    >= r[period_idx, path_idx],
                    name=f"bc_cov_{period}_{path_idx}",
                )

            geo_pairs = self._geometric_pairs(period)
            empty_pairs = 0
            dist_constraints = 0
            forbidden_paths = set()

            for pair_idx, (path_p, path_q) in enumerate(geo_pairs):
                actions = self._distinguishing_actions(period, path_p, path_q)

                if not actions:
                    empty_pairs += 1
                    forbidden_paths.add(path_p)
                    forbidden_paths.add(path_q)
                    continue

                expr = gp.LinExpr()
                for tag, idx in actions:
                    if tag == "l":
                        expr += z[int(idx)]
                    elif tag == "u":
                        expr += u[int(idx), period_idx]

                model.addConstr(expr >= r[period_idx, path_p], name=f"bc_dist_{period}_{pair_idx}_p")
                model.addConstr(expr >= r[period_idx, path_q], name=f"bc_dist_{period}_{pair_idx}_q")
                dist_constraints += 2

            for path_idx in sorted(forbidden_paths):
                model.addConstr(r[period_idx, path_idx] == 0, name=f"bc_forbid_{period}_{path_idx}")

            stats[period] = {
                "path_count": int(num_paths),
                "coverage_constraints": int(num_paths),
                "geometric_pair_count": int(len(geo_pairs)),
                "distinguishability_constraints": int(dist_constraints),
                "empty_pair_count": int(empty_pairs),
                "forbidden_path_count": int(len(forbidden_paths)),
            }

        return stats

    def _geometric_pairs(self, period: str) -> list[Tuple[int, int]]:
        interactions = self.inc_by_period[period] @ self.inc_by_period[period].T
        rows, cols = sp.triu(interactions, k=1).nonzero()
        return [(int(p), int(q)) for p, q in zip(rows, cols)]

    def _distinguishing_actions(self, period: str, path_p: int, path_q: int) -> set[Tuple[str, int]]:
        actions: set[Tuple[str, int]] = set()

        diff_links = self.path_link_sets_by_period[period][path_p].symmetric_difference(
            self.path_link_sets_by_period[period][path_q]
        )
        for link_idx in diff_links:
            actions.add(("l", int(link_idx)))

        relevant_hovers = self.path_hover_sets_by_period[period][path_p].union(
            self.path_hover_sets_by_period[period][path_q]
        )
        for hover_idx in relevant_hovers:
            hover_id = self.hover_ids[int(hover_idx)]
            sig_p = tuple(self.uav_signatures_by_period[period][hover_id][path_p])
            sig_q = tuple(self.uav_signatures_by_period[period][hover_id][path_q])
            if sig_p != sig_q:
                actions.add(("u", int(hover_idx)))

        return actions

    def _extract_budget_solution(
        self,
        *,
        model,
        z,
        y,
        U,
        u,
        x,
        r,
        budget: float,
        observability_stats: Mapping[str, Mapping[str, int]],
        model_build_time_sec: float,
        optimizer_time_sec: float,
        total_time_sec: float,
        solver_params: Mapping[str, Any],
    ) -> Dict[str, Any]:
        total_path_periods = int(sum(self.inc_by_period[p].shape[0] for p in self.periods))

        result: Dict[str, Any] = {
            "model": model.ModelName,
            "status": model.Status,
            "solver_status": _status_to_string(model.Status),
            "obj_val": None,
            "obj_bound": None,
            "mip_gap": None,
            "budget": float(budget),
            "budget_used": None,
            "budget_slack": None,
            "total_path_period_count": total_path_periods,
            "observable_path_period_count": 0,
            "observable_path_period_ratio": 0.0,
            "solve_time": total_time_sec,
            "solve_time_sec": model_build_time_sec + optimizer_time_sec,
            "total_time_sec": total_time_sec,
            "model_build_time_sec": model_build_time_sec,
            "optimizer_time_sec": optimizer_time_sec,
            "runtime_sec": float(getattr(model, "Runtime", optimizer_time_sec)),
            "node_count": float(getattr(model, "NodeCount", 0.0)),
            "solver_params": dict(solver_params),
            "observability_stats": {k: dict(v) for k, v in observability_stats.items()},
            "avi_deployment": [],
            "dock_deployment": [],
            "fleet_allocation": {},
            "uav_deployment": {period: [] for period in self.periods},
            "micro_cycles": {period: [] for period in self.periods},
            "observable_paths_by_period": {period: [] for period in self.periods},
            "cost_breakdown": {},
            "summary": {},
        }

        if model.SolCount == 0:
            return result

        result["obj_val"] = float(model.ObjVal)
        result["obj_bound"] = float(model.ObjBound)
        result["mip_gap"] = float(model.MIPGap)

        selected_link_indices = [idx for idx in range(self.num_links) if z[idx].X > 0.5]
        selected_dock_indices = [idx for idx in range(self.num_docks) if y[idx].X > 0.5]

        result["avi_deployment"] = [self.link_ids[idx] for idx in selected_link_indices]
        result["dock_deployment"] = [self.dock_ids[idx] for idx in selected_dock_indices]
        result["fleet_allocation"] = {
            self.dock_ids[idx]: int(round(U[idx].X))
            for idx in range(self.num_docks)
            if U[idx].X > 0.5
        }

        for period_idx, period in enumerate(self.periods):
            active_hovers = [idx for idx in range(self.num_hovers) if u[idx, period_idx].X > 0.5]
            result["uav_deployment"][period] = [self.hover_ids[idx] for idx in active_hovers]

            result["micro_cycles"][period] = [
                {"dock_id": self.dock_ids[dock_idx], "target_node": self.hover_ids[hover_idx]}
                for (dock_idx, hover_idx, x_period_idx), var in x.items()
                if x_period_idx == period_idx and var.X > 0.5
            ]

            num_paths = self.inc_by_period[period].shape[0]
            result["observable_paths_by_period"][period] = [
                path_idx for path_idx in range(num_paths) if r[period_idx, path_idx].X > 0.5
            ]

        avi_count = len(result["avi_deployment"])
        dock_count = len(result["dock_deployment"])
        fleet_size = int(sum(result["fleet_allocation"].values()))
        hover_union = {hover_id for hovers in result["uav_deployment"].values() for hover_id in hovers}
        total_hover_activations = int(sum(len(hovers) for hovers in result["uav_deployment"].values()))
        peak_active_hover_count = int(max((len(hovers) for hovers in result["uav_deployment"].values()), default=0))
        observable_count = int(sum(len(v) for v in result["observable_paths_by_period"].values()))

        budget_used = (
            avi_count * float(self.cfg.COST_AVI)
            + dock_count * float(self.cfg.COST_DOCK)
            + fleet_size * float(self.cfg.COST_UAV)
        )

        result["budget_used"] = float(budget_used)
        result["budget_slack"] = float(budget - budget_used)
        result["observable_path_period_count"] = observable_count
        result["observable_path_period_ratio"] = (
            observable_count / total_path_periods if total_path_periods else 0.0
        )

        result["cost_breakdown"] = {
            "avi_cost": float(avi_count * self.cfg.COST_AVI),
            "dock_cost": float(dock_count * self.cfg.COST_DOCK),
            "uav_cost": float(fleet_size * self.cfg.COST_UAV),
            "budget_used": float(budget_used),
        }

        result["summary"] = {
            "objective_value": float(result["obj_val"]),
            "objective_bound": float(result["obj_bound"]),
            "observable_path_period_count": observable_count,
            "observable_path_period_ratio": float(result["observable_path_period_ratio"]),
            "avi_count": avi_count,
            "dock_count": dock_count,
            "fleet_size": fleet_size,
            "selected_hover_count_union": len(hover_union),
            "peak_active_hover_count": peak_active_hover_count,
            "total_hover_activations": total_hover_activations,
            "dispatch_count_total": int(sum(len(cycles) for cycles in result["micro_cycles"].values())),
            "budget": float(budget),
            "budget_used": float(budget_used),
            "budget_slack": float(budget - budget_used),
            "solver_status": result["solver_status"],
            "mip_gap": result["mip_gap"],
            "solve_time_sec": total_time_sec,
        }
        return result