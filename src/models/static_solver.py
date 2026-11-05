import time
from itertools import combinations
from typing import Any, Dict, Iterable, Mapping, Optional, Sequence, Tuple

import gurobipy as gp
from gurobipy import GRB
import scipy.sparse as sp

from src.algorithms.constraint_reduction import ConstraintReducer


Action = Tuple[str, Any]
ConstraintRow = frozenset[Action]

STATUS = {
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.INTERRUPTED: "INTERRUPTED",
    GRB.UNBOUNDED: "UNBOUNDED",
}


class StaticSolver:
    """Static models for the Section 6.3 case study.

    GSLM is the Cerrone-style ordered vehicle-ID model. ASLM and AGSLM use
    the current UAV signature/HCRA formulation.
    """

    def __init__(self, data: Mapping[str, Any], config: Any):
        self.cfg = config
        self.inc_matrix = self._csr(data["sub_incidence_matrix"])
        self.eta_matrix = self._csr(data["eta_matrix"])
        self.uav_signatures = data["uav_signatures"]
        self.path_link_sequences = [tuple(int(a) for a in seq) for seq in data["path_link_sequences"]]

        self.df_link = data["df_link_sub"]
        self.df_hover = data["df_candidate_nodes_sub"]
        self.hover_ids = self.df_hover["node_id"].tolist()

        self.num_paths, self.num_links = self.inc_matrix.shape
        self.num_hovers = len(self.hover_ids)

        if len(self.path_link_sequences) != self.num_paths:
            raise ValueError("path_link_sequences length must equal number of paths.")
        if self.eta_matrix.shape != (self.num_hovers, self.num_paths):
            raise ValueError(
                "eta_matrix must have shape (num_hover_nodes, num_paths). "
                f"Expected {(self.num_hovers, self.num_paths)}, got {self.eta_matrix.shape}."
            )

        self.path_link_sets = [set(seq) for seq in self.path_link_sequences]
        eta_by_path = self.eta_matrix.transpose().tocsr()
        self.path_hover_sets = [set(eta_by_path.getrow(p).indices) for p in range(self.num_paths)]

    @staticmethod
    def _csr(x: Any) -> sp.csr_matrix:
        return x.tocsr() if sp.issparse(x) else sp.csr_matrix(x)

    def solve(
        self,
        model_type: str = "AGSLM",
        use_sieve: bool = True,
        distinguishability_constraints: Optional[Iterable[Iterable[tuple]]] = None,
        output_flag: int = 0,
        batch_size: int = 50000,
    ) -> Dict[str, Any]:
        model_type = model_type.upper()
        if model_type == "GSLM":
            return self._solve_cerrone_gslm(use_sieve=use_sieve, output_flag=output_flag)
        if model_type in {"ASLM", "AGSLM"}:
            return self._solve_signature_model(
                model_type=model_type,
                use_sieve=use_sieve,
                external_rows=distinguishability_constraints,
                output_flag=output_flag,
                batch_size=batch_size,
            )
        raise ValueError(f"Unsupported model_type: {model_type}")

    def _solve_cerrone_gslm(self, *, use_sieve: bool, output_flag: int) -> Dict[str, Any]:
        print("   [StaticSolver] Solving GSLM (Cerrone ordered scanning)...")
        total_start = time.perf_counter()

        row_start = time.perf_counter()
        rows, row_stats = self._cerrone_rows(use_sieve=use_sieve)
        row_time = time.perf_counter() - row_start

        build_start = time.perf_counter()
        model = gp.Model("GSLM")
        model.Params.OutputFlag = int(output_flag)
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        model.Params.MIPGap = self.cfg.MIP_GAP

        z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
        link_pairs = sorted({action[1] for row in rows for action in row if action[0] == "p"})
        y = {pair: model.addVar(vtype=GRB.BINARY, name=f"y_{pair[0]}_{pair[1]}") for pair in link_pairs}

        model.setObjective(self.cfg.COST_AVI * z.sum(), GRB.MINIMIZE)

        for p, links in enumerate(self.path_link_sets):
            model.addConstr(gp.quicksum(z[a] for a in links) >= 1, name=f"cover_{p}")

        for a, b in link_pairs:
            model.addConstr(y[(a, b)] <= z[a], name=f"pair_a_{a}_{b}")
            model.addConstr(y[(a, b)] <= z[b], name=f"pair_b_{a}_{b}")

        for r, row in enumerate(rows):
            expr = gp.LinExpr()
            for tag, idx in row:
                if tag == "l":
                    expr += z[int(idx)]
                elif tag == "p":
                    expr += y[idx]
            model.addConstr(expr >= 1, name=f"dist_{r}")

        build_time = time.perf_counter() - build_start
        opt_start = time.perf_counter()
        model.optimize()
        opt_time = time.perf_counter() - opt_start

        return self._extract_solution(
            model=model,
            z=z,
            u=None,
            model_type="GSLM",
            row_time=row_time,
            build_time=build_time,
            opt_time=opt_time,
            total_time=time.perf_counter() - total_start,
            row_generation_mode="cerrone_ordered_overlap_pairs" if use_sieve else "cerrone_ordered_all_pairs",
            extra={
                "ground_model": "cerrone_ordered_scanning",
                "distinguishability_row_count": row_stats["reduced_row_count"],
                "cerrone_raw_row_count": row_stats["raw_row_count"],
                "cerrone_reduced_row_count": row_stats["reduced_row_count"],
                "cerrone_pair_var_count": len(link_pairs),
                "empty_distinguishability_row_count": row_stats["empty_row_count"],
            },
        )

    def _cerrone_rows(self, *, use_sieve: bool) -> Tuple[Sequence[ConstraintRow], Dict[str, int]]:
        pair_iter = self._overlapping_path_pairs() if use_sieve else combinations(range(self.num_paths), 2)
        raw_rows = [self._cerrone_row(p, q) for p, q in pair_iter]
        empty_count = sum(1 for row in raw_rows if not row)
        reduced_rows = self._logical_sieve(raw_rows)
        return reduced_rows, {
            "raw_row_count": len(raw_rows),
            "reduced_row_count": len(reduced_rows),
            "empty_row_count": empty_count,
        }

    def _overlapping_path_pairs(self):
        rows, cols = sp.triu(self.inc_matrix @ self.inc_matrix.T, k=1).nonzero()
        return zip(rows.tolist(), cols.tolist())

    def _cerrone_row(self, p: int, q: int) -> ConstraintRow:
        links_p = self.path_link_sets[p]
        links_q = self.path_link_sets[q]
        actions: set[Action] = {("l", a) for a in links_p.symmetric_difference(links_q)}

        common = sorted(links_p & links_q)
        pos_p = self._first_positions(self.path_link_sequences[p])
        pos_q = self._first_positions(self.path_link_sequences[q])
        for a, b in combinations(common, 2):
            if (pos_p[a] < pos_p[b]) != (pos_q[a] < pos_q[b]):
                actions.add(("p", (a, b)))

        return frozenset(actions)

    @staticmethod
    def _first_positions(seq: Sequence[int]) -> Dict[int, int]:
        pos: Dict[int, int] = {}
        for k, a in enumerate(seq):
            pos.setdefault(int(a), k)
        return pos

    def _solve_signature_model(
        self,
        *,
        model_type: str,
        use_sieve: bool,
        external_rows: Optional[Iterable[Iterable[tuple]]],
        output_flag: int,
        batch_size: int,
    ) -> Dict[str, Any]:
        print(f"   [StaticSolver] Solving {model_type}...")
        total_start = time.perf_counter()

        row_start = time.perf_counter()
        rows = self._signature_rows(
            model_type=model_type,
            use_sieve=use_sieve,
            external_rows=external_rows,
            batch_size=batch_size,
        )
        row_time = time.perf_counter() - row_start

        build_start = time.perf_counter()
        model = gp.Model(model_type)
        model.Params.OutputFlag = int(output_flag)
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        model.Params.MIPGap = self.cfg.MIP_GAP

        z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z") if model_type == "AGSLM" else None
        u = model.addVars(self.num_hovers, vtype=GRB.BINARY, name="u")

        obj = self.cfg.COST_UAV * u.sum()
        if z is not None:
            obj += self.cfg.COST_AVI * z.sum()
        model.setObjective(obj, GRB.MINIMIZE)

        for p in range(self.num_paths):
            expr = gp.quicksum(u[j] for j in self.path_hover_sets[p])
            if z is not None:
                expr += gp.quicksum(z[a] for a in self.path_link_sets[p])
            model.addConstr(expr >= 1, name=f"cover_{p}")

        for r, row in enumerate(rows):
            expr = gp.LinExpr()
            for tag, idx in row:
                if tag == "u":
                    expr += u[int(idx)]
                elif tag == "l" and z is not None:
                    expr += z[int(idx)]
            model.addConstr(expr >= 1, name=f"dist_{r}")

        build_time = time.perf_counter() - build_start
        opt_start = time.perf_counter()
        model.optimize()
        opt_time = time.perf_counter() - opt_start

        return self._extract_solution(
            model=model,
            z=z,
            u=u,
            model_type=model_type,
            row_time=row_time,
            build_time=build_time,
            opt_time=opt_time,
            total_time=time.perf_counter() - total_start,
            row_generation_mode="hcra_geometric" if use_sieve else "all_pairs",
            extra={
                "ground_model": "unordered_link_incidence" if model_type == "AGSLM" else None,
                "distinguishability_row_count": len(rows),
                "used_external_distinguishability_rows": external_rows is not None,
            },
        )

    def _signature_rows(
        self,
        *,
        model_type: str,
        use_sieve: bool,
        external_rows: Optional[Iterable[Iterable[tuple]]],
        batch_size: int,
    ) -> Sequence[ConstraintRow]:
        allowed = {"u"} if model_type == "ASLM" else {"l", "u"}

        if external_rows is not None:
            rows = [frozenset((tag, int(idx)) for tag, idx in row if tag in allowed) for row in external_rows]
            return self._logical_sieve(rows)

        reducer = ConstraintReducer(
            inc_matrix=self.inc_matrix,
            candidate_nodes=self.hover_ids,
            uav_signatures=self.uav_signatures,
            path_link_sets=self.path_link_sets,
        )
        pair_iter = self._overlapping_path_pairs() if use_sieve else reducer.iter_all_pairs()
        raw_rows = reducer.generate_constraints_from_pairs(pair_iter, batch_size=batch_size, deduplicate=False)
        rows = [frozenset((tag, int(idx)) for tag, idx in row if tag in allowed) for row in raw_rows]
        return self._logical_sieve(rows)

    @staticmethod
    def _logical_sieve(rows: Sequence[ConstraintRow]) -> Sequence[ConstraintRow]:
        kept: list[ConstraintRow] = []
        for row in sorted(set(rows), key=len):
            if any(prev.issubset(row) for prev in kept):
                continue
            kept.append(row)
        return kept

    def _extract_solution(
        self,
        *,
        model: gp.Model,
        z: Optional[gp.tupledict],
        u: Optional[gp.tupledict],
        model_type: str,
        row_time: float,
        build_time: float,
        opt_time: float,
        total_time: float,
        row_generation_mode: str,
        extra: Mapping[str, Any],
    ) -> Dict[str, Any]:
        result: Dict[str, Any] = {
            "model_type": model_type,
            "status": model.status,
            "solver_status": STATUS.get(model.status, f"STATUS_{model.status}"),
            "obj_val": None,
            "avi_solution": [],
            "uav_solution": [],
            "avi_count": 0,
            "uav_count": 0,
            "cost_breakdown": {},
            "mip_gap": None,
            "row_generation_mode": row_generation_mode,
            "used_external_distinguishability_rows": False,
            "row_preprocessing_time_sec": row_time,
            "model_build_time_sec": build_time,
            "optimizer_time_sec": opt_time,
            "solve_time_sec": build_time + opt_time,
            "total_time_sec": total_time,
            "solve_time": total_time,
        }
        result.update(extra)

        if model.SolCount == 0:
            return result

        result["obj_val"] = float(model.ObjVal)
        result["mip_gap"] = float(model.MIPGap) if hasattr(model, "MIPGap") else None

        if z is not None:
            selected = [idx for idx, var in z.items() if var.X > 0.5]
            result["avi_solution"] = self.df_link.iloc[selected]["link_id"].tolist()
            result["avi_count"] = len(selected)

        if u is not None:
            selected = [idx for idx, var in u.items() if var.X > 0.5]
            result["uav_solution"] = [self.hover_ids[idx] for idx in selected]
            result["uav_count"] = len(selected)

        result["cost_breakdown"] = {
            "avi_cost": float(result["avi_count"] * self.cfg.COST_AVI),
            "uav_cost": float(result["uav_count"] * self.cfg.COST_UAV),
            "total_cost": float(model.ObjVal),
        }
        return result
