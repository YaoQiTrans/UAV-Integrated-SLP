"""Castillo-type AVI sensor location model for Appendix C.

The model is the classical unordered scanned-link subset formulation:
    min sum_e z_e
    s.t. each path is covered by at least one scanned edge;
         each pair of paths is distinguished by at least one scanned edge in
         their symmetric difference.

The HCRA-reduced version solves the same model after removing redundant
pairwise distinguishability rows.
"""

from __future__ import annotations

import itertools
import time
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import gurobipy as gp
from gurobipy import GRB
import scipy.sparse as sp

from src.algorithms.constraint_reduction import ConstraintReducer


PathEdgeSet = frozenset[int]
ConstraintRow = frozenset[Tuple[str, int]]

STATUS = {
    GRB.OPTIMAL: "OPTIMAL",
    GRB.INFEASIBLE: "INFEASIBLE",
    GRB.TIME_LIMIT: "TIME_LIMIT",
    GRB.SUBOPTIMAL: "SUBOPTIMAL",
    GRB.INTERRUPTED: "INTERRUPTED",
    GRB.UNBOUNDED: "UNBOUNDED",
}


def build_incidence_matrix(path_edge_sets: Sequence[PathEdgeSet], num_edges: int) -> sp.csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    data: List[int] = []
    for p, edge_set in enumerate(path_edge_sets):
        for e in edge_set:
            rows.append(p)
            cols.append(int(e))
            data.append(1)
    return sp.csr_matrix((data, (rows, cols)), shape=(len(path_edge_sets), num_edges), dtype=int)


def _solver_status(model: gp.Model) -> str:
    return STATUS.get(model.status, f"STATUS_{model.status}")


def _extract_result(
    *,
    model: gp.Model,
    z: gp.tupledict,
    model_name: str,
    num_paths: int,
    num_edges: int,
    raw_pair_rows: int,
    distinguishability_rows: int,
    preprocess_time: float,
    build_time: float,
    optimize_time: float,
    total_time: float,
    extra: Dict[str, Any] | None = None,
) -> Dict[str, Any]:
    result: Dict[str, Any] = {
        "model": model_name,
        "status": int(model.status),
        "solver_status": _solver_status(model),
        "obj_val": None,
        "selected_edges": [],
        "selected_edge_count": 0,
        "mip_gap": None,
        "num_paths": int(num_paths),
        "num_edges": int(num_edges),
        "coverage_rows": int(num_paths),
        "raw_pair_rows": int(raw_pair_rows),
        "distinguishability_rows": int(distinguishability_rows),
        "preprocess_time_sec": float(preprocess_time),
        "model_build_time_sec": float(build_time),
        "optimizer_time_sec": float(optimize_time),
        "total_time_sec": float(total_time),
    }
    if extra:
        result.update(extra)

    if model.SolCount == 0:
        return result

    result["obj_val"] = float(model.ObjVal)
    result["mip_gap"] = float(model.MIPGap) if hasattr(model, "MIPGap") else None
    selected = [int(e) for e, var in z.items() if var.X > 0.5]
    result["selected_edges"] = selected
    result["selected_edge_count"] = len(selected)
    return result


def _add_coverage_constraints(model: gp.Model, z: gp.tupledict, path_edge_sets: Sequence[PathEdgeSet]) -> None:
    for p, edge_set in enumerate(path_edge_sets):
        if not edge_set:
            raise ValueError(f"Path {p} has an empty edge set.")
        model.addConstr(gp.quicksum(z[int(e)] for e in edge_set) >= 1, name=f"cover_{p}")


def _add_distinguishability_rows(model: gp.Model, z: gp.tupledict, rows: Iterable[ConstraintRow]) -> int:
    count = 0
    for count, row in enumerate(rows, start=1):
        model.addConstr(gp.quicksum(z[int(e)] for tag, e in row if tag == "l") >= 1, name=f"dist_{count}")
    return count


def solve_baseline_castillo(
    *,
    path_edge_sets: Sequence[PathEdgeSet],
    num_edges: int,
    cfg: Any,
    output_flag: int = 0,
) -> Dict[str, Any]:
    """Solve the unreduced Castillo-type formulation with all path-pair rows."""
    total_start = time.perf_counter()
    n = len(path_edge_sets)
    raw_pair_rows = n * (n - 1) // 2

    build_start = time.perf_counter()
    model = gp.Model("Castillo_baseline")
    model.Params.OutputFlag = int(output_flag)
    model.Params.TimeLimit = cfg.TIME_LIMIT
    model.Params.MIPGap = cfg.MIP_GAP

    z = model.addVars(num_edges, vtype=GRB.BINARY, name="z")
    model.setObjective(gp.quicksum(z[e] for e in range(num_edges)), GRB.MINIMIZE)

    _add_coverage_constraints(model, z, path_edge_sets)

    dist_count = 0
    for p, q in itertools.combinations(range(n), 2):
        diff = path_edge_sets[p].symmetric_difference(path_edge_sets[q])
        if not diff:
            raise ValueError(
                f"Duplicate undirected path signatures found at paths {p} and {q}. "
                "Deduplicate paths before solving the Castillo-type model."
            )
        model.addConstr(gp.quicksum(z[int(e)] for e in diff) >= 1, name=f"dist_{p}_{q}")
        dist_count += 1

    build_time = time.perf_counter() - build_start
    opt_start = time.perf_counter()
    model.optimize()
    opt_time = time.perf_counter() - opt_start

    return _extract_result(
        model=model,
        z=z,
        model_name="Castillo_baseline",
        num_paths=n,
        num_edges=num_edges,
        raw_pair_rows=raw_pair_rows,
        distinguishability_rows=dist_count,
        preprocess_time=0.0,
        build_time=build_time,
        optimize_time=opt_time,
        total_time=time.perf_counter() - total_start,
    )


def reduce_castillo_rows(
    *,
    path_edge_sets: Sequence[PathEdgeSet],
    num_edges: int,
    batch_size: int = 50000,
    logical_reduction: bool = True,
) -> Tuple[List[ConstraintRow], Dict[str, Any]]:
    """Run HCRA for a Castillo-type model and return reduced rows plus stats."""
    start = time.perf_counter()
    inc_matrix = build_incidence_matrix(path_edge_sets, num_edges)
    reducer = ConstraintReducer(
        inc_matrix=inc_matrix,
        candidate_nodes=[],
        uav_signatures={},
        path_link_sets=path_edge_sets,
    )

    geo_rows, geo_cols = reducer._geometric_sieve()
    geometric_pair_count = len(geo_rows)
    unique_rows = reducer.generate_constraints_from_pairs(
        zip(geo_rows.tolist(), geo_cols.tolist()),
        batch_size=batch_size,
        deduplicate=True,
    )
    rows = reducer._logical_sieve(unique_rows) if logical_reduction else unique_rows
    elapsed = time.perf_counter() - start

    n = len(path_edge_sets)
    raw_pair_rows = n * (n - 1) // 2
    stats = {
        "raw_pair_rows": raw_pair_rows,
        "geometric_pair_rows": int(geometric_pair_count),
        "unique_rows_before_logical": int(len(unique_rows)),
        "reduced_rows": int(len(rows)),
        "logical_reduction": bool(logical_reduction),
        "hcra_preprocess_time_sec": float(elapsed),
    }
    return rows, stats


def solve_hcra_castillo(
    *,
    path_edge_sets: Sequence[PathEdgeSet],
    num_edges: int,
    cfg: Any,
    output_flag: int = 0,
    batch_size: int = 50000,
    logical_reduction: bool = True,
) -> Dict[str, Any]:
    """Solve the HCRA-reduced Castillo-type formulation."""
    total_start = time.perf_counter()
    n = len(path_edge_sets)

    rows, row_stats = reduce_castillo_rows(
        path_edge_sets=path_edge_sets,
        num_edges=num_edges,
        batch_size=batch_size,
        logical_reduction=logical_reduction,
    )
    preprocess_time = row_stats["hcra_preprocess_time_sec"]

    build_start = time.perf_counter()
    model = gp.Model("Castillo_HCRA")
    model.Params.OutputFlag = int(output_flag)
    model.Params.TimeLimit = cfg.TIME_LIMIT
    model.Params.MIPGap = cfg.MIP_GAP

    z = model.addVars(num_edges, vtype=GRB.BINARY, name="z")
    model.setObjective(gp.quicksum(z[e] for e in range(num_edges)), GRB.MINIMIZE)

    _add_coverage_constraints(model, z, path_edge_sets)
    dist_count = _add_distinguishability_rows(model, z, rows)

    build_time = time.perf_counter() - build_start
    opt_start = time.perf_counter()
    model.optimize()
    opt_time = time.perf_counter() - opt_start

    return _extract_result(
        model=model,
        z=z,
        model_name="Castillo_HCRA",
        num_paths=n,
        num_edges=num_edges,
        raw_pair_rows=row_stats["raw_pair_rows"],
        distinguishability_rows=dist_count,
        preprocess_time=preprocess_time,
        build_time=build_time,
        optimize_time=opt_time,
        total_time=time.perf_counter() - total_start,
        extra=row_stats,
    )
