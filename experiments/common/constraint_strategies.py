"""Constraint-generation strategies shared by the HCRA benchmarks."""

import time
from typing import Any, Dict, Mapping, Optional, Sequence, Tuple
import scipy.sparse as sp
from src.algorithms.constraint_reduction import ConstraintReducer


def to_csr(matrix_like: Any) -> sp.csr_matrix:
    if sp.issparse(matrix_like):
        return matrix_like.tocsr()
    return sp.csr_matrix(matrix_like)


def resolve_candidate_nodes(bundle: Mapping[str, Any]) -> list[Any]:
    return list(bundle["candidate_uav_nodes"])


def resolve_inc_by_period(bundle: Mapping[str, Any]) -> Dict[str, sp.csr_matrix]:
    return {name: to_csr(matrix) for name, matrix in bundle["inc_matrix_by_period"].items()}


def resolve_eta_by_period(bundle: Mapping[str, Any]) -> Dict[str, sp.csr_matrix]:
    return {name: to_csr(matrix) for name, matrix in bundle["eta_by_period"].items()}


def resolve_uav_signatures_by_period(
    bundle: Mapping[str, Any],
) -> Dict[str, Dict[Any, list[Tuple[int, ...]]]]:
    return {
        period_name: {
            hover_id: [tuple(signature) for signature in signatures_by_hover.get(hover_id, [])]
            for hover_id in signatures_by_hover
        }
        for period_name, signatures_by_hover in bundle["uav_signatures_by_period"].items()
    }


def slice_incidence_matrix(matrix: sp.csr_matrix, max_paths: Optional[int]) -> sp.csr_matrix:
    if max_paths is None:
        return to_csr(matrix)
    return to_csr(matrix)[:max_paths].tocsr()


def slice_eta_matrix(matrix: sp.csr_matrix, max_paths: Optional[int]) -> sp.csr_matrix:
    if max_paths is None:
        return to_csr(matrix)
    return to_csr(matrix)[:, :max_paths].tocsr()


def slice_signatures(
    signatures_by_hover: Mapping[Any, Sequence[Tuple[int, ...]]],
    candidate_nodes: Sequence[Any],
    max_paths: Optional[int],
) -> Dict[Any, list[Tuple[int, ...]]]:
    sliced: Dict[Any, list[Tuple[int, ...]]] = {}
    for hover_id in candidate_nodes:
        signatures = [tuple(signature) for signature in signatures_by_hover.get(hover_id, [])]
        if max_paths is not None:
            signatures = signatures[:max_paths]
        sliced[hover_id] = signatures
    return sliced


def build_solver_bundle(
    bundle: Mapping[str, Any],
    inc_by_period: Mapping[str, sp.csr_matrix],
    eta_by_period: Mapping[str, sp.csr_matrix],
    signatures_by_period: Mapping[str, Mapping[Any, Sequence[Tuple[int, ...]]]],
) -> Dict[str, Any]:
    scenario_bundle = dict(bundle)
    scenario_dynamic = dict(bundle.get("dynamic_params", {}))

    scenario_inc = {name: to_csr(matrix) for name, matrix in inc_by_period.items()}
    scenario_eta = {name: to_csr(matrix) for name, matrix in eta_by_period.items()}
    scenario_signatures = {
        period_name: {
            hover_id: [tuple(signature) for signature in signatures]
            for hover_id, signatures in signatures_by_hover.items()
        }
        for period_name, signatures_by_hover in signatures_by_period.items()
    }

    scenario_bundle["inc_matrix_by_period"] = scenario_inc
    scenario_bundle["eta_by_period"] = scenario_eta
    scenario_bundle["uav_signatures_by_period"] = scenario_signatures

    scenario_dynamic["inc_matrix_by_period"] = scenario_inc
    scenario_dynamic["eta_by_period"] = scenario_eta
    scenario_dynamic["uav_signatures_by_period"] = scenario_signatures
    scenario_bundle["dynamic_params"] = scenario_dynamic
    return scenario_bundle


def build_reducer(
    incidence_matrix: sp.csr_matrix,
    candidate_nodes: Sequence[Any],
    uav_signatures: Mapping[Any, Sequence[Tuple[int, ...]]],
) -> ConstraintReducer:
    return ConstraintReducer(
        inc_matrix=incidence_matrix,
        candidate_nodes=candidate_nodes,
        uav_signatures=dict(uav_signatures),
    )


def prepare_period_constraints(
    incidence_matrix: sp.csr_matrix,
    candidate_nodes: Sequence[Any],
    uav_signatures: Mapping[Any, Sequence[Tuple[int, ...]]],
    strategy: str,
    batch_size: int,
) -> tuple[list[frozenset[Tuple[str, int]]], float]:
    start_time = time.perf_counter()
    reducer = build_reducer(incidence_matrix, candidate_nodes, uav_signatures)

    if strategy == "baseline":
        constraints = reducer.generate_constraints_from_pairs(
            reducer.iter_all_pairs(),
            batch_size=batch_size,
            deduplicate=False,
        )
    elif strategy == "geometric_only":
        rows, cols = reducer._geometric_sieve()
        constraints = reducer.generate_constraints_from_pairs(
            zip(rows.tolist(), cols.tolist()),
            batch_size=batch_size,
            deduplicate=False,
        )
    elif strategy == "logical_only":
        constraints = reducer.generate_constraints_from_pairs(
            reducer.iter_all_pairs(),
            batch_size=batch_size,
            deduplicate=True,
        )
        constraints = reducer._logical_sieve(constraints)
    elif strategy == "full_hcra":
        constraints = reducer.run(logical_reduction=True, batch_size=batch_size)
    else:
        raise ValueError(f"Unknown strategy: {strategy}")

    preprocessing_time = time.perf_counter() - start_time
    return constraints, preprocessing_time
