import itertools
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.sparse as sp
from tqdm import tqdm


ConstraintSet = frozenset[Tuple[str, int]]
Signature = Tuple[int, ...]


class ConstraintReducer:
    """
    Hierarchical Constraint Reduction Algorithm (HCRA).

    Inputs
    ------
    inc_matrix:
        Path-link incidence matrix with shape (num_paths, num_links).
    candidate_nodes:
        Ordered UAV candidate IDs. Their order defines UAV variable indices.
    uav_signatures:
        Mapping {hover_id: [S_jp for p in paths]}, where each S_jp is the
        ordered local link signature of path p inside UAV j's FOV.
    path_link_sets:
        Optional cached path-link sets used for ground-side symmetric difference.
    """

    def __init__(
        self,
        inc_matrix: sp.csr_matrix,
        candidate_nodes: Sequence[int],
        uav_signatures: Dict[int, Sequence[Signature]],
        path_link_sets: Optional[Sequence[set[int]]] = None,
    ) -> None:
        self.inc_matrix = inc_matrix.tocsr()
        self.candidate_nodes = list(candidate_nodes)
        self.num_paths, self.num_links = self.inc_matrix.shape

        if path_link_sets is None:
            self.path_link_sets = [
                set(self.inc_matrix.getrow(path_idx).indices)
                for path_idx in range(self.num_paths)
            ]
        else:
            self.path_link_sets = [set(path_links) for path_links in path_link_sets]

        self.uav_signatures = {
            hover_id: [tuple(signature) for signature in uav_signatures.get(hover_id, [])]
            for hover_id in self.candidate_nodes
        }
        self._validate_inputs()
        self._build_path_uav_matrix()

    def _validate_inputs(self) -> None:
        if len(self.path_link_sets) != self.num_paths:
            raise ValueError("path_link_sets length must equal the number of paths.")

        for hover_id in self.candidate_nodes:
            signatures = self.uav_signatures.get(hover_id, [])
            if len(signatures) != self.num_paths:
                raise ValueError(
                    f"uav_signatures[{hover_id}] has {len(signatures)} entries, "
                    f"expected {self.num_paths}."
                )

    def _build_path_uav_matrix(self) -> None:
        rows: List[int] = []
        cols: List[int] = []
        data: List[int] = []

        for hover_idx, hover_id in enumerate(self.candidate_nodes):
            for path_idx, signature in enumerate(self.uav_signatures[hover_id]):
                if signature:
                    rows.append(path_idx)
                    cols.append(hover_idx)
                    data.append(1)

        self.path_uav_matrix = sp.csr_matrix(
            (data, (rows, cols)),
            shape=(self.num_paths, len(self.candidate_nodes)),
            dtype=np.int8,
        )

    def run(self, logical_reduction: bool = False, batch_size: int = 50000) -> List[ConstraintSet]:
        """Run geometric sieve, unique row generation, and optional logical sieve."""
        print(f"[Constraint Reduction] Starting... (Logical={logical_reduction}, Batch={batch_size})")

        geo_rows, geo_cols = self._geometric_sieve()
        constraints = self.generate_constraints_from_pairs(
            zip(geo_rows.tolist(), geo_cols.tolist()),
            batch_size=batch_size,
            deduplicate=True,
        )
        if logical_reduction:
            constraints = self._logical_sieve(constraints)
        return constraints

    def iter_all_pairs(self) -> Iterable[Tuple[int, int]]:
        return itertools.combinations(range(self.num_paths), 2)

    def generate_constraints_from_pairs(
        self,
        pair_iterable: Iterable[Tuple[int, int]],
        batch_size: int = 50000,
        deduplicate: bool = False,
    ) -> List[ConstraintSet]:
        path_uav_indices = self._prepare_batch_data()
        unique_constraints: set[ConstraintSet] = set()
        all_constraints: List[ConstraintSet] = []
        batch_rows: List[int] = []
        batch_cols: List[int] = []

        def flush_batch() -> None:
            if not batch_rows:
                return
            batch_constraints = self._generate_distinguishing_sets_batch(
                batch_rows,
                batch_cols,
                path_uav_indices,
            )
            if deduplicate:
                unique_constraints.update(batch_constraints)
            else:
                all_constraints.extend(batch_constraints)
            batch_rows.clear()
            batch_cols.clear()

        for path_a, path_b in pair_iterable:
            batch_rows.append(path_a)
            batch_cols.append(path_b)
            if len(batch_rows) >= batch_size:
                flush_batch()

        flush_batch()
        return list(unique_constraints) if deduplicate else all_constraints

    def _geometric_sieve(self) -> Tuple[np.ndarray, np.ndarray]:
        interactions = self.inc_matrix @ self.inc_matrix.T
        return sp.triu(interactions, k=1).nonzero()

    def _prepare_batch_data(self) -> List[np.ndarray]:
        return [
            self.path_uav_matrix.indices[
                self.path_uav_matrix.indptr[path_idx] : self.path_uav_matrix.indptr[path_idx + 1]
            ]
            for path_idx in range(self.num_paths)
        ]

    def _generate_distinguishing_sets_batch(
        self,
        rows: Sequence[int],
        cols: Sequence[int],
        path_uav_indices: Sequence[np.ndarray],
    ) -> List[ConstraintSet]:
        constraint_sets: List[ConstraintSet] = []

        for path_a, path_b in zip(rows, cols):
            distinguishing_actions = set()

            diff_links = self.path_link_sets[path_a].symmetric_difference(self.path_link_sets[path_b])
            for link_idx in diff_links:
                distinguishing_actions.add(("l", link_idx))

            uavs_a = path_uav_indices[path_a]
            uavs_b = path_uav_indices[path_b]
            if len(uavs_a) > 0 or len(uavs_b) > 0:
                relevant_uav_indices = np.union1d(uavs_a, uavs_b)
                for hover_idx in relevant_uav_indices:
                    hover_id = self.candidate_nodes[int(hover_idx)]
                    signature_a = self.uav_signatures[hover_id][path_a]
                    signature_b = self.uav_signatures[hover_id][path_b]
                    if signature_a != signature_b:
                        distinguishing_actions.add(("u", int(hover_idx)))

            if distinguishing_actions:
                constraint_sets.append(frozenset(distinguishing_actions))

        return constraint_sets

    def _logical_sieve(self, constraints: Sequence[ConstraintSet]) -> List[ConstraintSet]:
        if not constraints:
            return []

        sorted_sets = sorted(constraints, key=len)
        kept_sets: List[ConstraintSet] = []
        for current_set in tqdm(sorted_sets, desc="   - Logical Reduction"):
            if any(kept_set.issubset(current_set) for kept_set in kept_sets):
                continue
            kept_sets.append(current_set)
        return kept_sets
