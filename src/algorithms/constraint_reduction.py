# src/algorithms/constraint_reduction.py
import itertools
from tqdm import tqdm
import numpy as np
import scipy.sparse as sp
import gc

class ConstraintReducer:
    """
    1. Geometric Sieve. (Proposition 2)
    2. Logical Sieve.
    """
    def __init__(self, inc_matrix, L_j, candidate_nodes, path_link_sets=None):
        self.inc_matrix = inc_matrix
        self.L_j = L_j
        self.candidate_nodes = candidate_nodes
        self.num_paths = inc_matrix.shape[0]
        self.num_links = inc_matrix.shape[1]
        
        if path_link_sets:
            self.path_link_sets = path_link_sets
        else:
            self.path_link_sets = [set(inc_matrix.getrow(r).indices) for r in range(self.num_paths)]
        self._build_auxiliary_matrices()

    def _build_auxiliary_matrices(self):
        rows, cols, data = [], [], []
        for u_idx, uid in enumerate(self.candidate_nodes):
            covered_links = self.L_j.get(uid, [])
            for l_idx in covered_links:
                if 0 <= l_idx < self.num_links:
                    rows.append(u_idx)
                    cols.append(l_idx)
                    data.append(1)
        
        uav_link_matrix = sp.csr_matrix(
            (data, (rows, cols)), 
            shape=(len(self.candidate_nodes), self.num_links), 
            dtype=int
        )

        self.path_uav_matrix = self.inc_matrix @ uav_link_matrix.T
        self.path_uav_matrix.data = np.ones_like(self.path_uav_matrix.data)


    def run(self, logical_reduction=False, batch_size=50000):
        print(f"[Constraint Reduction] Starting... (Logical={logical_reduction}, Batch={batch_size})")
        
        # 1. Geometric Sieve
        rows, cols = self._geometric_sieve()
        total_pairs = len(rows)

        # 2. Constraint Generation
        final_constraints_set = set()
        uav_fov_sets, path_uav_indices = self._prepare_batch_data()
        if total_pairs > 0:
            num_batches = (total_pairs + batch_size - 1) // batch_size
            for b in tqdm(range(num_batches), desc="   - Processing Batches"):
                start_idx = b * batch_size
                end_idx = min((b + 1) * batch_size, total_pairs)
                
                batch_rows = rows[start_idx:end_idx]
                batch_cols = cols[start_idx:end_idx]
                
                batch_constrs = self._generate_distinguishing_sets_batch(
                    batch_rows, batch_cols, uav_fov_sets, path_uav_indices
                )
                
                if batch_constrs:
                    final_constraints_set.update(batch_constrs)
                
                del batch_constrs, batch_rows, batch_cols
                gc.collect()

        final_constraints_list = list(final_constraints_set)
        
        # 3. Logical Sieve
        if logical_reduction:
            final_constraints_list = self._logical_sieve(final_constraints_list)
        return final_constraints_list

    def _generate_distinguishing_sets(self, pairs):
        pairs_list = list(pairs)
        if not pairs_list:
            return []
        rows = [p[0] for p in pairs_list]
        cols = [p[1] for p in pairs_list]
        uav_fov_sets, path_uav_indices = self._prepare_batch_data()
        return self._generate_distinguishing_sets_batch(rows, cols, uav_fov_sets, path_uav_indices)

    def _geometric_sieve(self):
        # Ground interactions only
        interactions = self.inc_matrix @ self.inc_matrix.T
        return sp.triu(interactions, k=1).nonzero()

    def _prepare_batch_data(self):
        uav_fov_sets = {uid: set(links) for uid, links in self.L_j.items()}
        path_uav_indices = [
            self.path_uav_matrix.indices[self.path_uav_matrix.indptr[i]:self.path_uav_matrix.indptr[i+1]] 
            for i in range(self.num_paths)
        ]
        return uav_fov_sets, path_uav_indices

    def _generate_distinguishing_sets_batch(self, rows, cols, uav_fov_sets, path_uav_indices):
        constraint_sets = []
        for r1, r2 in zip(rows, cols):
            dist_set = set()
            
            # 1. Ground Logic (Links)
            diff_links = self.path_link_sets[r1].symmetric_difference(self.path_link_sets[r2])
            for idx in diff_links:
                dist_set.add(('l', idx))
            
            # 2. Aerial Logic (UAVs)
            uavs_r1 = path_uav_indices[r1]
            uavs_r2 = path_uav_indices[r2]
            
            if len(uavs_r1) > 0 or len(uavs_r2) > 0:
                relevant_uav_indices = np.union1d(uavs_r1, uavs_r2)
                for u_idx in relevant_uav_indices:
                    uav_id = self.candidate_nodes[u_idx]
                    fov = uav_fov_sets.get(uav_id)
                    if not fov: continue
                    sp1 = self.path_link_sets[r1].intersection(fov)
                    sp2 = self.path_link_sets[r2].intersection(fov)
                    if sp1 != sp2:
                        dist_set.add(('u', u_idx))
            if dist_set:
                constraint_sets.append(frozenset(dist_set))
        return constraint_sets

    def _logical_sieve(self, unique_constraints):
        if not unique_constraints: return []
        sorted_sets = sorted(unique_constraints, key=len)
        kept_sets = []
        for current_set in tqdm(sorted_sets, desc="   - Logical Reduction"):
            is_redundant = False
            for kept_set in kept_sets:
                if kept_set.issubset(current_set):
                    is_redundant = True
                    break
            if not is_redundant:
                kept_sets.append(current_set)
        return kept_sets

    def _logical_sieve_strict(self, unique_constraints):
        return self._logical_sieve(unique_constraints)