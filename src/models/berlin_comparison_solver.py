"""Berlin comparison formulations and streamed all-pair constraints."""

import gc
import itertools
import time
import gurobipy as gp
from src.algorithms.constraint_reduction import ConstraintReducer
from src.models.mp_agslm_solver import MPAGSLMSolver


def subset(pool, case):
    bundle = {k: pool[k] for k in ("subnetwork_data", "candidate_uav_nodes", "L_j", "N_d")}
    for field in (
        "inc_matrix_by_period",
        "eta_by_period",
        "uav_signatures_by_period",
        "path_link_sequences_by_period",
    ):
        bundle[field] = {}
    for p, ids in case["indices"].items():
        bundle["inc_matrix_by_period"][p] = pool["inc"][ids].tocsr()
        bundle["eta_by_period"][p] = pool["eta"][:, ids].tocsr()
        bundle["uav_signatures_by_period"][p] = {
            h: [ss[i] for i in ids] for h, ss in pool["sigs"].items()
        }
        bundle["path_link_sequences_by_period"][p] = [pool["sequences"][i] for i in ids]
    return bundle


class StreamedRows:
    """Original all-pair rows generated in bounded batches, without filtering."""

    def __init__(self, reducer):
        self.reducer = reducer
        self.generation_seconds = 0.0
        self.produced = 0

    def __len__(self):
        return self.reducer.num_paths * (self.reducer.num_paths - 1) // 2

    def __iter__(self):
        start = time.perf_counter()
        indices = self.reducer._prepare_batch_data()
        self.generation_seconds += time.perf_counter() - start
        pairs = self.reducer.iter_all_pairs()
        while True:
            start = time.perf_counter()
            batch = list(itertools.islice(pairs, 256))
            if not batch:
                break
            a, b = zip(*batch)
            rows = self.reducer._generate_distinguishing_sets_batch(a, b, indices)
            assert len(rows) == len(batch), "Empty support in original model"
            self.generation_seconds += time.perf_counter() - start
            for row in rows:
                self.produced += 1
                yield tuple(sorted(row))
        assert self.produced == len(self)


class BerlinSolver(MPAGSLMSolver):

    def __init__(self, bundle, cfg, mode):
        super().__init__(bundle, cfg)
        self.mode = mode
        self.statistics, self.prep_times = ({}, {})
        self.streams = []

    def _generate_hcra_rows(self, **kwargs):
        all_rows = {}
        start = time.perf_counter()
        for p in self.periods:
            t0 = time.perf_counter()
            reducer = ConstraintReducer(
                self.inc_by_period[p],
                self.hover_ids,
                self.uav_signatures_by_period[p],
                self.path_link_sets_by_period[p],
            )
            raw = reducer.num_paths * (reducer.num_paths - 1) // 2
            if self.mode == "baseline":
                rows = StreamedRows(reducer)
                self.streams.append(rows)
                self.statistics[p] = {"raw_pairs": raw, "retained_rows": raw}
                all_rows[p] = rows
                self.prep_times[p] = {"setup_seconds": time.perf_counter() - t0}
                continue
            t1 = time.perf_counter()
            a, b = reducer._geometric_sieve()
            t2 = time.perf_counter()
            indices = reducer._prepare_batch_data()
            unique = set()
            for j in range(0, len(a), 1024):
                generated = reducer._generate_distinguishing_sets_batch(
                    a[j : j + 1024], b[j : j + 1024], indices
                )
                assert len(generated) == min(1024, len(a) - j)
                unique.update(generated)
            unique = sorted(unique, key=lambda r: (len(r), tuple(sorted(r))))
            t3 = time.perf_counter()
            rows = reducer._logical_sieve(unique)
            t4 = time.perf_counter()
            all_rows[p] = [tuple(sorted(row)) for row in rows]
            self.statistics[p] = {
                "raw_pairs": raw,
                "overlap_pairs": len(a),
                "unique_rows": len(unique),
                "retained_rows": len(rows),
            }
            self.prep_times[p] = {
                "setup": t1 - t0,
                "physical_filter": t2 - t1,
                "unique_generation": t3 - t2,
                "logical_filter": t4 - t3,
            }
            print("ROWS", self.mode, p, self.statistics[p], flush=True)
            del unique, reducer
            gc.collect()
        self.rows_preparation_seconds = time.perf_counter() - start
        return (all_rows, self.rows_preparation_seconds, self.mode, False)

    def _add_observability_constraints(self, model, z, u, rows_by_period):
        super()._add_observability_constraints(model, z, u, rows_by_period)
        if self.mode == "avi_only":
            for var in u.values():
                var.UB = 0
        elif self.mode == "uav_only":
            for var in z.values():
                var.UB = 0
        elif self.mode == "fixed_hover":
            for j in range(self.num_hovers):
                for t in range(1, len(self.periods)):
                    model.addConstr(u[j, t] == u[j, 0], name=f"fixed_hover_{j}_{t}")

    def _extract_solution(self, **kwargs):
        result = super()._extract_solution(**kwargs)
        model = kwargs["model"]
        result.update(
            objective_bound=float(model.ObjBound),
            solution_count=int(model.SolCount),
            model_rows=int(model.NumConstrs),
            model_columns=int(model.NumVars),
            model_nonzeros=float(model.DNumNZs),
            solver_work=float(model.Work),
            solver_peak_memory_gb=float(model.MaxMemUsed),
        )
        if model.SolCount:
            result.update(
                max_constraint_violation=float(model.ConstrVio),
                max_integrality_violation=float(model.IntVio),
            )
        if model.Status == gp.GRB.MEM_LIMIT:
            result["solver_status"] = "MEM_LIMIT"
        model.dispose()
        return result
