"""Length-matched path-structure experiments with three periods of 500 paths."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import argparse
from collections import Counter, defaultdict
import csv
from datetime import datetime, timezone
from functools import lru_cache
import gc
import hashlib
import io
import json
import os
import pickle
import platform
import time

import gurobipy as gp
import libarchive
import numpy as np
import pandas as pd
from src.algorithms.constraint_reduction import ConstraintReducer
from src.config import Config
from src.core import geometry, observability, trajectory
from src.models.mp_agslm_solver import MPAGSLMSolver
from experiments.data_preparation.prepare_period_scenarios import (
    create_subnetwork_data,
    build_path_link_incidence_matrix,
    calculate_dock_coverage,
)

OUT = ROOT / "output/results/revision_R1/hcra_path_structure"
K = 500
POOL_LIMIT = 5000
SEEDS = (11, 22, 33, 42, 55)
SWAP_PROPOSALS = 20000
TIME_LIMIT = 600
THREADS = 4
PERIODS = {
    "period_1": "20181029_dX_0800_0830",
    "period_2": "20181029_dX_0830_0900",
    "period_3": "20181029_dX_0900_0930",
}


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def safe(value):
    if isinstance(value, dict):
        return {str(k): safe(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [safe(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and (not np.isfinite(value)):
        return None
    return value


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(safe(value), ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8"
    )
    temporary.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def fingerprint(value):
    return hashlib.sha256(json.dumps(safe(value), sort_keys=True).encode()).hexdigest()


def extract_pools():
    """Stream original per-vehicle CSVs without expanding the archive on disk."""
    cache = OUT / "path_pool.json"
    sources = {
        p: sha(ROOT / p)
        for p in ("data/trajectory.rar", "data/pneuma_link.csv", "data/pneuma_node.csv")
    }
    if cache.exists():
        cached = load(cache)
        if any((cached["sources"].get(k) != v for k, v in sources.items())):
            raise ValueError("Trajectory source data changed; use a separate output directory.")
        return cached
    mapping = trajectory.load_link_file_map(str(ROOT / "data/pneuma_link.csv"))
    lookup = {v: k for k, v in PERIODS.items()}
    counts = {p: Counter() for p in PERIODS}
    files, valid = (Counter(), Counter())

    @lru_cache(maxsize=None)
    def link(raw):
        nodes = trajectory.parse_matchlink(raw)
        return None if nodes is None else mapping.get(tuple(sorted(nodes)))

    with libarchive.file_reader(str(ROOT / "data/trajectory.rar")) as archive:
        for entry in archive:
            parts = entry.pathname.replace("\\", "/").split("/")
            if len(parts) < 3 or parts[-2] not in lookup or (not parts[-1].endswith(".csv")):
                continue
            period = lookup[parts[-2]]
            files[period] += 1
            payload = b"".join(entry.get_blocks()).decode("utf-8-sig")
            path = []
            for row in csv.DictReader(io.StringIO(payload)):
                a = link(row.get("matchlink", ""))
                if a is not None and (not path or path[-1] != a):
                    path.append(int(a))
            if len(path) >= 2:
                valid[period] += 1
                counts[period][tuple(path)] += 1
            if sum(files.values()) % 10000 == 0:
                print("Read trajectories:", dict(files), flush=True)
    pools = {}
    for period in PERIODS:
        ranked = sorted(counts[period].items(), key=lambda item: (-item[1], item[0]))
        pools[period] = [
            {"path_links": path, "flow_count": flow} for path, flow in ranked[:POOL_LIMIT]
        ]
    result = {
        "sources": sources,
        "sessions": PERIODS,
        "files": files,
        "valid_vehicles": valid,
        "unique_observed_paths": {p: len(c) for p, c in counts.items()},
        "ranking": "descending frequency, then lexicographic link sequence",
        "pool_limit": POOL_LIMIT,
        "pools": pools,
    }
    save(cache, result)
    return safe(result)


def make_pool_bundle(pools):
    all_paths = sorted({tuple(row["path_links"]) for rows in pools.values() for row in rows})
    frame = pd.DataFrame({"path_links": all_paths})
    sub = create_subnetwork_data(
        frame,
        pd.read_csv(ROOT / "data/pneuma_link.csv"),
        pd.read_csv(ROOT / "data/pneuma_node.csv"),
        0.15,
    )
    indices = {a: i for i, a in enumerate(sub["df_link_sub"].link_id)}
    hovers = sub["df_candidate_nodes_sub"].node_id.tolist()
    cover = geometry.calculate_uav_coverage(
        sub["df_candidate_nodes_sub"], sub["df_link_sub"], sub["df_node_sub"], 300, 300
    )
    dj, nd = calculate_dock_coverage(sub["df_candidate_nodes_sub"], sub["df_dock_candidates"], 500)
    bundle = {
        "subnetwork_data": sub,
        "candidate_uav_nodes": hovers,
        "L_j": cover,
        "N_d": nd,
        "D_j": dj,
        "inc_matrix_by_period": {},
        "eta_by_period": {},
        "path_link_sequences_by_period": {},
        "uav_signatures_by_period": {},
    }
    for period, rows in pools.items():
        sequences = [tuple((indices[a] for a in row["path_links"])) for row in rows]
        signatures = observability.build_uav_signatures(sequences, hovers, cover)
        bundle["path_link_sequences_by_period"][period] = sequences
        bundle["inc_matrix_by_period"][period] = build_path_link_incidence_matrix(
            sequences, len(indices)
        ).astype(np.int32)
        bundle["uav_signatures_by_period"][period] = signatures
        bundle["eta_by_period"][period] = observability.build_eta_matrix(hovers, signatures)
    return bundle


def matched_selection(sequences, overlap, seed):
    """Paired random start and monotone same-length swaps in each direction."""
    strata = defaultdict(list)
    keys = [(len(seq), len(set(seq))) for seq in sequences]
    for i, key in enumerate(keys):
        strata[key].append(i)
    target = Counter(keys[:K])
    rng = np.random.default_rng(seed)
    initial = np.array(
        [i for key, n in sorted(target.items()) for i in rng.choice(strata[key], n, replace=False)],
        dtype=int,
    )
    selections = {"random": sorted(initial.tolist())}
    diagnostics = {}
    for mode, direction in [("low_overlap", -1), ("high_overlap", 1)]:
        chosen = initial.copy()
        active = np.zeros(len(sequences), dtype=bool)
        active[chosen] = True
        degrees = overlap[:, chosen].sum(axis=1, dtype=np.int32)
        score = int(degrees[chosen].sum() // 2)
        start_score, accepted = (score, 0)
        rng = np.random.default_rng(seed + (100000 if direction < 0 else 200000))
        for _ in range(SWAP_PROPOSALS):
            slot = int(rng.integers(K))
            outgoing = int(chosen[slot])
            candidates = strata[keys[outgoing]]
            incoming = int(candidates[int(rng.integers(len(candidates)))])
            if active[incoming]:
                continue
            delta = (
                int(degrees[incoming]) - int(overlap[incoming, outgoing]) - int(degrees[outgoing])
            )
            if direction * delta <= 0:
                continue
            degrees += overlap[:, incoming].astype(np.int32) - overlap[:, outgoing].astype(np.int32)
            active[outgoing], active[incoming] = (False, True)
            chosen[slot] = incoming
            score += delta
            accepted += 1
        chosen = sorted(chosen.tolist())
        selections[mode] = chosen
        diagnostics[mode] = {
            "initial_overlap_pairs": start_score,
            "final_overlap_pairs": score,
            "accepted_swaps": accepted,
            "proposals": SWAP_PROPOSALS,
        }
    return (selections, diagnostics)


def structural_metrics(bundle, period, indices, rows):
    seq = bundle["path_link_sequences_by_period"][period]
    inc = bundle["inc_matrix_by_period"][period][indices]
    common = (inc @ inc.T).toarray()
    r, c = np.triu_indices(K, 1)
    lengths = np.asarray(inc.sum(axis=1)).ravel()
    intersection = common[r, c]
    pairs = K * (K - 1) // 2
    return {
        "paths": K,
        "raw_pairs": pairs,
        "overlap_pairs": int(np.count_nonzero(intersection)),
        "overlap_fraction": float(np.count_nonzero(intersection) / pairs),
        "mean_pairwise_link_jaccard": float(
            np.mean(intersection / (lengths[r] + lengths[c] - intersection))
        ),
        "mean_sequence_links": float(np.mean([len(seq[i]) for i in indices])),
        "mean_unique_links": float(lengths.mean()),
        "used_links": int(np.count_nonzero(inc.sum(axis=0))),
        "mean_observed_frequency": float(np.mean([rows[i]["flow_count"] for i in indices])),
        "length_histogram": {
            str(key): count
            for key, count in sorted(
                Counter(((len(seq[i]), len(set(seq[i]))) for i in indices)).items()
            )
        },
    }


def prepare():
    pool = extract_pools()
    manifest_path = OUT / "design.json"
    cache_path = OUT / "pool_bundle.pkl"
    if manifest_path.exists():
        manifest = load(manifest_path)
        return (pickle.loads(cache_path.read_bytes()), manifest)
    bundle = make_pool_bundle(pool["pools"])
    selections = {
        "top_frequency": {
            "group": "top_frequency",
            "seed": None,
            "indices": {p: list(range(K)) for p in PERIODS},
        }
    }
    for seed in SEEDS:
        for mode in ("random", "low_overlap", "high_overlap"):
            selections[f"{mode}_s{seed}"] = {
                "group": mode,
                "seed": seed,
                "indices": {},
                "construction": {},
            }
    for period in PERIODS:
        inc = bundle["inc_matrix_by_period"][period]
        overlap = (inc @ inc.T).toarray() > 0
        np.fill_diagonal(overlap, False)
        for seed in SEEDS:
            selected, diag = matched_selection(
                bundle["path_link_sequences_by_period"][period], overlap, seed
            )
            for mode, indices in selected.items():
                case = selections[f"{mode}_s{seed}"]
                case["indices"][period] = indices
                if mode in diag:
                    case["construction"][period] = diag[mode]
        print("Selections frozen:", period, flush=True)
    for case in selections.values():
        case["metrics_by_period"] = {
            p: structural_metrics(bundle, p, ids, pool["pools"][p])
            for p, ids in case["indices"].items()
        }
        case["selection_sha256"] = fingerprint(case["indices"])
    cache_path.write_bytes(pickle.dumps(bundle, protocol=pickle.HIGHEST_PROTOCOL))
    manifest = {
        "created_at": datetime.now(timezone.utc).isoformat(),
        "path_pool_sha256": sha(OUT / "path_pool.json"),
        "bundle_sha256": sha(cache_path),
        "k": K,
        "seeds": SEEDS,
        "construction": "20,000 monotone within-length-stratum swap proposals per period and seed, minimizing or maximizing the fraction of path pairs sharing a link",
        "costs": {"avi": 1, "uav": 3.5, "dock": 1.3},
        "fov_m": [300, 300],
        "dock_radius_m": 500,
        "link_candidates": len(bundle["subnetwork_data"]["df_link_sub"]),
        "hover_candidates": len(bundle["candidate_uav_nodes"]),
        "dock_candidates": len(bundle["N_d"]),
        "dock_sampling": "15% of common candidate nodes, pandas random_state=42",
        "solver": {
            "TimeLimit": TIME_LIMIT,
            "Threads": THREADS,
            "Seed": 42,
            "MIPGap": 0.0,
            "Presolve": -1,
        },
        "cases": selections,
    }
    save(manifest_path, manifest)
    return (bundle, safe(manifest))


def subset_bundle(pool, case):
    bundle = dict(pool)
    for key in (
        "inc_matrix_by_period",
        "eta_by_period",
        "path_link_sequences_by_period",
        "uav_signatures_by_period",
    ):
        bundle[key] = {}
    for p, ids in case["indices"].items():
        bundle["inc_matrix_by_period"][p] = pool["inc_matrix_by_period"][p][ids].tocsr()
        bundle["eta_by_period"][p] = pool["eta_by_period"][p][:, ids].tocsr()
        bundle["path_link_sequences_by_period"][p] = [
            pool["path_link_sequences_by_period"][p][i] for i in ids
        ]
        bundle["uav_signatures_by_period"][p] = {
            h: [sigs[i] for i in ids] for h, sigs in pool["uav_signatures_by_period"][p].items()
        }
    return bundle


def generate_rows(bundle, mode):
    rows, timings, statistics = ({}, {}, {})
    for p, inc in bundle["inc_matrix_by_period"].items():
        t0 = time.perf_counter()
        reducer = ConstraintReducer(
            inc, bundle["candidate_uav_nodes"], bundle["uav_signatures_by_period"][p]
        )
        t1 = time.perf_counter()
        raw = K * (K - 1) // 2
        if mode == "baseline":
            out = reducer.generate_constraints_from_pairs(
                reducer.iter_all_pairs(), deduplicate=False
            )
            t2 = time.perf_counter()
            timings[p] = {"setup": t1 - t0, "all_pair_generation": t2 - t1, "total": t2 - t0}
            statistics[p] = {"raw_pairs": raw, "retained_rows": len(out)}
        else:
            a, b = reducer._geometric_sieve()
            t2 = time.perf_counter()
            unique = reducer.generate_constraints_from_pairs(
                zip(a.tolist(), b.tolist()), deduplicate=True
            )
            unique = sorted(unique, key=lambda row: (len(row), tuple(sorted(row))))
            t3 = time.perf_counter()
            out = reducer._logical_sieve(unique)
            t4 = time.perf_counter()
            timings[p] = {
                "setup": t1 - t0,
                "physical_filter": t2 - t1,
                "unique_row_generation": t3 - t2,
                "inclusion_filter": t4 - t3,
                "total": t4 - t0,
            }
            statistics[p] = {
                "raw_pairs": raw,
                "overlap_pairs": len(a),
                "unique_rows": len(unique),
                "retained_rows": len(out),
            }
        rows[p] = out
    return (rows, timings, statistics)


class PathStructureSolver(MPAGSLMSolver):

    def _extract_solution(self, **kwargs):
        result = super()._extract_solution(**kwargs)
        model = kwargs["model"]
        result.update(
            {
                "objective_bound": float(model.ObjBound),
                "solution_count": int(model.SolCount),
                "model_rows": int(model.NumConstrs),
                "model_columns": int(model.NumVars),
                "model_nonzeros": float(model.DNumNZs),
                "solver_work": float(model.Work),
            }
        )
        if model.SolCount:
            result.update(
                max_constraint_violation=float(model.ConstrVio),
                max_integrality_violation=float(model.IntVio),
            )
        model.dispose()
        return result


def run_case(pool, design, case_key, mode):
    case = design["cases"][case_key]
    path = OUT / "cases" / f"{case_key}__{mode}.json"
    inputs = {
        "design_sha256": sha(OUT / "design.json"),
        "selection_sha256": case["selection_sha256"],
    }
    bundle = subset_bundle(pool, case)
    if path.exists():
        record = load(path)
        if (
            record["inputs"]["selection_sha256"] != inputs["selection_sha256"]
            or record["inputs"]["design_sha256"] != inputs["design_sha256"]
        ):
            raise ValueError("Checkpoint belongs to a different experiment selection.")
        print("REUSE", path.stem, flush=True)
        return
    print(datetime.now().isoformat(timespec="seconds"), "START", path.stem, flush=True)
    rows, timings, statistics = generate_rows(bundle, mode)
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV, cfg.COST_DOCK = (1.0, 3.5, 1.3)
    cfg.TIME_LIMIT, cfg.MIP_GAP = (TIME_LIMIT, 0.0)
    t0 = time.perf_counter()
    solver = PathStructureSolver(bundle, cfg)
    setup_seconds = time.perf_counter() - t0
    logfile = OUT / "logs" / f"{path.stem}.log"
    result = solver.solve(
        distinguishability_rows_by_period=rows,
        output_flag=1,
        solver_params={
            "Threads": THREADS,
            "Seed": 42,
            "Presolve": -1,
            "LogToConsole": 0,
            "LogFile": str(logfile.relative_to(ROOT)),
        },
    )
    if not result.get("solution_count"):
        raise RuntimeError("No feasible solution: " + result["solver_status"])
    prep = sum((t["total"] for t in timings.values()))
    record = {
        "case": case_key,
        "group": case["group"],
        "seed": case["seed"],
        "strategy": mode,
        "inputs": inputs,
        "finished_at": datetime.now(timezone.utc).isoformat(),
        "gurobi_version": gp.gurobi.version(),
        "python_version": platform.python_version(),
        "period_metrics": case["metrics_by_period"],
        "row_counts": statistics,
        "preprocessing_times": timings,
        "result": result,
        "times": {
            "preprocessing": prep,
            "solver_setup": setup_seconds,
            "model_build": result["model_build_time_sec"],
            "optimization": result["optimizer_time_sec"],
            "total": prep + setup_seconds + result["total_time_sec"],
        },
    }
    save(path, record)
    print(
        "DONE",
        path.stem,
        result["solver_status"],
        "objective=",
        result["obj_val"],
        "gap=",
        result["mip_gap"],
        "total_seconds=",
        round(record["times"]["total"], 2),
        flush=True,
    )
    del rows, solver, bundle
    gc.collect()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument(
        "--case", help="Run only a frozen instance, without repeating completed solves"
    )
    args = parser.parse_args()
    assert os.environ.get("PYTHONHASHSEED") == "0", "Set PYTHONHASHSEED=0 before launching Python"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cases").mkdir(exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    pool, design = prepare()
    print("Design: 16 instances, 32 serial solves, three periods x 500 paths.", flush=True)
    for key, case in design["cases"].items():
        print(
            key,
            "overlap=",
            round(np.mean([m["overlap_fraction"] for m in case["metrics_by_period"].values()]), 4),
            flush=True,
        )
    if args.prepare_only:
        return
    jobs = []
    for i, case in enumerate(design["cases"]):
        if args.case and case != args.case:
            continue
        for mode in ("baseline", "hcra") if i % 2 == 0 else ("hcra", "baseline"):
            jobs.append((case, mode))
    try:
        for case, mode in jobs:
            save(
                OUT / "status.json",
                {
                    "state": "running",
                    "current": f"{case}__{mode}",
                    "completed": len(list((OUT / "cases").glob("*.json"))),
                    "expected": 32,
                },
            )
            run_case(pool, design, case, mode)
        count = len(list((OUT / "cases").glob("*.json")))
        save(
            OUT / "status.json",
            {"state": "complete" if count == 32 else "partial", "completed": count, "expected": 32},
        )
    except Exception as exc:
        save(
            OUT / "status.json",
            {"state": "failed", "current": f"{case}__{mode}", "error": repr(exc)},
        )
        raise


if __name__ == "__main__":
    main()
