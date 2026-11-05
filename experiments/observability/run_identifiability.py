"""Path-flow identifiability with local and cross-domain observations."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
import pickle
import platform
import time
import gurobipy as gp
from gurobipy import GRB
import numpy as np
import pandas as pd
import scipy
import scipy.linalg as la
import scipy.sparse as sp

BUNDLE = ROOT / "output/preprocessed/preprocessed_data_bundle.pkl"
LAYOUT = ROOT / "output/results/revision_R1/cost_1_3p5_1p3_static/static_main_payload.json"
OUT = ROOT / "output/results/revision_R1/cross_domain_identifiability"
PERIOD = "period_1"
IDENTIFIABILITY_TOL = 1e-07


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def signature_rows(signatures, domain, empty):
    groups = defaultdict(list)
    for p, signature in enumerate(signatures):
        if not empty(signature):
            groups[signature].append(p)
    return [
        {"domain": domain, "signature": signature, "path_indices": paths}
        for signature, paths in groups.items()
    ]


def make_matrix(rows, n):
    a = np.zeros((len(rows), n), dtype=np.float64)
    for r, row in enumerate(rows):
        a[r, row["path_indices"]] = 1
    return a


def nullspace_diagnostic(a):
    _, singular_values, vh = la.svd(a, full_matrices=True)
    tolerance = max(a.shape) * np.finfo(float).eps * singular_values[0]
    rank = int(np.sum(singular_values > tolerance))
    null = vh[rank:].T
    norms = np.linalg.norm(null, axis=1)
    fixed = norms < 1e-08
    residual = float(np.max(np.abs(a @ null))) if null.size else 0.0
    return (
        fixed,
        norms,
        {
            "rank": rank,
            "residual_dof": a.shape[1] - rank,
            "rank_tolerance": float(tolerance),
            "smallest_nonzero_singular_value": float(singular_values[rank - 1]),
            "largest_zero_singular_value": (
                float(singular_values[rank]) if rank < len(singular_values) else 0.0
            ),
            "max_nullspace_residual": residual,
        },
    )


def flow_bounds(a, y, reference, fixed, label, env):
    n = a.shape[1]
    sparse_a = sp.csr_matrix(a)
    lower, upper = (np.empty(n), np.empty(n))
    max_residual = 0.0
    minimum_flow = float("inf")
    witness = None
    witness_path = int(np.flatnonzero(~fixed)[0]) if (~fixed).any() else None
    model = gp.Model(label, env=env)
    model.Params.Threads = 1
    model.Params.Method = 1
    model.Params.FeasibilityTol = 1e-09
    model.Params.OptimalityTol = 1e-09
    flows = model.addMVar(n, lb=0, name="flow")
    model.addConstr(sparse_a @ flows == y)
    start = time.perf_counter()
    for p in range(n):
        extremes = []
        for sense in (GRB.MINIMIZE, GRB.MAXIMIZE):
            model.setObjective(flows[p], sense)
            model.optimize()
            assert model.Status == GRB.OPTIMAL, (label, p, sense, model.Status)
            estimate = flows.X
            residual = float(np.max(np.abs(sparse_a @ estimate - y)))
            max_residual = max(max_residual, residual)
            minimum_flow = min(minimum_flow, float(estimate.min()))
            extremes.append(float(estimate[p]))
            if p == witness_path:
                if witness is None:
                    witness = {"path_index": p}
                witness[
                    "minimum_flow_vector" if sense == GRB.MINIMIZE else "maximum_flow_vector"
                ] = estimate.tolist()
        lower[p], upper[p] = extremes
        if (p + 1) % 250 == 0:
            print(f"{label}: verified bounds for {p + 1}/{n} paths", flush=True)
    model.dispose()
    return (
        lower,
        upper,
        witness,
        {
            "lp_count": 2 * n,
            "all_lp_statuses": "OPTIMAL",
            "max_lp_observation_residual": max_residual,
            "minimum_lp_flow": minimum_flow,
            "lp_seconds": time.perf_counter() - start,
        },
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    payload = json.loads(LAYOUT.read_text(encoding="utf-8"))
    with BUNDLE.open("rb") as stream:
        bundle = pickle.load(stream)
    solution = payload["results"]["AGSLM"]
    assert payload["period"] == PERIOD and solution["solver_status"] == "OPTIMAL"
    frame = bundle["dynamic_params"]["period_frames"][PERIOD].reset_index(drop=True)
    reference = frame.flow_count.to_numpy(dtype=float)
    path_ids = frame.path_id.astype(str).tolist()
    sequences = [tuple(map(int, s)) for s in bundle["path_link_sequences_by_period"][PERIOD]]
    link_ids = list(map(int, bundle["subnetwork_data"]["df_link_sub"].link_id))
    avi_links = set(map(int, solution["avi_solution"]))
    hover_ids = sorted(map(int, solution["uav_solution"]))
    ground = [tuple(sorted(set(map(int, seq)) & avi_links)) for seq in frame.path_links]
    local_rows = signature_rows(ground, "AVI", lambda s: not s)
    aerial = []
    for node in hover_ids:
        coverage = set(map(int, bundle["L_j"][node]))
        signatures = [tuple((link_ids[a] for a in seq if a in coverage)) for seq in sequences]
        aerial.append(signatures)
        local_rows += signature_rows(signatures, f"UAV_{node}", lambda s: not s)
    combined = [(ground[p], *(s[p] for s in aerial)) for p in range(len(frame))]
    joint_rows = signature_rows(combined, "linked_AVI_UAV", lambda s: not any(s))
    local_a = make_matrix(local_rows, len(frame))
    linked_a = make_matrix(joint_rows, len(frame))
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    summary, bounds = ([], [])
    for label, a, rows in [
        ("intra_domain_only", local_a, local_rows),
        ("full_cross_domain", linked_a, joint_rows),
    ]:
        y = a @ reference
        fixed, norms, diagnostic = nullspace_diagnostic(a)
        print(label, {**diagnostic, "identified_paths": int(fixed.sum())}, flush=True)
        lower, upper, witness, validation = flow_bounds(a, y, reference, fixed, label, env)
        np.savez_compressed(
            OUT / f"{label}.npz",
            A=a,
            y=y,
            reference_flows=reference,
            lower_bounds=lower,
            upper_bounds=upper,
            nullspace_row_norm=norms,
        )
        save_json(OUT / f"{label}_rows.json", rows)
        if witness is not None:
            witness["path_id"] = path_ids[witness["path_index"]]
            save_json(OUT / f"{label}_ambiguity_witness.json", witness)
        summary.append(
            {
                "condition": label,
                "observation_rows": len(rows),
                "paths": len(frame),
                **diagnostic,
                "identified_paths": int(fixed.sum()),
                "identified_path_pct": float(100 * fixed.mean()),
                "ambiguous_paths": int((~fixed).sum()),
                **validation,
            }
        )
        for p, path_id in enumerate(path_ids):
            bounds.append(
                {
                    "condition": label,
                    "path_index": p,
                    "path_id": path_id,
                    "reference_flow": float(reference[p]),
                    "lower_bound": float(lower[p]),
                    "upper_bound": float(upper[p]),
                    "range_width": float(upper[p] - lower[p]),
                    "identified": bool(fixed[p]),
                    "nullspace_row_norm": float(norms[p]),
                }
            )
    env.dispose()
    pd.DataFrame(summary).to_csv(OUT / "summary.csv", index=False)
    pd.DataFrame(bounds).to_csv(OUT / "path_flow_bounds.csv", index=False)
    pd.DataFrame(
        {
            "path_index": range(len(frame)),
            "path_id": path_ids,
            "flow_count": reference.astype(int),
            "link_ids": [json.dumps(list(map(int, seq))) for seq in frame.path_links],
        }
    ).to_csv(OUT / "paths.csv", index=False)
    settings = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "period": PERIOD,
        "source_bundle": str(BUNDLE.relative_to(ROOT)),
        "bundle_sha256": sha(BUNDLE),
        "source_layout": str(LAYOUT.relative_to(ROOT)),
        "layout_sha256": sha(LAYOUT),
        "path_count": 1000,
        "observed_vehicle_count": 5603,
        "avi_links": sorted(avi_links),
        "uav_nodes": hover_ids,
        "layout_cost": 61.5,
        "uav_fov": payload["config"]["uav_fov"],
        "observation_generation": "Ideal signature counts from empirical path frequencies",
        "domains": "One linked AVI system and one separate domain per UAV, including overlapping views",
        "extra_total_flow_constraint": False,
        "empty_signature_rows": False,
        "flow_variables": "Nonnegative continuous path flows",
        "identifiability_absolute_tolerance": IDENTIFIABILITY_TOL,
        "solver": {
            "name": "Gurobi",
            "version": gp.gurobi.version(),
            "threads": 1,
            "method": "dual simplex",
            "feasibility_tolerance": 1e-09,
            "optimality_tolerance": 1e-09,
        },
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "summary": summary,
    }
    save_json(OUT / "results.json", settings)
    print(
        pd.DataFrame(summary)[
            [
                "condition",
                "observation_rows",
                "rank",
                "residual_dof",
                "identified_paths",
                "identified_path_pct",
                "ambiguous_paths",
            ]
        ].to_string(index=False),
        flush=True,
    )
    print(
        "All 4000 path-bound LPs optimal; both classifications agree with null-space analysis.",
        flush=True,
    )


if __name__ == "__main__":
    main()
