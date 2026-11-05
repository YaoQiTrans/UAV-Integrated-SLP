"""Stratified path-omission experiments for Appendix G."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import argparse
import hashlib
import json
import os
import pickle
import platform
from datetime import datetime, timezone

import gurobipy as gp
import numpy as np
import pandas as pd
from src.config import Config
from src.models.static_solver import StaticSolver

RATES = (0.05, 0.1, 0.2)
SEEDS = (11, 22, 33, 44, 55)
PERIOD = "period_1"
CATEGORIES = ("unobserved", "aliased", "unmatched")


class HoldoutSolver(StaticSolver):

    @staticmethod
    def _logical_sieve(rows):
        """The existing subset sieve with a deterministic order for tied rows."""
        kept = []
        for row in sorted(set(rows), key=lambda x: (len(x), tuple(sorted(x)))):
            if not any((previous.issubset(row) for previous in kept)):
                kept.append(row)
        return kept


def make_holdouts(flows, path_ids, seed):
    ranked = np.array(sorted(range(len(flows)), key=lambda p: (-flows[p], path_ids[p])))
    strata = np.array_split(ranked, 5)
    rng = np.random.default_rng(seed)
    shuffled = [rng.permutation(group) for group in strata]
    result = {}
    for rate in RATES:
        selected = np.concatenate([group[: int(round(rate * len(group)))] for group in shuffled])
        selected = np.sort(selected)
        result[rate] = selected
    return result


def is_empty(signature):
    avi, uav = signature
    return not avi and (not any(uav))


def decode(signatures, flows, retained):
    """Return exact-match assignments and vehicle-weighted holdout outcomes."""
    n = len(flows)
    retained = set(map(int, retained))
    dictionary = {}
    for p in sorted(retained):
        signature = signatures[p]
        dictionary[signature] = p
    estimated = np.zeros(n, dtype=np.int64)
    categories, assigned = ([], [])
    for p, (signature, flow) in enumerate(zip(signatures, flows)):
        if is_empty(signature):
            category, target = ("unobserved", None)
        elif signature in dictionary:
            target = dictionary[signature]
            category = "retained" if p in retained else "aliased"
            estimated[target] += int(flow)
        else:
            category, target = ("unmatched", None)
        categories.append(category)
        assigned.append(target)
    withheld = sorted(set(range(n)) - retained)
    known = sorted(retained)
    total_flow = int(np.sum(flows))
    withheld_flow = int(np.sum(flows[withheld]))
    known_flow = int(np.sum(flows[known]))
    metrics = {
        "retained_paths": len(known),
        "withheld_paths": len(withheld),
        "pool_vehicles": total_flow,
        "retained_vehicles": known_flow,
        "withheld_vehicles": withheld_flow,
        "withheld_flow_pct": 100 * withheld_flow / total_flow,
        "retained_flow_wape_pct": 100
        * float(np.abs(estimated[known] - flows[known]).sum())
        / known_flow,
    }
    for category in CATEGORIES:
        indices = [p for p in withheld if categories[p] == category]
        count = int(np.sum(flows[indices]))
        metrics[category + "_paths"] = len(indices)
        metrics[category + "_vehicles"] = count
        metrics[category + "_withheld_flow_pct"] = (
            100 * count / withheld_flow if withheld_flow else None
        )
    return (metrics, categories, assigned, estimated)


def scalar(value):
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(type(value).__name__)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/results/revision_R1/cost_1_3p5_1p3_static/path_holdout",
    )
    parser.add_argument("--cost-uav", type=float, default=None)
    args = parser.parse_args()
    cfg = Config()
    if args.cost_uav is not None:
        if args.cost_uav <= 0:
            parser.error("--cost-uav must be positive")
        cfg.COST_UAV = args.cost_uav
    cfg.MIP_GAP = 0.0
    bundle_path = ROOT / "output/preprocessed/preprocessed_data_bundle.pkl"
    with bundle_path.open("rb") as stream:
        bundle = pickle.load(stream)
    sub = bundle["subnetwork_data"]
    frame = bundle["dynamic_params"]["period_frames"][PERIOD].reset_index(drop=True)
    flows = frame.flow_count.to_numpy(dtype=np.int64)
    path_ids = frame.path_id.astype(str).tolist()
    sequences = bundle["path_link_sequences_by_period"][PERIOD]
    incidence = bundle["inc_matrix_by_period"][PERIOD].tocsr()
    eta = bundle["eta_by_period"][PERIOD].tocsr()
    uav_signatures = bundle["uav_signatures_by_period"][PERIOD]
    link_ids = sub["df_link_sub"].link_id.tolist()
    link_lookup = {link_id: idx for idx, link_id in enumerate(link_ids)}
    hover_ids = sub["df_candidate_nodes_sub"].node_id.tolist()
    pool_records = frame[["path_id", "flow_count", "path_links"]].to_dict("records")
    settings = {
        "period": PERIOD,
        "date": "2018-10-29",
        "time": "08:00--08:30",
        "pool_paths": len(frame),
        "pool_vehicles": int(flows.sum()),
        "candidate_links": len(link_ids),
        "hover_candidates": len(hover_ids),
        "holdout_rates": [0.0, *RATES],
        "sampling_seeds": list(SEEDS),
        "strata": "five equal-sized groups ranked by decreasing path frequency, ties by path_id",
        "nested_within_seed": True,
        "cost_avi": cfg.COST_AVI,
        "cost_uav": cfg.COST_UAV,
        "uav_fov": cfg.UAV_FOV,
        "model": "static AGSLM with HCRA",
        "avi_signature": "unordered link incidence at selected AVI sites",
        "uav_signature": "ordered local link sequence at each selected UAV site",
        "time_limit": cfg.TIME_LIMIT,
        "mip_gap": cfg.MIP_GAP,
        "gurobi_seed": 0,
        "threads": 4,
        "python_hash_seed": os.getenv("PYTHONHASHSEED"),
        "python": platform.python_version(),
        "gurobi": list(gp.gurobi.version()),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "bundle_sha256": hashlib.sha256(bundle_path.read_bytes()).hexdigest(),
        "category_denominator": "withheld vehicle flow, percentages computed per run",
        "wape_denominator": "true retained-path vehicle flow in the fixed evaluation pool",
        "summary": "arithmetic mean and sample SD across five seeds, reference solved once",
    }
    gp.setParam("OutputFlag", 0)
    gp.setParam("Seed", 0)
    gp.setParam("Threads", 4)
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(0.0, None, np.array([], dtype=int))]
    for seed in SEEDS:
        jobs.extend(
            ((rate, seed, held) for rate, held in make_holdouts(flows, path_ids, seed).items())
        )
    run_records, details, solutions = ([], [], [])
    started = datetime.now(timezone.utc).isoformat()
    for job_number, (rate, seed, withheld) in enumerate(jobs, 1):
        run_id = "reference" if seed is None else f"holdout_{int(rate * 100):02d}_seed_{seed}"
        retained = np.setdiff1d(np.arange(len(frame)), withheld)
        train_data = {
            "sub_incidence_matrix": incidence[retained, :],
            "eta_matrix": eta[:, retained],
            "uav_signatures": {j: [uav_signatures[j][p] for p in retained] for j in hover_ids},
            "path_link_sequences": [sequences[p] for p in retained],
            "df_link_sub": sub["df_link_sub"],
            "df_candidate_nodes_sub": sub["df_candidate_nodes_sub"],
        }
        print(f"[{job_number}/{len(jobs)}] {run_id}: optimizing {len(retained)} paths", flush=True)
        result = HoldoutSolver(train_data, cfg).solve(
            model_type="AGSLM", use_sieve=True, output_flag=0
        )
        if result["solver_status"] != "OPTIMAL":
            raise RuntimeError(f"{run_id} did not reach optimality: {result['solver_status']}")
        avi_indices = sorted((link_lookup[a] for a in result["avi_solution"]))
        selected_hovers = [j for j in hover_ids if j in set(result["uav_solution"])]
        signatures = []
        for p in range(len(frame)):
            links = set(sequences[p])
            signatures.append(
                (
                    tuple((a for a in avi_indices if a in links)),
                    tuple((tuple(uav_signatures[j][p]) for j in selected_hovers)),
                )
            )
        metrics, categories, assigned, estimated = decode(signatures, flows, retained)
        record = {
            "run_id": run_id,
            "holdout_rate": rate,
            "sampling_seed": seed,
            "status": result["solver_status"],
            "mip_gap": result["mip_gap"],
            "cost": result["obj_val"],
            "avi_count": result["avi_count"],
            "uav_count": result["uav_count"],
            "runtime_seconds": result["total_time_sec"],
            **metrics,
        }
        run_records.append(record)
        solutions.append(
            {
                "run_id": run_id,
                "withheld_path_ids": [path_ids[p] for p in withheld],
                "solution": result,
            }
        )
        for p in range(len(frame)):
            details.append(
                {
                    "run_id": run_id,
                    "path_id": path_ids[p],
                    "true_flow": int(flows[p]),
                    "withheld": p not in set(retained),
                    "category": categories[p],
                    "assigned_path_id": path_ids[assigned[p]] if assigned[p] is not None else None,
                    "estimated_flow": int(estimated[p]) if p in set(retained) else None,
                }
            )
        print(
            f"  cost={record['cost']:g}, omitted flow={metrics['withheld_flow_pct']:.2f}%, retained-flow WAPE={metrics['retained_flow_wape_pct']:.2f}%",
            flush=True,
        )
        pd.DataFrame(run_records).to_csv(output / "runs.csv", index=False)
        pd.DataFrame(details).to_csv(output / "path_outcomes.csv", index=False)
        payload = {
            "started_utc": started,
            "settings": settings,
            "evaluation_pool": pool_records,
            "runs": solutions,
        }
        (output / "results.json").write_text(
            json.dumps(payload, indent=2, default=scalar), encoding="utf-8"
        )
    runs = pd.DataFrame(run_records)
    metrics_to_summarize = [
        "cost",
        "avi_count",
        "uav_count",
        "withheld_flow_pct",
        "retained_flow_wape_pct",
    ]
    metrics_to_summarize += [c + "_withheld_flow_pct" for c in CATEGORIES]
    summary = []
    for rate, group in runs.groupby("holdout_rate", sort=True):
        row = {
            "holdout_rate": rate,
            "runs": len(group),
            "retained_paths": int(group.retained_paths.iloc[0]),
        }
        for metric in metrics_to_summarize:
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_sd"] = group[metric].std(ddof=1) if len(group) > 1 else None
        summary.append(row)
    summary = pd.DataFrame(summary)
    summary.to_csv(output / "summary.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    print(f"Completed {len(jobs)} optimal layouts. Results: {output}", flush=True)


if __name__ == "__main__":
    main()
