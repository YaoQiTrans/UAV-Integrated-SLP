"""HCRA ablation and path-count experiments at costs 1/3.5/1.3."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
import pickle
import subprocess
import traceback

import gurobipy as gp
import pandas as pd
from experiments.common import constraint_strategies as strategies
from experiments.common.case_study_utils import json_safe
from src.config import Config
from experiments.common.experiment_utils import require_solution, match_parameters
from src.models.mp_agslm_solver import MPAGSLMSolver

OUT = ROOT / "output/results/revision_R1/cost_1_3p5_1p3_computational"
BUNDLE = ROOT / "output/preprocessed/preprocessed_data_bundle.pkl"
COSTS = {"avi": 1.0, "uav": 3.5, "dock": 1.3}
SETTINGS = {"Threads": 1, "Seed": 42, "TimeLimit": 3600, "MIPGap": 0.0001, "Presolve": -1}


def stamp():
    return datetime.now(timezone.utc).isoformat()


def save(path, value):
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(value), ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def jobs():
    first = [(1000, s) for s in ("full_hcra", "geometric_only", "logical_only", "baseline")]
    return first + [(k, s) for k in range(50, 1000, 50) for s in ("full_hcra", "baseline")]


def key(k, strategy):
    return f"k{k:04d}_{strategy}"


def provenance():
    return {
        "bundle_sha256": sha(BUNDLE),
        "costs": COSTS,
        "solver_settings": SETTINGS,
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
    }


def case_bundle(k):
    with BUNDLE.open("rb") as f:
        b = pickle.load(f)
    nodes = strategies.resolve_candidate_nodes(b)
    inc = {
        p: strategies.slice_incidence_matrix(m, k)
        for p, m in strategies.resolve_inc_by_period(b).items()
    }
    eta = {
        p: strategies.slice_eta_matrix(m, k) for p, m in strategies.resolve_eta_by_period(b).items()
    }
    sig = {
        p: strategies.slice_signatures(v, nodes, k)
        for p, v in strategies.resolve_uav_signatures_by_period(b).items()
    }
    return (strategies.build_solver_bundle(b, inc, eta, sig), nodes, inc, sig)


class ComputationalSolver(MPAGSLMSolver):

    def _extract_solution(self, **kwargs):
        r = super()._extract_solution(**kwargs)
        m = kwargs["model"]
        r.update(
            objective_bound=float(m.ObjBound),
            solution_count=int(m.SolCount),
            model_rows=int(m.NumConstrs),
            model_variables=int(m.NumVars),
            model_nonzeros=int(m.NumNZs),
        )
        return r


def run_case(k, strategy):
    assert os.environ.get("PYTHONHASHSEED") == "0"
    target = OUT / "cases" / f"{key(k, strategy)}.json"
    info = provenance()
    if target.exists():
        old = json.loads(target.read_text(encoding="utf-8"))
        match_parameters(old["provenance"], info, ("bundle_sha256", "costs", "solver_settings"))
        return
    b, nodes, inc, sig = case_bundle(k)
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV, cfg.COST_DOCK = (1.0, 3.5, 1.3)
    cfg.TIME_LIMIT, cfg.MIP_GAP = (3600, 0.0001)
    print(stamp(), "START", key(k, strategy), flush=True)
    rows, prep, period_counts = ({}, 0.0, {})
    for p, matrix in inc.items():
        rows[p], elapsed = strategies.prepare_period_constraints(
            matrix, nodes, sig[p], strategy, 50000
        )
        prep += elapsed
        period_counts[p] = len(rows[p])
    parameters = {
        **SETTINGS,
        "LogToConsole": 0,
        "LogFile": str((OUT / "logs" / f"{key(k, strategy)}.gurobi.log").relative_to(ROOT)),
    }
    r = ComputationalSolver(b, cfg).solve(
        use_sieve=False,
        distinguishability_rows_by_period=rows,
        output_flag=1,
        solver_params=parameters,
    )
    require_solution(r)
    total_pairs = sum((m.shape[0] * (m.shape[0] - 1) // 2 for m in inc.values()))
    metrics = {
        "strategy": strategy,
        "requested_path_count_per_period": k,
        "constraints": sum(period_counts.values()),
        "final_row_count": sum(period_counts.values()),
        "total_pair_rows": total_pairs,
        "preprocessing_time_sec": prep,
        "model_build_time_sec": r["model_build_time_sec"],
        "optimizer_time_sec": r["optimizer_time_sec"],
        "solve_time_sec": r["solve_time_sec"],
        "total_time_sec": prep + r["total_time_sec"],
        "status": r["solver_status"],
        "objective_value": r["obj_val"],
        "objective_bound": r["objective_bound"],
        "mip_gap": r["mip_gap"],
        "node_count": r["node_count"],
        "iter_count": r["iter_count"],
        "reduction_ratio_vs_baseline": sum(period_counts.values()) / total_pairs,
    }
    save(
        target,
        {
            "case": key(k, strategy),
            "provenance": info,
            "completed_at": stamp(),
            "metrics": metrics,
            "result": r,
            "row_counts_by_period": period_counts,
            "gurobi_version": gp.gurobi.version(),
        },
    )
    print(stamp(), "DONE", json.dumps(metrics), flush=True)


def export(active=None, error=None):
    records = []
    for k, strategy in jobs():
        p = OUT / "cases" / f"{key(k, strategy)}.json"
        if p.exists():
            records.append(json.loads(p.read_text(encoding="utf-8")))
    frame = pd.DataFrame([r["metrics"] for r in records])
    if len(frame):
        frame.to_csv(OUT / "all_results.csv", index=False)
        frame[frame.requested_path_count_per_period == 1000].to_csv(
            OUT / "ablation_results_k1000.csv", index=False
        )
        frame[frame.strategy.isin(["baseline", "full_hcra"])].sort_values(
            ["requested_path_count_per_period", "strategy"]
        ).to_csv(OUT / "pneuma_path_count_sensitivity_results.csv", index=False)
    save(
        OUT / "status.json",
        {
            "updated_at": stamp(),
            "expected": len(jobs()),
            "completed": len(records),
            "complete": len(records) == len(jobs()),
            "active": active,
            "error": error,
            "missing": [
                key(k, s) for k, s in jobs() if not (OUT / "cases" / f"{key(k, s)}.json").exists()
            ],
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", nargs=2, metavar=("K", "STRATEGY"))
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument(
        "--only-k",
        type=int,
        choices=range(50, 1001, 50),
        help="Run only pending strategies for this path count.",
    )
    args = parser.parse_args()
    for sub in ("cases", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    if args.case:
        if (int(args.case[0]), args.case[1]) not in jobs():
            parser.error("--case must select one of the configured path-count/strategy pairs")
        run_case(int(args.case[0]), args.case[1])
        return
    if args.export_only:
        export()
        return
    for k, strategy in jobs():
        if args.only_k is not None and k != args.only_k:
            continue
        name = key(k, strategy)
        export(active=name)
        try:
            with (OUT / "logs" / f"{name}.stdout.log").open("a", encoding="utf-8") as f:
                subprocess.run(
                    [
                        sys.executable,
                        "-u",
                        str(Path(__file__).resolve()),
                        "--case",
                        str(k),
                        strategy,
                    ],
                    cwd=ROOT,
                    stdout=f,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "PYTHONHASHSEED": "0",
                        "PYTHONIOENCODING": "utf-8",
                        "OPENBLAS_NUM_THREADS": "1",
                        "OMP_NUM_THREADS": "1",
                        "MKL_NUM_THREADS": "1",
                    },
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                    check=True,
                )
        except Exception:
            export(active=name, error=traceback.format_exc())
            raise
    export()
    complete = json.loads((OUT / "status.json").read_text(encoding="utf-8"))["complete"]
    print(
        "ALL 42 COMPUTATIONAL CASES COMPLETE" if complete else "REQUESTED CASES FINISHED",
        flush=True,
    )


if __name__ == "__main__":
    main()
