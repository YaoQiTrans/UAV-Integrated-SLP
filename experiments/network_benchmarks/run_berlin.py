"""Run the five Berlin multi-period comparisons used in Appendix C.2."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


import argparse
import json
import time
import pandas as pd
from experiments.data_preparation.prepare_berlin_paths import OUT as INPUT, prepare
from src.models.berlin_comparison_solver import BerlinSolver, subset
from experiments.common.experiment_utils import (
    Config,
    json_safe,
    require_solution,
    match_parameters,
)

OUT = INPUT / "without_memory_limit"
JOBS = ("k1000_hcra", "k1000_baseline", "k1000_avi_only", "k1000_uav_only", "k1000_fixed_hover")
PARAMS = {"Threads": 4, "Seed": 42, "Presolve": -1, "TimeLimit": 3600, "MIPGap": 0.0}


def export(output_dir):
    rows = []
    for job in JOBS:
        path = output_dir / "cases" / f"{job}.json"
        if path.exists():
            record = json.loads(path.read_text(encoding="utf-8"))
            r, t = (record["result"], record["times"])
            rows.append(
                {
                    "job": job,
                    "status": r["solver_status"],
                    "objective": r["obj_val"],
                    "objective_bound": r["objective_bound"],
                    "mip_gap": r["mip_gap"],
                    **r.get("summary", {}),
                    "optimizer_seconds": t["optimization"],
                    "total_seconds": t["total"],
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "summary.csv", index=False)


def run(pool, design, job, output_dir):
    target = output_dir / "cases" / f"{job}.json"
    if target.exists():
        record = json.loads(target.read_text(encoding="utf-8"))
        if record.get("experiment"):
            match_parameters(
                record["experiment"],
                {
                    "costs": design["costs"],
                    "indices": design["cases"]["1000"]["indices"],
                    "solver": PARAMS,
                },
                ("costs", "indices", "solver"),
            )
        require_solution(record["result"])
        print("REUSE", job, record["result"]["solver_status"])
        return
    bundle = subset(pool, design["cases"]["1000"])
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV, cfg.COST_DOCK = (1.0, 3.5, 1.3)
    cfg.TIME_LIMIT, cfg.MIP_GAP = (3600, 0.0)
    cfg.UAV_FLEET_SIZE_LIMIT = max(map(len, bundle["N_d"].values()))
    start = time.perf_counter()
    solver = BerlinSolver(bundle, cfg, job[len("k1000_") :])
    setup = time.perf_counter() - start
    result = solver.solve(
        output_flag=1,
        solver_params={
            **PARAMS,
            "LogToConsole": 0,
            "LogFile": str(output_dir / "logs" / f"{job}.log"),
        },
    )
    require_solution(result)
    streamed = sum((s.generation_seconds for s in solver.streams))
    record = {
        "job": job,
        "result": result,
        "experiment": {
            "costs": design["costs"],
            "indices": design["cases"]["1000"]["indices"],
            "solver": PARAMS,
        },
        "row_counts": solver.statistics,
        "times": {
            "preprocessing": solver.rows_preparation_seconds + streamed,
            "solver_setup": setup,
            "model_build": result["model_build_time_sec"] - streamed,
            "optimization": result["optimizer_time_sec"],
            "total": setup + result["total_time_sec"],
        },
    }
    target.write_text(json.dumps(json_safe(record), indent=2), encoding="utf-8")
    print("DONE", job, result["solver_status"], result["obj_val"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, default=INPUT)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--case", choices=JOBS)
    parser.add_argument("--export-only", action="store_true")
    args = parser.parse_args()
    for folder in ("cases", "logs"):
        (args.output_dir / folder).mkdir(parents=True, exist_ok=True)
    if not args.export_only:
        pool, design = prepare(args.input_dir)
        for job in [args.case] if args.case else JOBS:
            run(pool, design, job, args.output_dir)
    export(args.output_dir)


if __name__ == "__main__":
    main()
