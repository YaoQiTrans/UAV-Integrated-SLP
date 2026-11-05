"""Existing AVI selected by observed traffic volume for Appendix F."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from collections import Counter
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import pickle
import time
from experiments.common.experiment_utils import match_parameters
from experiments.case_studies.run_existing_avi_baseline import (
    ROOT,
    BUNDLE,
    COSTS,
    ExistingAVISolver,
    MPAGSLMSolver,
    config,
    fingerprint,
    gp,
    save,
    signatures,
    unique_nonempty,
    normalize_solution,
)

OUT = ROOT / "output/results/revision_R1/existing_avi_strategic"
POOL = ROOT / "output/results/revision_R1/hcra_path_structure/path_pool.json"
COUNTS = (10, 30)
SOLVER = dict(Threads=4, Seed=0, MIPGap=0.0)


def construct_ranking(bundle, pool):
    candidates = sorted((int(a) for a in bundle["subnetwork_data"]["df_link_sub"].link_id))
    periods = list(bundle["path_link_sequences_by_period"])
    by_period = {}
    for period in periods:
        rows = pool["pools"][period]
        counts = Counter()
        for row in rows:
            for link in set(row["path_links"]):
                counts[int(link)] += int(row["flow_count"])
        by_period[period] = counts
    total = {a: sum((by_period[p][a] for p in periods)) for a in candidates}
    order = sorted(candidates, key=lambda a: (-total[a], a))
    ranking = [
        dict(
            rank=i + 1,
            link_id=a,
            observed_vehicle_records=total[a],
            by_period={p: by_period[p][a] for p in periods},
        )
        for i, a in enumerate(order)
    ]
    return (ranking, {n: order[:n] for n in COUNTS})


def main():
    assert os.environ.get("PYTHONHASHSEED") == "0"
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    bundle = pickle.loads(BUNDLE.read_bytes())
    pool = json.loads(POOL.read_text(encoding="utf-8"))
    input_hash = fingerprint(BUNDLE)
    ranking, layouts = construct_ranking(bundle, pool)
    design = dict(
        scenario="balanced_k1000_d0",
        input_sha256=input_hash,
        observed_path_pool=str(POOL.relative_to(ROOT)),
        path_pool_sha256=fingerprint(POOL),
        trajectory_sources=pool["sources"],
        observed_periods=pool["sessions"],
        reconstructed_vehicle_counts=pool["valid_vehicles"],
        unique_observed_path_counts=pool["unique_observed_paths"],
        selection="Descending recorded vehicle count per link, summed over all valid reconstructed trajectories in the three periods; ascending link ID breaks ties; nested prefixes.",
        counting="Each vehicle record contributes once to each distinct traversed link in its period.",
        ranked_candidate_links=ranking,
        existing_avi_by_count=layouts,
        existing_avi_counts=COUNTS,
        candidate_avi_count=len(ranking),
        candidate_hovers=len(bundle["hover_ids"]),
        candidate_docks=len(bundle["N_d"]),
        path_counts={p: len(v) for p, v in bundle["path_link_sequences_by_period"].items()},
        costs=COSTS,
        solver=dict(time_limit=3600, threads=4, seed=0, mip_gap=0),
        objectives={"cost": "3.5*fleet+1.3*docks", "fleet": "33*fleet+docks"},
        runtime=dict(python=sys.version.split()[0], gurobi=gp.gurobi.version()),
    )
    design_path = OUT / "design.json"
    if design_path.exists():
        match_parameters(
            json.loads(design_path.read_text()),
            design,
            ("input_sha256", "costs", "existing_avi_by_count", "solver"),
        )
    else:
        save(design_path, design)
    print("DESIGN FROZEN: top-10 and top-30 observed-volume layouts", flush=True)
    print("Selected link IDs:", layouts, flush=True)
    print(
        "Selection cutoffs:",
        {n: ranking[n - 1]["observed_vehicle_records"] for n in COUNTS},
        flush=True,
    )
    gp.setParam("OutputFlag", 0)
    gp.setParam("Threads", 4)
    gp.setParam("Seed", 0)
    started = time.perf_counter()
    rows, _, _, _ = MPAGSLMSolver(bundle, config("cost", len(bundle["N_d"])))._generate_hcra_rows(
        True, None, 50000
    )
    rows = {p: sorted(v, key=lambda row: (len(row), tuple(sorted(row)))) for p, v in rows.items()}
    row_seconds = time.perf_counter() - started
    print(f"HCRA READY: {row_seconds:.2f} seconds", flush=True)
    cases = []
    for n in COUNTS:
        existing = layouts[n]
        before = {
            p: len(unique_nonempty(signatures(bundle, paths, existing, [])))
            for p, paths in bundle["path_link_sequences_by_period"].items()
        }
        records = {}
        for objective in ("cost", "fleet"):
            cfg = config(objective, len(bundle["N_d"]))
            target = OUT / "cases" / f"avi_{n}_{objective}.json"
            if target.exists():
                record = json.loads(target.read_text())
                match_parameters(
                    record,
                    {
                        "input_sha256": input_hash,
                        "existing_avi_links": existing,
                        "objective": objective,
                    },
                    ("input_sha256", "existing_avi_links", "objective"),
                )
                result = deepcopy(record["result"])
                normalize_solution(bundle, result, existing, cfg)
                print("REUSE", n, objective, flush=True)
            else:
                print("START", n, objective, flush=True)
                result = ExistingAVISolver(bundle, cfg, existing).solve(
                    distinguishability_rows_by_period=rows,
                    output_flag=1,
                    solver_params={
                        **SOLVER,
                        "LogToConsole": 0,
                        "LogFile": (OUT / "logs" / f"avi_{n}_{objective}.log")
                        .relative_to(ROOT)
                        .as_posix(),
                    },
                )
                normalize_solution(bundle, result, existing, cfg)
                record = dict(
                    existing_avi_count=n,
                    existing_avi_links=existing,
                    objective=objective,
                    input_sha256=input_hash,
                    source="new_optimization",
                    result=result,
                    before_observable_by_period=before,
                    finished_at=datetime.now(timezone.utc).isoformat(),
                )
                save(target, record)
            assert (
                result["solver_status"] == "OPTIMAL" and result["mip_gap"] == 0
            ), "Incomplete optimum"
            records[objective] = record
            print(
                "DONE",
                n,
                objective,
                result["summary"],
                "seconds",
                result["optimizer_time_sec"],
                flush=True,
            )
        r, f = (records[k]["result"] for k in ("cost", "fleet"))
        cases.append(
            dict(
                existing_avi_count=n,
                before_observable_by_period=before,
                before_observable_total=sum(before.values()),
                additional_uavs=r["summary"]["fleet_size"],
                additional_docks=r["summary"]["dock_count"],
                incremental_cost=r["obj_val"],
                minimum_fleet=f["summary"]["fleet_size"],
                docks_at_minimum_fleet=f["summary"]["dock_count"],
                cost_optimum_also_minimum_fleet=r["summary"]["fleet_size"]
                == f["summary"]["fleet_size"],
                active_uavs_by_period={p: len(v) for p, v in r["uav_deployment"].items()},
                observable_after=sum(
                    (len(v) for v in bundle["path_link_sequences_by_period"].values())
                ),
                cost_bound=r["objective_bound"],
                fleet_bound=f["objective_bound"],
                cost_gap=r["mip_gap"],
                fleet_gap=f["mip_gap"],
                cost_optimizer_seconds=r["optimizer_time_sec"],
                fleet_optimizer_seconds=f["optimizer_time_sec"],
            )
        )
        save(OUT / "progress.json", dict(cases=cases, finished_layouts=len(cases), total_layouts=2))
    payload = dict(
        design=design,
        rows_by_period={p: len(v) for p, v in rows.items()},
        shared_hcra_seconds=row_seconds,
        cases=cases,
        complete=True,
    )
    save(OUT / "results.json", payload)
    print("COMPLETE", json.dumps(cases), flush=True)


if __name__ == "__main__":
    main()
