"""Ten nested random existing-AVI layouts for Appendix F."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import pickle
import statistics
import time
import numpy as np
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

OUT = ROOT / "output/results/revision_R1/existing_avi_repeats"
ORIGINAL = ROOT / "output/results/revision_R1/existing_avi_extension"
SEEDS = tuple(range(42, 52))
COUNTS = (10, 30)
SOLVER = dict(Threads=4, Seed=0, MIPGap=0.0)


def stats(values):
    return dict(mean=statistics.mean(values), minimum=min(values), maximum=max(values))


def main():
    assert os.environ.get("PYTHONHASHSEED") == "0"
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    bundle = pickle.loads(BUNDLE.read_bytes())
    input_hash = fingerprint(BUNDLE)
    link_ids = sorted(bundle["subnetwork_data"]["df_link_sub"].link_id.tolist())
    layouts = {}
    for seed in SEEDS:
        order = np.random.default_rng(seed).permutation(link_ids).tolist()
        layouts[seed] = {n: order[:n] for n in COUNTS}
    design = dict(
        scenario="balanced_k1000_d0",
        input_sha256=input_hash,
        costs=COSTS,
        random_seeds=SEEDS,
        repetitions_per_nonzero_count=len(SEEDS),
        existing_avi_counts=COUNTS,
        selection="numpy.default_rng(seed).permutation(sorted(candidate_link_ids)); nested prefixes",
        existing_avi_by_seed_and_count=layouts,
        baseline_note="One fixed zero-AVI baseline; not treated as ten independent repetitions.",
        candidate_avi_count=len(link_ids),
        candidate_hovers=len(bundle["hover_ids"]),
        candidate_docks=len(bundle["N_d"]),
        path_counts={p: len(v) for p, v in bundle["path_link_sequences_by_period"].items()},
        solver=dict(time_limit=3600, threads=4, seed=0, mip_gap=0),
        objective_note="Cost: 3.5*fleet+1.3*docks. Fleet check: (|D|+1)*fleet+docks.",
        runtime=dict(
            python=sys.version.split()[0], numpy=np.__version__, gurobi=gp.gurobi.version()
        ),
    )
    if (OUT / "design.json").exists():
        match_parameters(
            json.loads((OUT / "design.json").read_text()),
            design,
            ("input_sha256", "costs", "existing_avi_by_seed_and_count", "solver"),
        )
    else:
        save(OUT / "design.json", design)
    print("DESIGN FROZEN: 10 seeds, 20 nonzero AVI layouts, one baseline", flush=True)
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
    jobs = [(None, 0, [])] + [(s, n, layouts[s][n]) for s in SEEDS for n in COUNTS]
    for seed, n, existing in jobs:
        tag = "baseline" if seed is None else f"seed_{seed}_avi_{n}"
        before = {
            p: len(unique_nonempty(signatures(bundle, paths, existing, [])))
            for p, paths in bundle["path_link_sequences_by_period"].items()
        }
        records = {}
        for objective in ("cost", "fleet"):
            cfg = config(objective, len(bundle["N_d"]))
            target = OUT / "cases" / f"{tag}_{objective}.json"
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
                assert result["solver_status"] == "OPTIMAL" and result["mip_gap"] == 0
                print("REUSE", tag, objective, flush=True)
            else:
                source = "new_optimization"
                print("START", tag, objective, flush=True)
                if (n == 0 or seed == 42) and (
                    ORIGINAL / "cases" / f"avi_{n}_{objective}.json"
                ).exists():
                    old_path = ORIGINAL / "cases" / f"avi_{n}_{objective}.json"
                    old = json.loads(old_path.read_text())
                    result = deepcopy(old["result"])
                    source = old_path.relative_to(ROOT).as_posix()
                else:
                    result = ExistingAVISolver(bundle, cfg, existing).solve(
                        distinguishability_rows_by_period=rows,
                        output_flag=1,
                        solver_params={
                            **SOLVER,
                            "LogToConsole": 0,
                            "LogFile": (OUT / "logs" / f"{tag}_{objective}.log")
                            .relative_to(ROOT)
                            .as_posix(),
                        },
                    )
                normalize_solution(bundle, result, existing, cfg)
                record = dict(
                    random_seed=seed,
                    existing_avi_count=n,
                    existing_avi_links=existing,
                    objective=objective,
                    input_sha256=input_hash,
                    source=source,
                    result=result,
                    before_observable_by_period=before,
                    finished_at=datetime.now(timezone.utc).isoformat(),
                )
                save(target, record)
                assert (
                    result["solver_status"] == "OPTIMAL" and result["mip_gap"] == 0
                ), "Incomplete optimum"
                print(
                    "DONE",
                    tag,
                    objective,
                    "fleet",
                    result["summary"]["fleet_size"],
                    "docks",
                    result["summary"]["dock_count"],
                    "obj",
                    result["obj_val"],
                    flush=True,
                )
            records[objective] = record
        r, f = (records[k]["result"] for k in ("cost", "fleet"))
        cases.append(
            dict(
                random_seed=seed,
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
        save(
            OUT / "progress.json",
            dict(cases=cases, finished_layouts=len(cases), total_layouts=len(jobs)),
        )
        print(f"PROGRESS {len(cases)}/{len(jobs)} layouts", flush=True)
    baseline = cases[0]
    metrics = [
        "before_observable_total",
        "additional_uavs",
        "additional_docks",
        "incremental_cost",
        "minimum_fleet",
    ]
    aggregates = []
    for n in (0,) + COUNTS:
        group = [c for c in cases if c["existing_avi_count"] == n]
        aggregates.append(
            dict(
                existing_avi_count=n,
                layout_count=len(group),
                **{key: stats([c[key] for c in group]) for key in metrics},
                layouts_with_fewer_uavs=sum(
                    (c["minimum_fleet"] < baseline["minimum_fleet"] for c in group)
                ),
                layouts_with_lower_cost=sum(
                    (c["incremental_cost"] < baseline["incremental_cost"] - 1e-06 for c in group)
                ),
                cost_optimum_always_minimum_fleet=all(
                    (c["cost_optimum_also_minimum_fleet"] for c in group)
                ),
            )
        )
    payload = dict(
        design=design,
        rows_by_period={p: len(v) for p, v in rows.items()},
        shared_hcra_seconds=row_seconds,
        cases=cases,
        aggregates=aggregates,
        complete=True,
    )
    save(OUT / "results.json", payload)
    print("COMPLETE", json.dumps(aggregates), flush=True)


if __name__ == "__main__":
    main()
