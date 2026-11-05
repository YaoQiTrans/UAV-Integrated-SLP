"""Multi-period, budget and infrastructure sensitivity experiments."""

from __future__ import annotations
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from datetime import datetime, timezone
import json
import os
import pickle
import subprocess
import traceback
from experiments.common.experiment_utils import (
    ROOT,
    Config,
    COSTS,
    HorizonExperimentSolver,
    RestrictedMPSolver,
    fingerprint,
    gp,
    json_safe,
    signatures,
    unique_nonempty,
    WarmBudget,
    infrastructure_bundle,
    require_solution,
    match_parameters,
)
from experiments.common.experiment_utils import pathset_metrics

OUT = ROOT / "output/results/revision_R1/cost_1_3p5_1p3_multi"
BASE = "balanced_k1000_d0"
RADII = (250, 500, 750, 1000)
DOCK_COSTS = (0.65, 1.3, 1.95, 2.6, 3.9)
RATIOS = (0.05, 0.15, 0.3)
SEEDS = (11, 22, 33, 42, 55)


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")
    temp.replace(path)


def load(path):
    return json.loads(path.read_text(encoding="utf-8"))


def normalize(result):
    r = deepcopy(result)
    for field in ("fleet_allocation", "fleet_size_by_dock", "hover_to_dock_assignment"):
        if field in r:
            r[field] = {int(k): v for k, v in r[field].items()}
    return r


def jobs():
    answer = []
    for k in (200, 400, 600, 800, 1000):
        for delta in (0, 25, 50):
            scenario = f"balanced_k{k}_d{delta}"
            for model in ("mp", "horizon"):
                answer.append(
                    dict(
                        key=f"{scenario}_{model}",
                        family="balanced",
                        scenario=scenario,
                        model=model,
                        k=k,
                        delta=delta,
                    )
                )
    for percent in range(90, 10, -10):
        answer.append(
            dict(
                key=f"budget_{percent}",
                family="budget",
                scenario=BASE,
                model="budget",
                budget_ratio=percent / 100,
            )
        )
    for ratio in RATIOS:
        for seed in SEEDS:
            answer.append(
                dict(
                    key=f"candidates_{round(ratio * 100)}_seed_{seed}",
                    family="dock_candidates",
                    scenario=BASE,
                    model="mp",
                    candidate_ratio=ratio,
                    seed=seed,
                )
            )
    for radius in RADII:
        answer.append(
            dict(
                key=f"radius_{radius}",
                family="service_radius",
                scenario=BASE,
                model="mp",
                service_radius_m=radius,
            )
        )
    for cost in DOCK_COSTS:
        answer.append(
            dict(
                key=f"dock_cost_{cost:g}",
                family="dock_cost",
                scenario=BASE,
                model="mp",
                dock_unit_cost=cost,
            )
        )
    return answer


def make_cfg(job):
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV = (COSTS["avi"], COSTS["uav"])
    cfg.COST_DOCK = job.get("dock_unit_cost", COSTS["dock"])
    cfg.TIME_LIMIT, cfg.MIP_GAP = (3600, 0.0)
    return cfg


def result_metrics(bundle, r, model):
    summary = r.get("summary", r)
    return dict(
        status=r.get("solver_status", r.get("status")),
        objective=r.get("obj_val", r.get("objective_value")),
        objective_bound=r["objective_bound"],
        mip_gap=r["mip_gap"],
        avi_count=summary.get("avi_count", len(r.get("selected_avi_links", []))),
        dock_count=summary.get("dock_count", len(r.get("selected_docks", []))),
        fleet_size=summary.get("fleet_size", sum(r.get("fleet_size_by_dock", {}).values())),
        candidate_docks=len(bundle["N_d"]),
        reachable_hovers=sum((bool(ds) for ds in bundle["D_j"].values())),
        dock_hover_pairs=sum(map(len, bundle["N_d"].values())),
        selected_hover_count_union=summary.get(
            "selected_hover_count_union", len(r.get("selected_hover_points", []))
        ),
        optimizer_seconds=r.get("optimizer_time_sec"),
        total_seconds=r.get("total_time_sec", r.get("solve_time_sec")),
        **(
            {
                k: r[k]
                for k in (
                    "budget",
                    "budget_used",
                    "observable_path_period_count",
                    "observable_path_period_ratio",
                )
            }
            if model == "budget"
            else {}
        ),
    )


def budget_seed(bundle, budget):
    """Best feasible saved layout after repricing and full signature evaluation.

    These layouts only initialize the unchanged MIP, not replace its solution.
    A layout from a lower budget is eligible for every higher-budget case.
    """
    candidates = [load(p)["result"] for p in sorted((OUT / "cases").glob("budget_*.json"))]
    periods = list(bundle["path_link_sequences_by_period"])
    best = dict(
        avi_deployment=[],
        dock_deployment=[],
        fleet_allocation={},
        uav_deployment={p: [] for p in periods},
        micro_cycles={p: [] for p in periods},
        observable_paths_by_period={p: [] for p in periods},
    )
    best_count = 0
    for original in candidates:
        r = normalize(original)
        cost = (
            len(r["avi_deployment"])
            + 3.5 * sum(r["fleet_allocation"].values())
            + 1.3 * len(r["dock_deployment"])
        )
        if cost > budget + 1e-06:
            continue
        r["observable_paths_by_period"] = {
            p: sorted(
                unique_nonempty(
                    signatures(bundle, paths, r["avi_deployment"], r["uav_deployment"][p])
                )
            )
            for p, paths in bundle["path_link_sequences_by_period"].items()
        }
        count = sum(map(len, r["observable_paths_by_period"].values()))
        if count > best_count:
            best, best_count = (r, count)
    return (best, best_count)


def run_group(group):
    assert os.environ.get("PYTHONHASHSEED") == "0"
    os.chdir(ROOT)
    gp.setParam("OutputFlag", 0)
    gp.setParam("Threads", 4)
    gp.setParam("Seed", 0)
    bundles, cached_rows = ({}, {})
    for job in group:
        key, scenario = (job["key"], job["scenario"])
        path = ROOT / "output/preprocessed" / f"preprocessed_data_bundle_{scenario}.pkl"
        if scenario not in bundles:
            bundles[scenario] = pickle.loads(path.read_bytes())
        base = bundles[scenario]
        cfg = make_cfg(job)
        bundle = base
        if job["family"] in ("dock_candidates", "service_radius", "dock_cost"):
            bundle = infrastructure_bundle(
                base,
                job.get("service_radius_m", 500),
                job.get("candidate_ratio", 0.15),
                job.get("seed", 42),
            )
        costs = dict(avi=cfg.COST_AVI, uav=cfg.COST_UAV, dock=cfg.COST_DOCK)
        inputs = dict(path=str(path.relative_to(ROOT)), sha256=fingerprint(path))
        target = OUT / "cases" / f"{key}.json"
        if target.exists():
            record = load(target)
            match_parameters(
                record, {"job": job, "costs": costs, "input": inputs}, ("job", "costs", "input")
            )
            require_solution(record["result"])
            print("RESUME " + key, flush=True)
            continue
        print(datetime.now().isoformat(timespec="seconds"), "START", key, flush=True)
        source = "new_optimization"
        if job["model"] == "horizon":
            gp.setParam("LogFile", (OUT / "logs" / f"{key}.log").relative_to(ROOT).as_posix())
            result = HorizonExperimentSolver(bundle, cfg).solve(output_flag=1, threads=4)
        elif job["model"] == "budget":
            anchor_path = OUT / "cases" / f"{BASE}_mp.json"
            if anchor_path.exists():
                anchor = normalize(load(anchor_path)["result"])
            else:
                anchor = RestrictedMPSolver(bundle, cfg, "joint").solve(
                    output_flag=0, solver_params={"Threads": 4, "Seed": 0}
                )
            require_solution(anchor)
            if anchor["solver_status"] != "OPTIMAL":
                raise RuntimeError(
                    "The full-observability reference must be optimal before setting relative budgets."
                )
            budget = job["budget_ratio"] * anchor["obj_val"]
            seed, count = budget_seed(bundle, budget)
            result = WarmBudget(bundle, cfg, "joint", seed).solve(
                budget=budget,
                output_flag=1,
                solver_params={
                    "Threads": 4,
                    "Seed": 0,
                    "MIPGap": 0.0,
                    "LogToConsole": 0,
                    "LogFile": (OUT / "logs" / f"{key}.log").relative_to(ROOT).as_posix(),
                },
            )
            result["warm_start_observable_count"] = count
            result["full_observability_cost"] = anchor["obj_val"]
        else:
            solver = RestrictedMPSolver(bundle, cfg, "joint")
            if scenario not in cached_rows:
                rows, _, _, _ = solver._generate_hcra_rows(True, None, 50000)
                cached_rows[scenario] = {
                    p: sorted(v, key=lambda row: (len(row), tuple(sorted(row))))
                    for p, v in rows.items()
                }
            result = solver.solve(
                distinguishability_rows_by_period=cached_rows[scenario],
                output_flag=1,
                solver_params={
                    "Threads": 4,
                    "Seed": 0,
                    "MIPGap": 0.0,
                    "LogToConsole": 0,
                    "LogFile": (OUT / "logs" / f"{key}.log").relative_to(ROOT).as_posix(),
                },
            )
        assert result.get("solution_count", 0) > 0, (key, "no incumbent")
        require_solution(result)
        metrics = result_metrics(bundle, result, job["model"])
        record = dict(
            job=job,
            costs=costs,
            input=inputs,
            source=source,
            finished_at=datetime.now(timezone.utc).isoformat(),
            result=result,
            metrics=metrics,
            candidate_dock_ids=list(bundle["N_d"]),
            gurobi_version=gp.gurobi.version(),
            solver_settings=dict(time_limit=cfg.TIME_LIMIT, threads=4, mip_gap=0, seed=0),
        )
        if job["family"] in ("balanced", "imbalance"):
            record["pathset_metrics"] = {**pathset_metrics(bundle), "scenario_name": scenario}
        save(target, record)
        print(
            datetime.now().isoformat(timespec="seconds"),
            "DONE",
            key,
            json.dumps(metrics),
            flush=True,
        )
    return [j["key"] for j in group]


def run_child(group):
    key = group[0]["key"]
    with (OUT / "logs" / f"worker_{key}.stdout.log").open("a", encoding="utf-8") as stdout, (
        OUT / "logs" / f"worker_{key}.stderr.log"
    ).open("a", encoding="utf-8") as stderr:
        subprocess.run(
            [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--workers",
                "1",
                "--key",
                ",".join((j["key"] for j in group)),
                "--no-export",
            ],
            cwd=ROOT,
            stdout=stdout,
            stderr=stderr,
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
    return [j["key"] for j in group]


def export():
    import pandas as pd

    records = [
        load(OUT / "cases" / f"{j['key']}.json")
        for j in jobs()
        if (OUT / "cases" / f"{j['key']}.json").exists()
    ]
    rows = [{**r["job"], **r["costs"], **r["metrics"], "source": r["source"]} for r in records]
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)
    for family in sorted({r["job"]["family"] for r in records}):
        pd.DataFrame([row for row in rows if row["family"] == family]).to_csv(
            OUT / f"{family}.csv", index=False
        )
    save(
        OUT / "status.json",
        dict(
            updated_at=datetime.now(timezone.utc).isoformat(),
            expected=len(jobs()),
            completed=len(records),
            complete=len(records) == len(jobs()),
            nonoptimal=[r["job"]["key"] for r in records if r["metrics"]["status"] != "OPTIMAL"],
            missing=[j["key"] for j in jobs() if not (OUT / "cases" / f"{j['key']}.json").exists()],
        ),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--family", choices=["all", "nonbudget", "budget", "export"], default="all")
    parser.add_argument("--key", help="Run a single named case, or a comma-separated set of cases")
    parser.add_argument("--workers", type=int, default=5)
    parser.add_argument(
        "--no-export",
        action="store_true",
        help="Only the coordinating process exports aggregate files",
    )
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    for sub in ("cases", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    if args.family == "export":
        export()
        return
    selected = [
        j
        for j in jobs()
        if args.family == "all" or (j["family"] == "budget") == (args.family == "budget")
    ]
    if args.key:
        selected = [j for j in selected if j["key"] in args.key.split(",")]
        if len(selected) != len(set(args.key.split(","))):
            parser.error("Unknown case key or a case excluded by --family")
    if args.workers == 1 or len(selected) == 1:
        run_group(selected)
        if not args.no_export:
            export()
    else:
        nonbudget = [j for j in selected if j["family"] != "budget"]
        budget = [j for j in selected if j["family"] == "budget"]
        groups = [nonbudget] if nonbudget else []
        n = min(len(budget), max(1, args.workers - len(groups)))
        groups += [budget[i::n] for i in range(n)]
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {pool.submit(run_child, group): [j["key"] for j in group] for group in groups}
            errors = []
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception:
                    errors.append(dict(cases=futures[future], traceback=traceback.format_exc()))
                    print(errors[-1]["traceback"], flush=True)
                    save(OUT / "errors.json", errors)
                export()
            if errors:
                raise RuntimeError(
                    f"{len(errors)} worker group(s) failed. Verified checkpoints are preserved."
                )
    print("BATCH FINISHED", flush=True)


if __name__ == "__main__":
    main()
