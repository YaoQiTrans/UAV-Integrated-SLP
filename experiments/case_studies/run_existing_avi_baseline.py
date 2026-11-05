"""Fixed existing-AVI layouts: incremental cost and minimum-fleet objectives."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from datetime import datetime, timezone
import json
import os
import pickle
import time
import numpy as np
from experiments.common.experiment_utils import (
    ROOT,
    Config,
    MPAGSLMSolver,
    fingerprint,
    gp,
    json_safe,
    quality,
    signatures,
    unique_nonempty,
)
from experiments.common.experiment_utils import require_solution, match_parameters

OUT = ROOT / "output/results/revision_R1/existing_avi_extension"
BUNDLE = ROOT / "output/preprocessed/preprocessed_data_bundle_balanced_k1000_d0.pkl"
COUNTS = (0, 10, 30)
SEED = 42
COSTS = {"avi_existing": 0.0, "uav": 3.5, "dock": 1.3}


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


class ExistingAVISolver(MPAGSLMSolver):

    def __init__(self, bundle, cfg, existing):
        super().__init__(bundle, cfg)
        self.existing = set(existing)

    def _add_observability_constraints(self, model, z, u, rows_by_period):
        super()._add_observability_constraints(model, z, u, rows_by_period)
        for idx, link in enumerate(self.link_ids):
            z[idx].LB = z[idx].UB = int(link in self.existing)

    def _extract_solution(self, **kwargs):
        result = super()._extract_solution(**kwargs)
        return {**result, **quality(kwargs["model"]), "mode": "existing_avi"}


def config(objective, dock_count):
    cfg = Config()
    cfg.COST_AVI = 0.0
    cfg.COST_UAV = 3.5 if objective == "cost" else dock_count + 1
    cfg.COST_DOCK = 1.3 if objective == "cost" else 1.0
    cfg.TIME_LIMIT, cfg.MIP_GAP = (3600, 0.0)
    return cfg


def normalize_solution(bundle, result, existing, cfg):
    require_solution(result)
    result["fleet_allocation"] = {int(k): v for k, v in result["fleet_allocation"].items()}


def main():
    assert os.environ.get("PYTHONHASHSEED") == "0"
    os.chdir(ROOT)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "logs").mkdir(exist_ok=True)
    bundle = pickle.loads(BUNDLE.read_bytes())
    link_ids = sorted(bundle["subnetwork_data"]["df_link_sub"].link_id.tolist())
    permutation = np.random.default_rng(SEED).permutation(link_ids).tolist()
    input_hash = fingerprint(BUNDLE)
    design = dict(
        scenario="balanced_k1000_d0",
        input_sha256=input_hash,
        costs=COSTS,
        existing_avi_counts=COUNTS,
        random_seed=SEED,
        selection="numpy.default_rng(42).permutation(sorted(candidate_link_ids)); nested prefixes",
        existing_avi_by_count={n: permutation[:n] for n in COUNTS},
        candidate_avi_count=len(link_ids),
        candidate_hovers=len(bundle["hover_ids"]),
        candidate_docks=len(bundle["N_d"]),
        periods=list(bundle["path_link_sequences_by_period"]),
        path_counts={p: len(v) for p, v in bundle["path_link_sequences_by_period"].items()},
        solver=dict(time_limit=3600, threads=4, seed=0, mip_gap=0),
        objective_note="Incremental cost primary runs; independent integer objective (|D|+1)*fleet+docks certifies minimum fleet, then minimum docks.",
    )
    frozen = OUT / "design.json"
    if frozen.exists():
        match_parameters(
            json.loads(frozen.read_text()),
            design,
            ("input_sha256", "costs", "existing_avi_by_count", "solver"),
        )
    else:
        save(frozen, design)
    gp.setParam("OutputFlag", 0)
    gp.setParam("Threads", 4)
    gp.setParam("Seed", 0)
    started = time.perf_counter()
    rows, _, _, _ = MPAGSLMSolver(bundle, config("cost", len(bundle["N_d"])))._generate_hcra_rows(
        True, None, 50000
    )
    rows = {p: sorted(v, key=lambda row: (len(row), tuple(sorted(row)))) for p, v in rows.items()}
    row_seconds = time.perf_counter() - started
    summary = []
    for n in COUNTS:
        existing = permutation[:n]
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
                result = record["result"]
                normalize_solution(bundle, result, existing, cfg)
                print("REUSE", n, objective, flush=True)
            else:
                print("START", n, objective, flush=True)
                source = "new_optimization"
                result = ExistingAVISolver(bundle, cfg, existing).solve(
                    distinguishability_rows_by_period=rows,
                    output_flag=1,
                    solver_params={
                        "Threads": 4,
                        "Seed": 0,
                        "MIPGap": 0.0,
                        "LogToConsole": 0,
                        "LogFile": (OUT / "logs" / f"avi_{n}_{objective}.log")
                        .relative_to(ROOT)
                        .as_posix(),
                    },
                )
                normalize_solution(bundle, result, existing, cfg)
                assert (
                    result["solver_status"] == "OPTIMAL"
                ), "Inspect incomplete solve before reporting an optimum"
                record = dict(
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
                print("DONE", n, objective, result["summary"], flush=True)
            records[objective] = record
        r = records["cost"]["result"]
        f = records["fleet"]["result"]
        summary.append(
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
                objective_bound=r["objective_bound"],
                mip_gap=r["mip_gap"],
                fleet_gap=f["mip_gap"],
                cost_run_source=records["cost"]["source"],
                cost_optimizer_seconds=r["optimizer_time_sec"],
                fleet_optimizer_seconds=f["optimizer_time_sec"],
            )
        )
    save(
        OUT / "results.json",
        dict(
            design=design,
            rows_by_period={p: len(v) for p, v in rows.items()},
            shared_hcra_seconds=row_seconds,
            cases=summary,
            complete=True,
        ),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
