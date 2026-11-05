"""Static layouts and cost/FOV sensitivity experiments."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from datetime import datetime, timezone
import json
import os
from experiments.common.experiment_utils import (
    ROOT,
    Config,
    StaticExperimentSolver,
    fingerprint,
    gp,
    json_safe,
    static_period_case,
    STATIC_BUNDLE,
    load_bundle,
    load_json,
    make_fov_bundle,
    static_metrics,
    require_solution,
    match_parameters,
)
from experiments.common.case_study_utils import static_layers
import pandas as pd

OUT = ROOT / "output/results/revision_R1/cost_1_3p5_1p3_static"


def save_json(path, value):
    path.write_text(json.dumps(json_safe(value), indent=2, allow_nan=False), encoding="utf-8")


def export_static_layers(bundle, results):
    """Export deployment tables independently of local figure utilities."""
    case = static_period_case(bundle)
    layers = static_layers(
        bundle=bundle,
        incidence_matrix=case["incidence_matrix"],
        eta_matrix=case["eta_matrix"],
        path_df=case["path_df"],
        solution=results["AGSLM"],
        scenario=case["scenario"],
    )
    for name, frame in layers.items():
        frame.to_csv(OUT / f"static_{name}.csv", index=False)


def main():
    assert os.environ.get("PYTHONHASHSEED") == "0", "Set PYTHONHASHSEED=0 before running"
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = Config()
    cfg.COST_AVI, cfg.COST_UAV, cfg.COST_DOCK = (1.0, 3.5, 1.3)
    cfg.MIP_GAP, cfg.TIME_LIMIT = (0.0, 600)
    gp.setParam("OutputFlag", 0)
    gp.setParam("Threads", 4)
    gp.setParam("Seed", 0)
    bundle = load_bundle(STATIC_BUNDLE)
    current = OUT / "static_main_payload.json"
    if current.exists():
        previous = load_json(current)
        match_parameters(
            previous, {"bundle_sha256": fingerprint(STATIC_BUNDLE)}, ("bundle_sha256",)
        )
        match_parameters(
            previous["config"],
            {"cost_avi": 1.0, "cost_uav": 3.5, "cost_dock": 1.3, "uav_fov": cfg.UAV_FOV},
            ("cost_avi", "cost_uav", "cost_dock", "uav_fov"),
        )
        results = previous["results"]
    else:
        results = {}
        for model in ("GSLM", "ASLM", "AGSLM"):
            results[model] = StaticExperimentSolver(
                static_period_case(bundle)["solver_data"], cfg
            ).solve(model_type=model, output_flag=0)
            require_solution(results[model])
    payload = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "period": "period_1",
        "config": {"cost_avi": 1.0, "cost_uav": 3.5, "cost_dock": 1.3, "uav_fov": cfg.UAV_FOV},
        "bundle_sha256": fingerprint(STATIC_BUNDLE),
        "results": results,
    }
    save_json(OUT / "static_main_payload.json", payload)
    pd.DataFrame(
        [
            {
                "model": k,
                "cost": r["obj_val"],
                "avi_count": r["avi_count"],
                "uav_count": r["uav_count"],
                "status": r["solver_status"],
            }
            for k, r in results.items()
        ]
    ).to_csv(OUT / "static_summary.csv", index=False)
    export_static_layers(bundle, results)
    fov_file = OUT / "fov_results.json"
    fov = (
        load_json(fov_file)
        if fov_file.exists()
        else {
            "settings": {
                **payload["config"],
                "bundle_sha256": fingerprint(STATIC_BUNDLE),
                "threads": 4,
                "seed": 0,
                "mip_gap": 0,
                "time_limit": cfg.TIME_LIMIT,
            },
            "runs": {},
        }
    )
    for side in (200, 250, 300, 350, 400):
        if str(side) in fov["runs"]:
            continue
        b = make_fov_bundle(bundle, side)
        result = (
            results["AGSLM"]
            if side == 300
            else StaticExperimentSolver(static_period_case(b)["solver_data"], cfg).solve(
                model_type="AGSLM", output_flag=0
            )
        )
        metrics = static_metrics(b, result, cfg.COST_UAV)
        fov["runs"][str(side)] = {"side_m": side, "metrics": metrics, "result": result}
        save_json(fov_file, fov)
        print("FOV", side, metrics, flush=True)
    pd.DataFrame(
        [{"side_m": r["side_m"], **r["metrics"]} for r in fov["runs"].values()]
    ).sort_values("side_m").to_csv(OUT / "fov_summary.csv", index=False)
    sweep_file = OUT / "cost_sensitivity_payload.json"
    layouts = load_json(sweep_file)["results"] if sweep_file.exists() else {}
    layouts["3.5"] = results["AGSLM"]
    for ratio in range(1, 36):
        if str(ratio) not in layouts:
            cfg.COST_UAV = float(ratio)
            layouts[str(ratio)] = StaticExperimentSolver(
                static_period_case(bundle)["solver_data"], cfg
            ).solve(model_type="AGSLM", output_flag=0)
            require_solution(layouts[str(ratio)])
            save_json(sweep_file, {"reference_ratio": 3.5, "results": layouts})
    cfg.COST_UAV = 3.5
    records = [
        {
            "cost_ratio": float(ratio),
            **static_metrics(bundle, result, float(ratio)),
            "gslm_cost": results["GSLM"]["obj_val"],
            "aslm_cost": results["ASLM"]["uav_count"] * float(ratio),
        }
        for ratio, result in layouts.items()
    ]
    pd.DataFrame(records).sort_values("cost_ratio").to_csv(
        OUT / "cost_sensitivity.csv", index=False
    )
    save_json(
        OUT / "cost_sensitivity_payload.json",
        {"reference_ratio": 3.5, "results": layouts, "records": records},
    )
    print("Static experiments complete:", OUT, flush=True)


if __name__ == "__main__":
    main()
