"""Unavailable UAV link-information sensitivity on a fixed static layout."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import argparse
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import pickle
import platform
import numpy as np
import pandas as pd

PERIOD = "period_1"
RATES = (0.05, 0.1, 0.2, 0.3)
SEEDS = tuple(range(1, 101))
CATEGORIES = ("unique", "ambiguous", "unobserved")


def removal_count(rate, size):
    return int(np.floor(rate * size + 0.5))


def make_orders(coverage, seed):
    rng = np.random.default_rng(seed)
    return {j: rng.permutation(sorted(coverage[j])).tolist() for j in sorted(coverage)}


def masks_at(orders, rate):
    return {j: frozenset(order[: removal_count(rate, len(order))]) for j, order in orders.items()}


def build_signatures(path_sequences, avi_indices, usable_links):
    """One consistent sensing map for all candidate paths in a scenario."""
    avi_indices = set(avi_indices)
    return [
        (
            tuple(sorted(set(path) & avi_indices)),
            tuple((tuple((a for a in path if a in links)) for links in usable_links)),
        )
        for path in path_sequences
    ]


def classify(signatures, flows):
    multiplicity = Counter(signatures)
    labels, sizes = ([], [])
    for signature in signatures:
        avi, uav = signature
        if not avi and (not any(uav)):
            label = "unobserved"
        else:
            label = "unique" if multiplicity[signature] == 1 else "ambiguous"
        labels.append(label)
        sizes.append(multiplicity[signature])
    metrics = {}
    for category in CATEGORIES:
        selected = np.array([x == category for x in labels])
        vehicles = int(flows[selected].sum())
        metrics[category + "_paths"] = int(selected.sum())
        metrics[category + "_vehicles"] = vehicles
        metrics[category + "_vehicle_pct"] = 100 * vehicles / int(flows.sum())
    return (metrics, labels, sizes)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "output/results/revision_R1/cost_1_3p5_1p3_static/local_information_loss",
    )
    parser.add_argument(
        "--layout",
        type=Path,
        default=ROOT / "output/results/revision_R1/cost_1_3p5_1p3_static/static_main_payload.json",
    )
    args = parser.parse_args()
    bundle_path = ROOT / "output/preprocessed/preprocessed_data_bundle.pkl"
    layout_path = args.layout.resolve()
    with bundle_path.open("rb") as stream:
        bundle = pickle.load(stream)
    original = json.loads(layout_path.read_text(encoding="utf-8"))
    solution = original["results"]["AGSLM"]
    assert original["period"] == PERIOD and solution["solver_status"] == "OPTIMAL"
    frame = bundle["dynamic_params"]["period_frames"][PERIOD].reset_index(drop=True)
    path_ids = frame.path_id.astype(str).tolist()
    flows = frame.flow_count.to_numpy(dtype=np.int64)
    sequences = [tuple(map(int, x)) for x in bundle["path_link_sequences_by_period"][PERIOD]]
    link_ids = bundle["subnetwork_data"]["df_link_sub"].link_id.tolist()
    lookup = {a: i for i, a in enumerate(link_ids)}
    avi_indices = {lookup[a] for a in solution["avi_solution"]}
    hover_ids = sorted(solution["uav_solution"])
    coverage = {j: frozenset(map(int, bundle["L_j"][j])) for j in hover_ids}
    total_pairs = sum(map(len, coverage.values()))
    costs = original["config"]
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    scenario_records, path_records, masks_saved = ([], [], [])

    def evaluate(run_id, rate, seed, removed):
        usable = [coverage[j] - removed[j] for j in hover_ids]
        signatures = build_signatures(sequences, avi_indices, usable)
        metrics, labels, sizes = classify(signatures, flows)
        removed_count = sum(map(len, removed.values()))
        scenario_records.append(
            {
                "run_id": run_id,
                "loss_rate": rate,
                "seed": seed,
                "unavailable_uav_link_pairs": removed_count,
                "actual_unavailable_pct": 100 * removed_count / total_pairs,
                "full_observability": metrics["unique_paths"] == len(sequences),
                **metrics,
            }
        )
        path_records.extend(
            (
                {
                    "run_id": run_id,
                    "path_id": path_ids[p],
                    "flow_count": int(flows[p]),
                    "category": labels[p],
                    "signature_class_size": sizes[p],
                }
                for p in range(len(sequences))
            )
        )
        masks_saved.append(
            {
                "run_id": run_id,
                "unavailable_link_ids_by_hover": {
                    str(j): [int(link_ids[a]) for a in sorted(removed[j])] for j in hover_ids
                },
            }
        )
        return (labels, sizes)

    evaluate("reference", 0.0, None, {j: frozenset() for j in hover_ids})
    for seed in SEEDS:
        orders = make_orders(coverage, seed)
        for rate in RATES:
            removed = masks_at(orders, rate)
            evaluate(f"loss_{int(rate * 100):02d}_seed_{seed:03d}", rate, seed, removed)
        if seed % 20 == 0:
            print(f"Evaluated {seed}/100 nested scenario groups.", flush=True)
    runs = pd.DataFrame(scenario_records)
    summary_records = []
    for rate, group in runs.groupby("loss_rate", sort=True):
        row = {
            "loss_rate": rate,
            "runs": len(group),
            "actual_unavailable_pct": group.actual_unavailable_pct.iloc[0],
            "full_observability_runs": int(group.full_observability.sum()),
        }
        for metric in [c + "_vehicle_pct" for c in CATEGORIES] + [c + "_paths" for c in CATEGORIES]:
            row[metric + "_mean"] = group[metric].mean()
            row[metric + "_sd"] = group[metric].std(ddof=1) if len(group) > 1 else None
        summary_records.append(row)
    summary = pd.DataFrame(summary_records)
    settings = {
        "period": PERIOD,
        "date": "2018-10-29",
        "time": "08:00--08:30",
        "pool_paths": len(sequences),
        "pool_vehicles": int(flows.sum()),
        "loss_rates": [0.0, *RATES],
        "seeds": list(SEEDS),
        "sampling": "per-hover uniform permutation without replacement, round-half-up counts, nested within seed",
        "mask_scope": "one unavailable-link mask per hover applies to every candidate path",
        "decoding": "known masks, projection onto usable links, complete path set, AVI and association unchanged",
        "avi_solution": solution["avi_solution"],
        "uav_solution": hover_ids,
        "layout_cost": solution["obj_val"],
        "uav_fov": original["config"]["uav_fov"],
        "cost_avi": costs["cost_avi"],
        "cost_uav": costs["cost_uav"],
        "covered_link_ids_by_hover": {
            str(j): [int(link_ids[a]) for a in sorted(coverage[j])] for j in hover_ids
        },
        "covered_uav_link_pairs": total_pairs,
        "category_denominator": "all 5603 observed vehicles in the fixed path pool",
        "summary": "mean and sample SD over 100 scenarios at each positive rate, reference once",
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "bundle_sha256": sha256(bundle_path),
        "layout_sha256": sha256(layout_path),
    }
    runs.to_csv(output / "runs.csv", index=False)
    summary.to_csv(output / "summary.csv", index=False)
    pd.DataFrame(path_records).to_csv(
        output / "path_outcomes.csv.gz", index=False, compression="gzip"
    )
    (output / "results.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(timezone.utc).isoformat(),
                "settings": settings,
                "scenarios": masks_saved,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(summary.to_string(index=False), flush=True)
    print(f"Completed {len(runs)} evaluations and {len(path_records)} path outcomes.", flush=True)


if __name__ == "__main__":
    main()
