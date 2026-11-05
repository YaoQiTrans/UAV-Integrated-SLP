"""Flow-recovery sensitivity to missing associations and random identity swaps."""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

import argparse
from datetime import datetime, timezone
import hashlib
import json
import platform
import time
import gurobipy as gp
from gurobipy import GRB
from experiments.common.experiment_utils import match_parameters
import numpy as np
import pandas as pd
import scipy.sparse as sp

SOURCE = ROOT / "output/results/revision_R1/cross_domain_identifiability"
OUT = ROOT / "output/results/revision_R1/reid_association_sensitivity"
Q_LEVELS = (0.95, 0.9, 0.8, 0.7, 0.5)
E_LEVELS = (0.01, 0.02, 0.05, 0.1, 0.2)
CATEGORIES = ("correct", "wrong", "invalid", "unavailable")


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding="utf-8")


def encode_signatures(signatures):
    codes = np.zeros((len(signatures), len(signatures[0])), dtype=np.int32)
    vocabularies = []
    for j in range(codes.shape[1]):
        vocab = {(): 0}
        for p, signature in enumerate(signatures):
            component = tuple(signature[j])
            if component not in vocab:
                vocab[component] = len(vocab)
            codes[p, j] = vocab[component]
        vocabularies.append([list(s) for s in vocab])
    return (codes, vocabularies)


def decode(codes, kept, signature_lookup, path_count):
    """-2 denotes unavailable output; -1 denotes an invalid signature."""
    labels = np.full(len(codes), -2, dtype=np.int32)
    for i in np.flatnonzero(kept):
        labels[i] = signature_lookup.get(codes[i].tobytes(), -1)
    counts = np.bincount(labels[labels >= 0], minlength=path_count)
    return (labels, counts)


class FlowReconstructor:
    """Strictly convex least squares using observations only, without truth."""

    def __init__(self, a, y, weights, env):
        self.a = sp.csr_matrix(a)
        self.y = np.array(y)
        self.weights = np.array(weights)
        self.model = gp.Model("association_flow_reconstruction", env=env)
        self.model.Params.Threads = 1
        self.model.Params.Method = 1
        self.model.Params.FeasibilityTol = 1e-09
        self.model.Params.OptimalityTol = 1e-09
        self.model.Params.BarConvTol = 1e-10
        self.flow = self.model.addMVar(a.shape[1], lb=0, name="flow")
        self.model.addConstr(self.a @ self.flow == self.y)

    def solve(self, counts):
        self.model.setObjective(((self.weights * self.flow - counts) ** 2).sum(), GRB.MINIMIZE)
        self.model.optimize()
        assert self.model.Status == GRB.OPTIMAL, self.model.Status
        estimate = self.flow.X
        residual = float(np.max(np.abs(self.a @ estimate - self.y)))
        return (
            estimate,
            {
                "solver_status": "OPTIMAL",
                "max_local_residual": residual,
                "minimum_estimated_flow": float(estimate.min()),
                "objective": float(np.sum((self.weights * estimate - counts) ** 2)),
                "solver_seconds": self.model.Runtime,
            },
        )

    def close(self):
        self.model.dispose()


def load_inputs():
    metadata = json.loads((SOURCE / "results.json").read_text())
    saved = np.load(SOURCE / "intra_domain_only.npz")
    a, y = (saved["A"], saved["y"])
    reference = saved["reference_flows"].astype(np.int32)
    rows = json.loads((SOURCE / "full_cross_domain_rows.json").read_text())
    signatures = [None] * len(reference)
    for row in rows:
        signatures[row["path_indices"][0]] = row["signature"]
    codes, vocab = encode_signatures(signatures)
    truth_labels = np.repeat(np.arange(1000, dtype=np.int32), reference)
    vehicle_codes = codes[truth_labels]
    anchors = np.argmax(vehicle_codes != 0, axis=1)
    eligible = {
        j: np.flatnonzero((vehicle_codes[:, j] != 0) & (anchors != j)) for j in range(1, 16)
    }
    return (metadata, a, y, reference, codes, vocab, truth_labels, vehicle_codes, anchors, eligible)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=100)
    args = parser.parse_args()
    assert 1 <= args.repeats <= 100
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "cases").mkdir(exist_ok=True)
    metadata, a, y, reference, codes, vocab, true_labels, vehicle_codes, anchors, eligible = (
        load_inputs()
    )
    paths, vehicles = (len(reference), len(true_labels))
    multi_path = np.count_nonzero(codes, axis=1) > 1
    multi_vehicle = multi_path[true_labels]
    lookup = {row.tobytes(): p for p, row in enumerate(codes)}
    file_names = (
        "results.json",
        "intra_domain_only.npz",
        "full_cross_domain_rows.json",
        "paths.csv",
    )
    settings = {
        "input_sha256": {name: sha(SOURCE / name) for name in file_names},
        "bundle_sha256": metadata["bundle_sha256"],
        "layout_sha256": metadata["layout_sha256"],
        "paths": paths,
        "vehicles": vehicles,
        "eligible_UAV_records": 10971,
        "multi_domain_vehicles": 4542,
        "single_domain_vehicles": 1061,
        "q_levels": list(Q_LEVELS),
        "e_levels": list(E_LEVELS),
        "planned_seeds": list(range(1, 101)),
        "seed_generation": "SeedSequence([20261003, seed, stream]); stream 1 availability, stream 2 swaps",
        "q_sampling": "Independent group retention for multi-domain vehicles; single-domain groups always retained",
        "swap_sampling": "Independent random permutation per UAV; first round-half-up(e*n_j/2) disjoint pairs",
        "nested_levels": True,
        "targeted_errors": False,
        "anchor_rule": "AVI if present, otherwise first nonempty UAV in sorted node order",
        "domain_order": ["AVI", *metadata["uav_nodes"]],
        "loss_objective": "min sum_p (q_p*f_p-m_p)^2, A_local*f=y_local, f>=0",
        "qp_weights": "q_p=1 for one-domain candidate paths, nominal q otherwise",
        "known_parameter": "Nominal q known to estimator, no realized per-path correction",
        "no_extra_vehicle_total_constraint": True,
        "gurobi": list(gp.gurobi.version()),
        "numpy": np.__version__,
        "python": platform.python_version(),
        "threads": 1,
        "method": "dual simplex",
        "feasibility_tol": 1e-09,
        "optimality_tol": 1e-09,
    }
    config_file = OUT / "settings.json"
    if config_file.exists():
        match_parameters(
            json.loads(config_file.read_text()),
            settings,
            (
                "input_sha256",
                "q_levels",
                "e_levels",
                "planned_seeds",
                "domain_order",
                "threads",
                "method",
                "feasibility_tol",
                "optimality_tol",
            ),
        )
    else:
        write_json(config_file, settings)
    np.savez_compressed(
        OUT / "inputs.npz",
        A_local=a,
        y_local=y,
        reference_flows=reference,
        path_codes=codes,
        vehicle_path_truth=true_labels,
        vehicle_codes=vehicle_codes,
        anchor_domains=anchors,
        multi_domain_paths=multi_path,
    )
    write_json(OUT / "signature_vocabularies.json", vocab)
    env = gp.Env(empty=True)
    env.setParam("OutputFlag", 0)
    env.start()
    models = {
        q: FlowReconstructor(a, y, np.where(multi_path, q, 1.0), env) for q in (1.0, *Q_LEVELS)
    }
    records = []
    started = time.perf_counter()

    def evaluate(run_id, sweep, q, e, seed, output_codes, kept, swaps):
        path = OUT / "cases" / run_id
        labels, measured = decode(output_codes, kept, lookup, paths)
        categories = {
            "correct": int(np.sum((labels >= 0) & (labels == true_labels))),
            "wrong": int(np.sum((labels >= 0) & (labels != true_labels))),
            "invalid": int(np.sum(labels == -1)),
            "unavailable": int(np.sum(labels == -2)),
        }
        if path.with_suffix(".json").exists():
            record = json.loads(path.with_suffix(".json").read_text())
        else:
            estimate, solver = models[q].solve(measured)
            actual_e = 2 * len(swaps) / 10971
            record = {
                "run_id": run_id,
                "sweep": sweep,
                "q": q,
                "e": e,
                "seed": seed,
                "actual_q": float(kept[multi_vehicle].mean()),
                "actual_e": actual_e,
                "exchanged_records": 2 * len(swaps),
                "groups_touched_by_swaps": int(len(np.unique(swaps[:, 1:]))) if len(swaps) else 0,
                **{k + "_vehicles": v for k, v in categories.items()},
                **{k + "_pct": 100 * v / vehicles for k, v in categories.items()},
                "flow_error_pct": float(100 * np.abs(estimate - reference).sum() / reference.sum()),
                "unconstrained_count_error_pct": float(
                    100
                    * np.abs(measured / np.where(multi_path, q, 1) - reference).sum()
                    / reference.sum()
                ),
                "max_path_abs_error": float(np.max(np.abs(estimate - reference))),
                **solver,
            }
            np.savez_compressed(
                path.with_suffix(".npz"),
                kept=kept,
                swaps=swaps,
                decoded_paths=labels,
                measured_counts=measured,
                estimated_flows=estimate,
            )
            write_json(path.with_suffix(".json"), record)
        records.append(record)

    empty_swaps = np.empty((0, 3), dtype=np.int32)
    evaluate(
        "baseline", "baseline", 1.0, 0.0, 0, vehicle_codes, np.ones(vehicles, bool), empty_swaps
    )
    for seed in range(1, args.repeats + 1):
        loss_rng = np.random.default_rng(np.random.SeedSequence([20261003, seed, 1]))
        thresholds = loss_rng.random(vehicles)
        for q in Q_LEVELS:
            kept = ~multi_vehicle | (thresholds < q)
            evaluate(
                f"availability_q{int(round(q * 100)):03d}_seed{seed:03d}",
                "availability",
                q,
                0.0,
                seed,
                vehicle_codes,
                kept,
                empty_swaps,
            )
        swap_rng = np.random.default_rng(np.random.SeedSequence([20261003, seed, 2]))
        orders = {j: swap_rng.permutation(indices) for j, indices in eligible.items()}
        for e in E_LEVELS:
            output_codes = vehicle_codes.copy()
            swaps = []
            for j, order in orders.items():
                pair_count = int(np.floor(e * len(order) / 2 + 0.5))
                pairs = order[: 2 * pair_count].reshape(-1, 2)
                for v1, v2 in pairs:
                    output_codes[v1, j] = vehicle_codes[v2, j]
                    output_codes[v2, j] = vehicle_codes[v1, j]
                    swaps.append((j, int(v1), int(v2)))
            evaluate(
                f"swaps_e{int(round(e * 100)):03d}_seed{seed:03d}",
                "swaps",
                1.0,
                e,
                seed,
                output_codes,
                np.ones(vehicles, bool),
                np.array(swaps, dtype=np.int32),
            )
        if seed % 10 == 0:
            print(
                f"Verified seed {seed}/{args.repeats}; {len(records)} scenarios; elapsed {time.perf_counter() - started:.1f}s",
                flush=True,
            )
    for model in models.values():
        model.close()
    env.dispose()
    frame = pd.DataFrame(records)
    frame.to_csv(OUT / "runs.csv", index=False)
    metric_names = [
        "actual_q",
        "actual_e",
        *(c + "_pct" for c in CATEGORIES),
        "flow_error_pct",
        "unconstrained_count_error_pct",
        "max_local_residual",
    ]
    summary = []
    for (sweep, q, e), group in frame.groupby(["sweep", "q", "e"], sort=False):
        row = {"sweep": sweep, "q": q, "e": e, "runs": len(group)}
        for metric in metric_names:
            values = group[metric]
            row.update(
                {
                    metric + "_mean": float(values.mean()),
                    metric + "_sd": float(values.std(ddof=1)) if len(values) > 1 else 0.0,
                    metric + "_p05": float(values.quantile(0.05)),
                    metric + "_p95": float(values.quantile(0.95)),
                }
            )
        summary.append(row)
    summary_frame = pd.DataFrame(summary)
    summary_frame.to_csv(OUT / "summary.csv", index=False)
    write_json(
        OUT / "results.json",
        {
            "created_utc": datetime.now(timezone.utc).isoformat(),
            "repeats": args.repeats,
            "scenarios": len(frame),
            "all_optimal": bool((frame.solver_status == "OPTIMAL").all()),
            "max_local_residual": float(frame.max_local_residual.max()),
            "settings_sha256": sha(config_file),
            "summary": summary,
        },
    )
    print(
        summary_frame[
            [
                "sweep",
                "q",
                "e",
                "runs",
                "flow_error_pct_mean",
                "correct_pct_mean",
                "wrong_pct_mean",
                "invalid_pct_mean",
                "unavailable_pct_mean",
            ]
        ].to_string(index=False),
        flush=True,
    )


if __name__ == "__main__":
    main()
