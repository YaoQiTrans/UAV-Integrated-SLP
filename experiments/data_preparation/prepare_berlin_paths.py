"""Prepare the three-period Berlin demand-proportional path experiment."""

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


from fractions import Fraction
from decimal import Decimal
from collections import Counter
import argparse
import json
import pickle
import re
import networkx as nx
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
import scipy.sparse as sp

from src.core.geometry import calculate_uav_coverage
from src.core.observability import build_uav_signatures, build_eta_matrix
from src.data.tntp_loader import read_tntp_trips
from experiments.common.experiment_utils import json_safe

DATA = ROOT / "data/TransportationNetworks/Berlin-Mitte-Prenzlauerberg-Friedrichshain-Center"
OUT = ROOT / "output/results/revision_R1/berlin_mpf_validation/proportional_three_period_validation"
PERIODS = ("period_1", "period_2", "period_3")
SCALE = 1609.344


def physical_network():
    text = next(DATA.glob("*_net.tntp")).read_text(encoding="utf-8-sig")
    first = int(re.search("<FIRST THRU NODE>\\s*(\\d+)", text).group(1))
    arcs = {}
    for line in text.splitlines():
        p = line.replace(";", "").split()
        if len(p) >= 10 and p[0].isdigit():
            u, v = (int(p[0]), int(p[1]))
            if u >= first and v >= first:
                arcs[u, v] = {"length_native": float(p[3]), "free_flow_time_native": float(p[4])}
    edges = sorted(arcs)
    ids = sorted({n for edge in edges for n in edge})
    coordinates = {}
    for line in next(DATA.glob("*_node.tntp")).read_text(encoding="utf-8-sig").splitlines():
        p = line.replace(";", "").split()
        if len(p) >= 3 and p[0].isdigit():
            coordinates[int(p[0])] = (float(p[1]) * SCALE, float(p[2]) * SCALE)
    nodes = pd.DataFrame(
        [{"node_id": n, "x_coord": coordinates[n][0], "y_coord": coordinates[n][1]} for n in ids]
    )
    links = pd.DataFrame(
        [
            {"link_id": i, "u_node_id": u, "v_node_id": v, **arcs[u, v]}
            for i, (u, v) in enumerate(edges)
        ]
    )
    return (nodes, links, coordinates)


def apportion(ods, eligible, seats):
    """Exact rational Hamilton allocation, deterministic OD tie breaking."""
    weights = {i: Fraction(str(ods[i][2])) for i in eligible}
    denominator = sum(weights.values())
    assert denominator > 0
    ideal = {i: seats * w / denominator for i, w in weights.items()}
    quotas = {i: int(x) for i, x in ideal.items()}
    order = sorted(eligible, key=lambda i: (-(ideal[i] - quotas[i]), -weights[i], ods[i][:2]))
    for i in order[: seats - sum(quotas.values())]:
        quotas[i] += 1
    assert sum(quotas.values()) == seats
    assert all((abs(Fraction(quotas[i]) - ideal[i]) < 1 for i in eligible))
    return (quotas, ideal)


def generate(original, ods=None, target=1000):
    source = next(DATA.glob("*_net.tntp")).read_text(encoding="utf-8-sig")
    first = int(re.search("<FIRST THRU NODE>\\s*(\\d+)", source).group(1))
    graph = nx.DiGraph()
    for line in source.splitlines():
        p = line.replace(";", "").split()
        if len(p) < 10 or not p[0].isdigit():
            continue
        u, v, weight = (int(p[0]), int(p[1]), float(p[4]))
        assert weight >= 0 and (not graph.has_edge(u, v))
        graph.add_edge(u, v, weight=weight)
    links = original["subnetwork_data"]["df_link_sub"]
    edges = list(zip(links.u_node_id.astype(int), links.v_node_id.astype(int)))
    assert edges == sorted(((u, v) for u, v in graph.edges if u >= first and v >= first))
    edge_index = {e: i for i, e in enumerate(edges)}
    real = {n for n in graph if n >= first}
    ods = sorted(read_tntp_trips(DATA) if ods is None else ods)
    initial, ideals = apportion(ods, list(range(len(ods))), target)
    accepted = Counter()
    attempted = Counter()
    exhausted = {}
    paths, seen, rounds = ([], {}, [])
    duplicates, too_short = (0, 0)
    eligible = list(range(len(ods)))
    while len(paths) < target:
        quotas, _ = apportion(ods, eligible, target - len(paths))
        round_record = {
            "unfilled_seats": target - len(paths),
            "allocations": {str(i): k for i, k in quotas.items() if k},
        }
        before = len(paths)
        for i in sorted(
            (i for i, k in quotas.items() if k), key=lambda i: (-ods[i][2], ods[i][:2])
        ):
            o, d, demand = ods[i]
            needed = quotas[i]
            sub = graph.subgraph(real | {o, d}).copy()
            previous_rank = attempted[i]
            best = None
            try:
                generator = nx.shortest_simple_paths(sub, o, d, weight="weight")
                for rank, nodes in enumerate(generator, 1):
                    cost = sum((graph[u][v]["weight"] for u, v in zip(nodes, nodes[1:])))
                    best = cost if best is None else best
                    if rank <= previous_rank:
                        continue
                    attempted[i] = rank
                    if cost > 1.5 * best + 1e-10:
                        exhausted[i] = "next route exceeds detour cap"
                        break
                    assert len(nodes) == len(set(nodes))
                    assert all((n >= first for n in nodes[1:-1]))
                    physical = [n for n in nodes if n >= first]
                    sequence = tuple((edge_index[e] for e in zip(physical, physical[1:])))
                    if len(sequence) < 2:
                        too_short += 1
                        continue
                    provenance = {
                        "od_index": i,
                        "origin": o,
                        "destination": d,
                        "od_demand": demand,
                        "rank": rank,
                        "free_flow_cost_native": cost,
                        "shortest_cost_native": best,
                    }
                    if sequence in seen:
                        paths[seen[sequence]]["sources"].append(provenance)
                        duplicates += 1
                        continue
                    seen[sequence] = len(paths)
                    paths.append(
                        {
                            "links": list(sequence),
                            "nodes": physical,
                            "assigned_od_index": i,
                            "sources": [provenance],
                        }
                    )
                    accepted[i] += 1
                    needed -= 1
                    if needed == 0:
                        break
                else:
                    exhausted[i] = "no further simple paths"
            except nx.NetworkXNoPath:
                exhausted[i] = "no path"
            if len(paths) % 100 == 0:
                print("GENERATED", len(paths), flush=True)
        round_record.update(
            new_paths=len(paths) - before,
            total_paths=len(paths),
            exhausted_od_indices=sorted(exhausted),
        )
        rounds.append(round_record)
        eligible = [i for i in range(len(ods)) if i not in exhausted]
        if len(paths) < target and (not eligible):
            raise RuntimeError(
                "Insufficient distinct reasonable paths. No parameters were relaxed."
            )
        if len(paths) == before and (not round_record["exhausted_od_indices"]):
            raise RuntimeError("No progress during quota redistribution")
    paths.sort(key=lambda row: tuple(row["links"]))
    assert len(paths) == target
    assert len({tuple(r["links"]) for r in paths}) == target
    assert len({frozenset(r["links"]) for r in paths}) == target
    total_demand = sum((Fraction(str(r[2])) for r in ods))
    allocation = [
        {
            "od_index": i,
            "origin": o,
            "destination": d,
            "demand": q,
            "ideal_quota": float(ideals[i]),
            "initial_quota": initial[i],
            "accepted_paths": accepted[i],
            "exhaustion": exhausted.get(i),
        }
        for i, (o, d, q) in enumerate(ods)
    ]
    audit = {
        "positive_od_pairs": len(ods),
        "total_od_demand": float(total_demand),
        "max_ideal_quota": float(max(ideals.values())),
        "initial_quota_histogram": dict(Counter(initial.values())),
        "final_quota_histogram": dict(Counter((accepted[i] for i in range(len(ods))))),
        "represented_ods": len(accepted),
        "represented_od_demand_share": float(
            sum((Fraction(str(ods[i][2])) for i in accepted)) / total_demand
        ),
        "global_duplicate_candidates_skipped": duplicates,
        "short_candidates_skipped": too_short,
        "redistribution_rounds": len(rounds) - 1,
        "used_nodes": len({n for r in paths for n in r["nodes"]}),
        "used_links": len({a for r in paths for a in r["links"]}),
        "path_links_min_median_max": np.quantile(
            [len(r["links"]) for r in paths], [0, 0.5, 1]
        ).tolist(),
    }
    return (paths, allocation, rounds, audit)


def prepare(output_dir=OUT, rebuild=False):
    output_dir = Path(output_dir)
    if (
        not rebuild
        and (output_dir / "pool_bundle.pkl").exists()
        and (output_dir / "design.json").exists()
    ):
        return (
            pickle.loads((output_dir / "pool_bundle.pkl").read_bytes()),
            json.loads((output_dir / "design.json").read_text(encoding="utf-8")),
        )
    nodes, links, coordinates = physical_network()
    original = {"subnetwork_data": {"df_link_sub": links}}
    ods = sorted(read_tntp_trips(DATA))
    boundary = float(nodes.x_coord.median())
    directions = []
    for o, d, q in ods:
        west_o, west_d = (coordinates[o][0] < boundary, coordinates[d][0] < boundary)
        directions.append(1 if west_o and (not west_d) else -1 if not west_o and west_d else 0)
    period_files = {}
    for period, sign in zip(PERIODS, (0, 1, -1)):
        adjusted = [
            (o, d, float(Decimal(str(q)) * (Decimal(1) + Decimal("0.30") * sign * g)))
            for (o, d, q), g in zip(ods, directions)
        ]
        paths, allocation, rounds, statistics = generate(original, adjusted)
        period_files[period] = {
            "paths": paths,
            "od_allocation": allocation,
            "allocation_rounds": rounds,
        }
    unique = {
        tuple(row["links"]): {"links": row["links"], "nodes": row["nodes"]}
        for item in period_files.values()
        for row in item["paths"]
    }
    keys = sorted(unique)
    lookup = {key: i for i, key in enumerate(keys)}
    rows = [unique[key] for key in keys]
    indices = {
        p: sorted((lookup[tuple(row["links"])] for row in item["paths"]))
        for p, item in period_files.items()
    }
    sequences = [tuple(row["links"]) for row in rows]
    rr, cc = ([], [])
    for i, seq in enumerate(sequences):
        rr.extend([i] * len(set(seq)))
        cc.extend(sorted(set(seq)))
    inc = sp.csr_matrix((np.ones(len(rr), dtype=np.int32), (rr, cc)), shape=(len(rows), len(links)))
    hovers = nodes.node_id.tolist()
    coverage = calculate_uav_coverage(nodes, links, nodes, 300.0, 300.0)
    sigs = build_uav_signatures(sequences, hovers, coverage)
    docks = nodes.sample(frac=0.15, random_state=42).copy()
    distances = cdist(docks[["x_coord", "y_coord"]], nodes[["x_coord", "y_coord"]])
    nd = {
        int(d): [hovers[j] for j in np.flatnonzero(distances[i] <= 500.0)]
        for i, d in enumerate(docks.node_id)
    }
    pool = {
        "subnetwork_data": {
            "df_link_sub": links,
            "df_node_sub": nodes,
            "df_candidate_nodes_sub": nodes.copy(),
            "df_dock_candidates": docks,
        },
        "candidate_uav_nodes": hovers,
        "L_j": coverage,
        "N_d": nd,
        "inc": inc,
        "eta": build_eta_matrix(hovers, sigs),
        "sigs": sigs,
        "sequences": sequences,
    }
    design = {
        "network": DATA.name,
        "cases": {"1000": {"indices": indices}},
        "costs": {"avi": 1.0, "uav": 3.5, "dock": 1.3},
        "fov_m": 300,
        "dock_radius_m": 500,
        "dock_ids": docks.node_id.tolist(),
        "solver": {"Threads": 4, "Seed": 42, "TimeLimit": 3600, "MIPGap": 0.0},
        "path_rule": "1000 demand-proportional paths per period; west/east OD weights change by +/-30%",
        "west_east_boundary_x_m": boundary,
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "pool_bundle.pkl").write_bytes(
        pickle.dumps(pool, protocol=pickle.HIGHEST_PROTOCOL)
    )
    (output_dir / "design.json").write_text(
        json.dumps(json_safe(design), indent=2), encoding="utf-8"
    )
    (output_dir / "path_sets.json").write_text(
        json.dumps(json_safe({"periods": period_files, "union_paths": rows}), indent=2),
        encoding="utf-8",
    )
    return (pool, design)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT)
    parser.add_argument("--rebuild", action="store_true")
    args = parser.parse_args()
    pool, design = prepare(args.output_dir, args.rebuild)
    print("Prepared", len(pool["sequences"]), "union paths;", len(pool["N_d"]), "dock candidates")


if __name__ == "__main__":
    main()
