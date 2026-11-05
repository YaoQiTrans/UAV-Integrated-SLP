"""Minimal TNTP loader and path-pool utilities for Appendix C.

TNTP networks are used as topological benchmark networks for Castillo-type
AVI path observability. Directed TNTP arcs are converted to undirected edges.
For Appendix C, positive OD demands are also aggregated into unordered OD pairs
before path generation, because the Castillo-type model in this experiment uses
undirected path edge sets and cannot distinguish opposite directions.
"""

from __future__ import annotations

import itertools
import os
import pickle
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Tuple

import networkx as nx


EdgeKey = Tuple[int, int]
PathEdgeSet = frozenset[int]


def find_tntp_file(network_dir: str | os.PathLike, suffix: str) -> Path:
    """Return the first TNTP file in network_dir with the requested suffix."""
    path = Path(network_dir)
    matches = sorted(path.glob(f"*{suffix}.tntp"))
    if not matches:
        raise FileNotFoundError(f"No '*{suffix}.tntp' file found in {path}")
    return matches[0]


def read_tntp_network(network_dir: str | os.PathLike) -> List[Dict[str, Any]]:
    """Read a TNTP network file.

    Only init node, term node, length, and free-flow time are used. The
    free-flow time is used as the shortest-path weight when available.
    """
    net_file = find_tntp_file(network_dir, "_net")
    links: List[Dict[str, Any]] = []

    with open(net_file, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("~") or line.startswith("<"):
                continue
            line = line.split("~", 1)[0].replace(";", " ").strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                u = int(float(parts[0]))
                v = int(float(parts[1]))
            except ValueError:
                continue

            length = float(parts[3]) if len(parts) > 3 else 1.0
            free_flow_time = float(parts[4]) if len(parts) > 4 else length
            weight = free_flow_time if free_flow_time > 0 else max(length, 1.0)
            links.append({"u": u, "v": v, "length": length, "weight": weight})

    if not links:
        raise ValueError(f"No links parsed from {net_file}")
    return links


def read_tntp_trips(network_dir: str | os.PathLike) -> List[Tuple[int, int, float]]:
    """Read positive directed OD demands from a TNTP trips file."""
    trips_file = find_tntp_file(network_dir, "_trips")
    trips: List[Tuple[int, int, float]] = []
    origin = None
    od_pattern = re.compile(r"(\d+)\s*:\s*([-+0-9.eE]+)")

    with open(trips_file, "r", encoding="utf-8", errors="ignore") as f:
        for raw in f:
            line = raw.strip()
            if not line or line.startswith("~") or line.startswith("<"):
                continue

            origin_match = re.match(r"Origin\s+(\d+)", line, flags=re.IGNORECASE)
            if origin_match:
                origin = int(origin_match.group(1))
                continue

            if origin is None:
                continue

            for dest_text, demand_text in od_pattern.findall(line):
                dest = int(dest_text)
                demand = float(demand_text)
                if demand > 0 and dest != origin:
                    trips.append((origin, dest, demand))

    if not trips:
        raise ValueError(f"No positive OD demands parsed from {trips_file}")
    return trips


def aggregate_undirected_trips(
    directed_trips: Iterable[Tuple[int, int, float]],
) -> List[Tuple[int, int, float]]:
    """Aggregate directed OD demands into unordered OD pairs.

    For the undirected Castillo benchmark, (o, d) and (d, o) are equivalent
    after paths are converted into undirected edge sets. We therefore select
    high-demand unordered OD pairs using the summed two-way demand.
    """
    demand_by_pair: Dict[Tuple[int, int], float] = {}
    for origin, dest, demand in directed_trips:
        if origin == dest or demand <= 0:
            continue
        key = tuple(sorted((int(origin), int(dest))))
        demand_by_pair[key] = demand_by_pair.get(key, 0.0) + float(demand)

    return [
        (origin, dest, demand)
        for (origin, dest), demand in sorted(
            demand_by_pair.items(), key=lambda item: item[1], reverse=True
        )
    ]


def build_undirected_graph(links: Iterable[Dict[str, Any]]) -> Tuple[nx.Graph, Dict[EdgeKey, int]]:
    """Convert directed TNTP arcs to a simple undirected weighted graph."""
    graph = nx.Graph()
    edge_id_by_key: Dict[EdgeKey, int] = {}

    for link in links:
        u = int(link["u"])
        v = int(link["v"])
        if u == v:
            continue
        key = tuple(sorted((u, v)))
        weight = float(link.get("weight", 1.0))

        if key not in edge_id_by_key:
            edge_id_by_key[key] = len(edge_id_by_key)
            graph.add_edge(u, v, weight=weight, edge_id=edge_id_by_key[key])
        elif weight < graph[u][v]["weight"]:
            graph[u][v]["weight"] = weight

    if graph.number_of_edges() == 0:
        raise ValueError("The undirected graph has no edges.")
    return graph, edge_id_by_key


def node_path_to_edge_set(graph: nx.Graph, node_path: List[int]) -> PathEdgeSet:
    edge_ids = []
    for u, v in zip(node_path[:-1], node_path[1:]):
        edge_ids.append(int(graph[u][v]["edge_id"]))
    return frozenset(edge_ids)


def node_path_cost(graph: nx.Graph, node_path: List[int]) -> float:
    return float(
        sum(float(graph[u][v].get("weight", 1.0)) for u, v in zip(node_path[:-1], node_path[1:]))
    )


def generate_top_od_undirected_paths(
    *,
    graph: nx.Graph,
    undirected_trips: List[Tuple[int, int, float]],
    max_paths: int,
    top_od_pairs: int = 100,
    max_paths_per_od: int = 40,
    max_detour_ratio: float = 2.0,
    min_edges: int = 1,
) -> Dict[str, Any]:
    """Generate a unique undirected path pool from top-demand unordered ODs.

    For each selected OD pair, shortest simple paths are enumerated in increasing
    path cost. We accept at most `max_paths_per_od` unique undirected edge sets
    and stop that OD once the path cost exceeds
    `max_detour_ratio * shortest_path_cost`. The global pool stops at
    `max_paths`.
    """
    selected = undirected_trips[:top_od_pairs]
    seen: set[PathEdgeSet] = set()
    path_edge_sets: List[PathEdgeSet] = []
    path_node_sequences: List[List[int]] = []
    path_costs: List[float] = []
    od_summaries: List[Dict[str, Any]] = []

    for origin, dest, demand in selected:
        summary: Dict[str, Any] = {
            "origin": int(origin),
            "destination": int(dest),
            "demand": float(demand),
            "accepted_paths": 0,
            "shortest_cost": None,
            "stopped_by_detour_cap": False,
            "skipped": False,
        }

        if origin not in graph or dest not in graph:
            summary["skipped"] = True
            od_summaries.append(summary)
            continue

        try:
            generator = nx.shortest_simple_paths(graph, origin, dest, weight="weight")
            shortest_cost = None

            for node_path_iter in generator:
                node_path = list(node_path_iter)
                cost = node_path_cost(graph, node_path)
                if shortest_cost is None:
                    shortest_cost = cost
                    summary["shortest_cost"] = float(cost)

                if shortest_cost > 0 and cost > max_detour_ratio * shortest_cost:
                    summary["stopped_by_detour_cap"] = True
                    break

                edge_set = node_path_to_edge_set(graph, node_path)
                if len(edge_set) < min_edges or edge_set in seen:
                    continue

                seen.add(edge_set)
                path_edge_sets.append(edge_set)
                path_node_sequences.append(node_path)
                path_costs.append(float(cost))
                summary["accepted_paths"] += 1

                if len(path_edge_sets) >= max_paths:
                    od_summaries.append(summary)
                    return {
                        "path_edge_sets": path_edge_sets,
                        "path_node_sequences": path_node_sequences,
                        "path_costs": path_costs,
                        "od_summaries": od_summaries,
                    }
                if summary["accepted_paths"] >= max_paths_per_od:
                    break

        except (nx.NetworkXNoPath, nx.NodeNotFound):
            summary["skipped"] = True

        od_summaries.append(summary)

    return {
        "path_edge_sets": path_edge_sets,
        "path_node_sequences": path_node_sequences,
        "path_costs": path_costs,
        "od_summaries": od_summaries,
    }


def prepare_tntp_undirected_path_pool(
    *,
    tntp_root: str | os.PathLike,
    network_name: str,
    max_paths: int = 1000,
    top_od_pairs: int = 100,
    max_paths_per_od: int = 40,
    max_detour_ratio: float = 2.0,
    min_edges: int = 1,
) -> Dict[str, Any]:
    """Prepare one TNTP network and generate a saved Appendix C path pool."""
    network_dir = Path(tntp_root) / network_name
    if not network_dir.exists():
        raise FileNotFoundError(f"TNTP network directory does not exist: {network_dir}")

    links = read_tntp_network(network_dir)
    directed_trips = read_tntp_trips(network_dir)
    undirected_trips = aggregate_undirected_trips(directed_trips)
    graph, edge_id_by_key = build_undirected_graph(links)

    generated = generate_top_od_undirected_paths(
        graph=graph,
        undirected_trips=undirected_trips,
        max_paths=max_paths,
        top_od_pairs=top_od_pairs,
        max_paths_per_od=max_paths_per_od,
        max_detour_ratio=max_detour_ratio,
        min_edges=min_edges,
    )

    return {
        "network": network_name,
        "source": "TNTP",
        "path_generation": "top_demand_unordered_od_k_shortest",
        "max_paths": int(max_paths),
        "top_od_pairs": int(top_od_pairs),
        "max_paths_per_od": int(max_paths_per_od),
        "max_detour_ratio": float(max_detour_ratio),
        "min_edges": int(min_edges),
        "num_nodes": graph.number_of_nodes(),
        "num_edges": graph.number_of_edges(),
        "edge_id_by_key": edge_id_by_key,
        "path_edge_sets": generated["path_edge_sets"],
        "path_node_sequences": generated["path_node_sequences"],
        "path_costs": generated["path_costs"],
        "num_generated_paths": len(generated["path_edge_sets"]),
        "total_positive_od_pairs": len(directed_trips),
        "total_positive_unordered_od_pairs": len(undirected_trips),
        "selected_od_pairs": min(int(top_od_pairs), len(undirected_trips)),
        "od_summaries": generated["od_summaries"],
    }


def save_prepared_tntp_paths(data: Dict[str, Any], output_dir: str | os.PathLike) -> Dict[str, str]:
    """Save a prepared TNTP path pool as PKL and a readable JSON summary."""
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    network = data["network"]

    pkl_path = out_dir / f"{network}_paths.pkl"
    json_path = out_dir / f"{network}_paths_summary.json"

    with open(pkl_path, "wb") as f:
        pickle.dump(data, f)

    summary = {
        k: v
        for k, v in data.items()
        if k not in {"edge_id_by_key", "path_edge_sets", "path_node_sequences", "path_costs"}
    }
    with open(json_path, "w", encoding="utf-8") as f:
        import json

        json.dump(summary, f, indent=2, ensure_ascii=False)

    return {"pkl": str(pkl_path), "json": str(json_path)}


def load_prepared_tntp_paths(prepared_root: str | os.PathLike, network_name: str) -> Dict[str, Any]:
    path = Path(prepared_root) / f"{network_name}_paths.pkl"
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared TNTP path pool not found: {path}\n"
            f"Run prepare_appendix_c_tntp_paths.py first."
        )
    with open(path, "rb") as f:
        return pickle.load(f)


# Backward-compatible direct loader. It now uses unordered OD aggregation.
def load_tntp_undirected_paths(
    *,
    tntp_root: str | os.PathLike,
    network_name: str,
    max_paths: int,
    k_per_od: int = 40,
    min_edges: int = 1,
) -> Dict[str, Any]:
    return prepare_tntp_undirected_path_pool(
        tntp_root=tntp_root,
        network_name=network_name,
        max_paths=max_paths,
        top_od_pairs=100,
        max_paths_per_od=k_per_od,
        max_detour_ratio=2.0,
        min_edges=min_edges,
    )


def load_tntp_path_pool(path_file):
    """Load a prepared Appendix-C TNTP path pool."""
    import pickle
    from pathlib import Path

    path = Path(path_file)
    if not path.exists():
        raise FileNotFoundError(
            f"Prepared TNTP path pool not found: {path}\n"
            "Run the Appendix-C TNTP path preparation script first."
        )

    with open(path, "rb") as f:
        data = pickle.load(f)

    required = ["network", "source", "num_nodes", "num_edges", "path_edge_sets"]
    missing = [k for k in required if k not in data]
    if missing:
        raise KeyError(f"Prepared path pool {path} is missing keys: {missing}")

    return data
