"""Prepare TNTP path pools for Appendix C Castillo-HCRA experiments.

This script generates undirected path pools for TNTP benchmark networks using
high-demand unordered OD pairs. The generated path pools are cached so that the
Appendix C experiment script can reuse the exact same path sets.
"""

from __future__ import annotations

from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))


import argparse
import json
import os
from typing import Any, Dict, List


from src.config import Config
from src.data.tntp_loader import (
    find_tntp_file,
    prepare_tntp_undirected_path_pool,
    save_prepared_tntp_paths,
)


TNTP_NETWORKS = [
    "SiouxFalls",
    "Chicago-Sketch",
    "Terrassa-Asymmetric",
]

MAX_PATHS = 1000
TOP_OD_PAIRS = 500
MAX_PATHS_PER_OD = {
    "SiouxFalls": 5,
    "Chicago-Sketch": 3,
    "Terrassa-Asymmetric": 3,
}
MAX_DETOUR_RATIO = 2.0
MIN_EDGES = 1


def make_prepared_dir(cfg: Config) -> str:
    path = os.path.join(cfg.PREPROCESSED_DIR, "appendix_c_castillo_paths")
    os.makedirs(path, exist_ok=True)
    return path


def compact_summary(data: Dict[str, Any]) -> Dict[str, Any]:
    od_summaries = data.get("od_summaries", [])
    used_counts = [
        int(item.get("accepted_paths", 0))
        for item in od_summaries
        if int(item.get("accepted_paths", 0)) > 0
    ]

    num_od_pairs_used = len(used_counts)
    avg_paths_per_used_od = sum(used_counts) / num_od_pairs_used if num_od_pairs_used else 0.0
    max_paths_from_single_od = max(used_counts) if used_counts else 0

    return {
        "network": data["network"],
        "num_nodes": data["num_nodes"],
        "num_edges": data["num_edges"],
        "num_generated_paths": data["num_generated_paths"],
        "total_positive_od_pairs": data["total_positive_od_pairs"],
        "total_positive_unordered_od_pairs": data["total_positive_unordered_od_pairs"],
        "selected_od_pairs": data["selected_od_pairs"],
        "num_od_pairs_used": num_od_pairs_used,
        "avg_paths_per_used_od": avg_paths_per_used_od,
        "max_paths_from_single_od": max_paths_from_single_od,
        "max_paths": data["max_paths"],
        "top_od_pairs": data["top_od_pairs"],
        "max_paths_per_od": data["max_paths_per_od"],
        "max_detour_ratio": data["max_detour_ratio"],
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare TNTP path pools for Appendix C.")
    parser.add_argument(
        "--network",
        default="all",
        choices=["all", *TNTP_NETWORKS],
        help="Appendix C.1 network; 'all' prepares the three TNTP networks used in R1.",
    )
    parser.add_argument("--max-paths", type=int, default=MAX_PATHS)
    parser.add_argument("--top-od-pairs", type=int, default=TOP_OD_PAIRS)
    parser.add_argument(
        "--max-paths-per-od",
        type=int,
        help="Paths per OD pair: defaults to 5 for SiouxFalls and 3 for the other networks.",
    )
    parser.add_argument("--max-detour-ratio", type=float, default=MAX_DETOUR_RATIO)
    parser.add_argument("--min-edges", type=int, default=MIN_EDGES)
    parser.add_argument(
        "--force", action="store_true", help="Overwrite existing prepared path files."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = Config()

    networks: List[str] = TNTP_NETWORKS if args.network == "all" else [args.network]
    tntp_root = os.path.join(cfg.DATA_DIR, "TransportationNetworks")
    # Validate the complete selection before writing outputs or reusing caches.
    for network in networks:
        for suffix in ("_net", "_trips"):
            find_tntp_file(os.path.join(tntp_root, network), suffix)
    output_dir = make_prepared_dir(cfg)

    all_summaries = []
    for network in networks:
        pkl_path = os.path.join(output_dir, f"{network}_paths.pkl")
        if os.path.exists(pkl_path) and not args.force:
            print(f"Skip existing path pool: {network}. Use --force to overwrite.")
            continue

        print(f"\n=== Preparing {network} ===")
        data = prepare_tntp_undirected_path_pool(
            tntp_root=tntp_root,
            network_name=network,
            max_paths=args.max_paths,
            top_od_pairs=args.top_od_pairs,
            max_paths_per_od=(
                args.max_paths_per_od
                if args.max_paths_per_od is not None
                else MAX_PATHS_PER_OD[network]
            ),
            max_detour_ratio=args.max_detour_ratio,
            min_edges=args.min_edges,
        )
        paths = save_prepared_tntp_paths(data, output_dir)
        summary = compact_summary(data)
        all_summaries.append(summary)

        print(
            f"Saved {network}: paths={data['num_generated_paths']}, "
            f"nodes={data['num_nodes']}, edges={data['num_edges']}, "
            f"unordered_ODs={data['total_positive_unordered_od_pairs']}"
        )
        print(f"  PKL:  {paths['pkl']}")
        print(f"  JSON: {paths['json']}")

    if all_summaries:
        summary_path = os.path.join(output_dir, "_last_prepare_summary.json")
        with open(summary_path, "w", encoding="utf-8") as f:
            json.dump(all_summaries, f, indent=2, ensure_ascii=False)
        print(f"\nBatch summary: {summary_path}")


if __name__ == "__main__":
    main()
