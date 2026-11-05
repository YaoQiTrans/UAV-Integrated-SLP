from typing import Dict, List, Sequence, Tuple

import numpy as np
import scipy.sparse as sp


Signature = Tuple[int, ...]


def build_path_link_sequences(df_paths, link_id_to_idx: Dict[int, int]) -> List[Signature]:
    sequences: List[Signature] = []
    for _, row in df_paths.iterrows():
        sequences.append(
            tuple(link_id_to_idx[link_id] for link_id in row["path_links"] if link_id in link_id_to_idx)
        )
    return sequences


def build_uav_signatures(
    path_link_sequences: Sequence[Signature],
    hover_ids: Sequence[int],
    l_j: Dict[int, List[int]],
) -> Dict[int, List[Signature]]:
    signatures: Dict[int, List[Signature]] = {}
    for hover_id in hover_ids:
        covered_links = set(l_j.get(hover_id, []))
        signatures[hover_id] = [
            tuple(link_idx for link_idx in path_links if link_idx in covered_links)
            for path_links in path_link_sequences
        ]
    return signatures


def build_eta_matrix(
    hover_ids: Sequence[int],
    uav_signatures: Dict[int, List[Signature]],
) -> sp.csr_matrix:
    rows: List[int] = []
    cols: List[int] = []
    data: List[int] = []

    for hover_idx, hover_id in enumerate(hover_ids):
        signatures = uav_signatures.get(hover_id, [])
        for path_idx, signature in enumerate(signatures):
            if signature:
                rows.append(hover_idx)
                cols.append(path_idx)
                data.append(1)

    num_paths = 0 if not hover_ids else len(uav_signatures.get(hover_ids[0], []))
    return sp.csr_matrix(
        (data, (rows, cols)),
        shape=(len(hover_ids), num_paths),
        dtype=np.int8,
    )
