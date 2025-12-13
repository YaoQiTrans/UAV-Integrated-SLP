# src/utils/graph_utils.py
import networkx as nx
import itertools
from tqdm import tqdm

def build_interaction_graph(inc_matrix):
    num_paths = inc_matrix.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(num_paths))
    
    rows, cols = inc_matrix.nonzero()
    link_to_paths = {}
    for r, l in zip(rows, cols):
        if l not in link_to_paths: link_to_paths[l] = []
        link_to_paths[l].append(r)
        
    for paths in link_to_paths.values():
        if len(paths) > 1:
            for p1, p2 in itertools.combinations(paths, 2):
                G.add_edge(p1, p2)
    return G

def check_network_connectivity(inc_matrix):
    print("[Graph Utils] Checking network connectivity...")
    G = build_interaction_graph(inc_matrix)
    components = list(nx.connected_components(G))
    components.sort(key=len, reverse=True)
    
    print(f"Found {len(components)} connected components.")   
    return components

def split_data_by_components(data_bundle, components):
    pass