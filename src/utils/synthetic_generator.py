import networkx as nx
import pandas as pd
import numpy as np
import scipy.sparse
from tqdm import tqdm

class SyntheticGenerator:
    def __init__(self, node_spacing=300):
        self.spacing = node_spacing

    def generate_grid_graph(self, side_length):
        # undirected 2d graph
        G = nx.grid_2d_graph(side_length, side_length)
        
        # rename: (0, 1) -> "0_1"
        mapping = {node: f"{node[0]}_{node[1]}" for node in G.nodes()}
        G = nx.relabel_nodes(G, mapping)
        
        pos = {}
        for node_id in G.nodes():
            x_idx, y_idx = map(int, node_id.split('_'))
            pos[node_id] = (x_idx * self.spacing, y_idx * self.spacing)
        nx.set_node_attributes(G, pos, 'pos')
        return G

    def _get_link_id(self, u, v):
        n1, n2 = sorted((u, v))
        return f"{n1}-{n2}"

    def generate_unique_paths(self, G, target_count, min_dist=600):
        unique_paths = set()
        final_paths_list = []
        
        nodes = list(G.nodes())
        max_attempts = target_count * 50
        attempts = 0
        
        pbar = tqdm(total=target_count, desc="Generating Paths", leave=False)
        
        while len(final_paths_list) < target_count and attempts < max_attempts:
            attempts += 1
            
            # randomly capture OD
            u, v = np.random.choice(nodes, 2, replace=False)
            
            u_pos = np.array(G.nodes[u]['pos'])
            v_pos = np.array(G.nodes[v]['pos'])
            if np.linalg.norm(u_pos - v_pos) < min_dist:
                continue
            try:
                node_path = nx.shortest_path(G, u, v)

                # control the length of path
                if len(node_path) < 3:
                    continue
                
                link_set = set()
                for i in range(len(node_path) - 1):
                    link_id = self._get_link_id(node_path[i], node_path[i+1])
                    link_set.add(link_id)
                
                path_frozen = frozenset(link_set)
                if path_frozen not in unique_paths:
                    unique_paths.add(path_frozen)
                    final_paths_list.append(link_set)
                    pbar.update(1)
                    
            except nx.NetworkXNoPath:
                continue
        
        pbar.close()
        
        if len(final_paths_list) < target_count:
            print(f"Warning: Only generated {len(final_paths_list)}/{target_count} paths.")
            
        return final_paths_list

    def create_bundle(self, side_length, paths_per_node_ratio=2.0, num_periods=3):
        G = self.generate_grid_graph(side_length)
        num_nodes = len(G.nodes())
        target_k = int(num_nodes * paths_per_node_ratio)
        print(f"   [Grid {side_length}x{side_length}] Nodes: {num_nodes}, Target Paths per Period: {target_k}")

        node_rows = []
        for n, data in G.nodes(data=True):
            node_rows.append({
                'node_id': n, 
                'x_coord': data['pos'][0], 
                'y_coord': data['pos'][1]
            })
        df_node = pd.DataFrame(node_rows)
        
        link_rows = []
        for u, v in G.edges():
            link_id = self._get_link_id(u, v)
            link_rows.append({
                'link_id': link_id,
                'u_node_id': u,
                'v_node_id': v,
                'geometry': None
            })
        df_link = pd.DataFrame(link_rows)
        
        link_id_to_idx = {l: i for i, l in enumerate(df_link['link_id'])}
        num_links = len(df_link)

        df_candidates = df_node.copy()
        radius_sq = 220**2 
        
        L_j = {}
        link_coords = []
        for _, row in df_link.iterrows():
            u_pos = np.array(G.nodes[row['u_node_id']]['pos'])
            v_pos = np.array(G.nodes[row['v_node_id']]['pos'])
            mid_point = (u_pos + v_pos) / 2
            link_coords.append(mid_point)
        link_coords = np.array(link_coords)
        
        node_coords = df_node[['x_coord', 'y_coord']].values
        for i, node_id in enumerate(df_node['node_id']):
            center = node_coords[i]
            dists_sq = np.sum((link_coords - center)**2, axis=1)
            covered_mask = dists_sq <= radius_sq
            covered_indices = np.where(covered_mask)[0].tolist()
            if covered_indices:
                L_j[node_id] = covered_indices

        inc_matrix_by_period = {}
        
        for t in range(num_periods):
            p_name = f"period_{t}"
            path_sets = self.generate_unique_paths(G, target_k)
            
            rows, cols, data = [], [], []
            for r_idx, p_links in enumerate(path_sets):
                for lid in p_links:
                    if lid in link_id_to_idx:
                        rows.append(r_idx)
                        cols.append(link_id_to_idx[lid])
                        data.append(1)
            
            inc_mat = scipy.sparse.csr_matrix(
                (data, (rows, cols)), 
                shape=(len(path_sets), num_links)
            )
            inc_matrix_by_period[p_name] = inc_mat

        sub_data = {
            'df_link_sub': df_link,
            'df_candidate_nodes_sub': df_candidates,
            'df_node_sub': df_node,
            'df_path_sub': None
        }
        
        bundle = {
            "scale_N": num_nodes,
            "subnetwork_data": sub_data,
            "L_j": L_j,
            "dynamic_params": {
                "inc_matrix_by_period": inc_matrix_by_period
            },
            "sub_incidence_matrix": None, 
            "d_jpq": None 
        }
        
        return bundle