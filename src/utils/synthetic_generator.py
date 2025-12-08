import networkx as nx
import pandas as pd
import numpy as np
import scipy.sparse
from tqdm import tqdm

class SyntheticGenerator:
    """
    合成数据生成器：生成无向网格路网和固定密度的随机路径流。
    专门用于 Section 7.2.2 的空间规模压力测试。
    """
    def __init__(self, node_spacing=300): # 300米是合成网格路网的物理尺度，即路段长度
        self.spacing = node_spacing

    def generate_grid_graph(self, side_length):
        """
        生成 N x N 的无向网格图。
        """
        # 生成二维网格图 (默认是无向图)
        G = nx.grid_2d_graph(side_length, side_length)
        
        # 节点重命名: (0, 1) -> "0_1"
        mapping = {node: f"{node[0]}_{node[1]}" for node in G.nodes()}
        G = nx.relabel_nodes(G, mapping)
        
        # 分配物理坐标
        pos = {}
        for node_id in G.nodes():
            x_idx, y_idx = map(int, node_id.split('_'))
            # 缩放坐标
            pos[node_id] = (x_idx * self.spacing, y_idx * self.spacing)
        
        nx.set_node_attributes(G, pos, 'pos')
        return G

    def _get_link_id(self, u, v):
        """
        生成无向 Link ID。保证 (u, v) 和 (v, u) 得到相同的 ID。
        """
        # 简单的字符串排序拼接
        n1, n2 = sorted((u, v))
        return f"{n1}-{n2}"

    def generate_unique_paths(self, G, target_count, min_dist=600):
        """
        生成指定数量的唯一路径。
        
        Args:
            G: NetworkX Graph
            target_count: 需要生成的路径数量
            min_dist: 起终点最小欧氏距离 (避免过短路径)
        
        Returns:
            list of sets: 每个元素是一个包含 Link ID 的集合
        """
        unique_paths = set() # 用于去重 (存 frozenset)
        final_paths_list = [] # 最终列表 (存 set)
        
        nodes = list(G.nodes())
        max_attempts = target_count * 50 # 防止死循环
        attempts = 0
        
        # 进度条
        pbar = tqdm(total=target_count, desc="   Generating Paths", leave=False)
        
        while len(final_paths_list) < target_count and attempts < max_attempts:
            attempts += 1
            
            # 随机采样 OD
            u, v = np.random.choice(nodes, 2, replace=False)
            
            # 1. 距离检查
            u_pos = np.array(G.nodes[u]['pos'])
            v_pos = np.array(G.nodes[v]['pos'])
            if np.linalg.norm(u_pos - v_pos) < min_dist:
                continue
            
            try:
                # 2. 最短路计算 (节点序列)
                # NetworkX 的 shortest_path 在无权图中默认用 BFS
                node_path = nx.shortest_path(G, u, v)

                # 控制路径长度，至少需要 3 个节点 (即 2 条 Link)
                if len(node_path) < 3:
                    continue
                
                # 3. 转换为 Link 集合
                link_set = set()
                for i in range(len(node_path) - 1):
                    link_id = self._get_link_id(node_path[i], node_path[i+1])
                    link_set.add(link_id)
                
                # 4. 去重检查
                path_frozen = frozenset(link_set)
                if path_frozen not in unique_paths:
                    unique_paths.add(path_frozen)
                    final_paths_list.append(link_set)
                    pbar.update(1)
                    
            except nx.NetworkXNoPath:
                continue
        
        pbar.close()
        
        if len(final_paths_list) < target_count:
            print(f"⚠️ Warning: Only generated {len(final_paths_list)}/{target_count} paths.")
            
        return final_paths_list

    def create_bundle(self, side_length, paths_per_node_ratio=2.0, num_periods=3):
        """
        生成完整的 Data Bundle。
        
        Args:
            side_length: 网格边长 (例如 10 表示 10x10)
            paths_per_node_ratio: 路径密度控制 (Total Paths = Nodes * Ratio)
            num_periods: 生成几个时段的数据
        """
        # 1. 生成图
        G = self.generate_grid_graph(side_length)
        num_nodes = len(G.nodes())
        
        # 计算目标路径数 (密度控制)
        target_k = int(num_nodes * paths_per_node_ratio)
        print(f"   [Grid {side_length}x{side_length}] Nodes: {num_nodes}, Target Paths per Period: {target_k}")

        # 2. 构建 df_node
        node_rows = []
        for n, data in G.nodes(data=True):
            node_rows.append({
                'node_id': n, 
                'x_coord': data['pos'][0], 
                'y_coord': data['pos'][1]
            })
        df_node = pd.DataFrame(node_rows)
        
        # 3. 构建 df_link (无向)
        link_rows = []
        for u, v in G.edges():
            link_id = self._get_link_id(u, v)
            link_rows.append({
                'link_id': link_id,
                'u_node_id': u,
                'v_node_id': v,
                'geometry': None # 模拟字段
            })
        df_link = pd.DataFrame(link_rows)
        
        # 建立 Link ID -> Index 映射
        link_id_to_idx = {l: i for i, l in enumerate(df_link['link_id'])}
        num_links = len(df_link)

        # 4. 候选点 (全量节点)
        df_candidates = df_node.copy()
        
        # 5. 几何覆盖计算 (L_j) - 简化版模拟
        # 找出每个节点半径 R 内的所有 Link
        # 这里的判定标准：Link 的中点在覆盖半径内
        # 假设 UAV FOV = 300x300, 半径约等于 212m
        radius_sq = 220**2 
        
        L_j = {}
        link_coords = []
        # 预计算所有 Link 的中点坐标
        for _, row in df_link.iterrows():
            u_pos = np.array(G.nodes[row['u_node_id']]['pos'])
            v_pos = np.array(G.nodes[row['v_node_id']]['pos'])
            mid_point = (u_pos + v_pos) / 2
            link_coords.append(mid_point)
        link_coords = np.array(link_coords)
        
        # 暴力计算覆盖 (网格规则，速度很快)
        node_coords = df_node[['x_coord', 'y_coord']].values
        for i, node_id in enumerate(df_node['node_id']):
            center = node_coords[i]
            # 计算到所有 Link 中点的距离
            dists_sq = np.sum((link_coords - center)**2, axis=1)
            covered_mask = dists_sq <= radius_sq
            # 获取覆盖的 Link 索引
            covered_indices = np.where(covered_mask)[0].tolist()
            if covered_indices:
                L_j[node_id] = covered_indices

        # 6. 生成多时段动态参数
        inc_matrix_by_period = {}
        
        for t in range(num_periods):
            p_name = f"period_{t}"
            # 生成唯一路径
            path_sets = self.generate_unique_paths(G, target_k)
            
            # 构建稀疏矩阵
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

        # 7. 封装 Bundle
        sub_data = {
            'df_link_sub': df_link,
            'df_candidate_nodes_sub': df_candidates,
            'df_node_sub': df_node,
            'df_path_sub': None # 动态模型不需要
        }
        
        bundle = {
            "scale_N": num_nodes,
            "subnetwork_data": sub_data,
            "L_j": L_j,
            "dynamic_params": {
                "inc_matrix_by_period": inc_matrix_by_period
            },
            # 兼容字段
            "sub_incidence_matrix": None, 
            "d_jpq": None 
        }
        
        return bundle