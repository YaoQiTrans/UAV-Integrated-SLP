# src/utils/graph_utils.py
import networkx as nx
import itertools
from tqdm import tqdm

def build_interaction_graph(inc_matrix):
    """
    构建路径交互图。
    如果两条路径共享 Link，则它们在图中相连。
    """
    num_paths = inc_matrix.shape[0]
    G = nx.Graph()
    G.add_nodes_from(range(num_paths))
    
    # 倒排索引加速构建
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
    """
    检查网络连通性并返回连通分量信息。
    这是论文中隐含的一步检查，确保我们了解数据结构。
    
    Returns:
        list of sets: 连通分量列表
    """
    print("🛠️ [Graph Utils] Checking network connectivity...")
    G = build_interaction_graph(inc_matrix)
    components = list(nx.connected_components(G))
    components.sort(key=len, reverse=True)
    
    print(f"   Found {len(components)} connected components.")
    if len(components) > 0:
        print(f"   Largest component covers {len(components[0])} paths.")
        if len(components) > 1:
            print(f"   Second largest covers {len(components[1])} paths.")
            
    return components

def split_data_by_components(data_bundle, components):
    """
    (可选功能) 如果确实发现了多个大的 Component，可以用此函数切分数据。
    Args:
        data_bundle: 包含 inc_matrix, d_jpq 等全量数据
        components: path indices 的列表
    Returns:
        list of sub_data_bundles
    """
    # 这是一个预留接口，以防万一未来用到稀疏数据
    # 实现逻辑就是根据 path indices 切分矩阵和 DataFrame
    pass