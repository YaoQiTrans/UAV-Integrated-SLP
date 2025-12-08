# src/algorithms/constraint_reduction.py
import itertools
from tqdm import tqdm
import numpy as np
import scipy.sparse as sp
import gc  # 引入垃圾回收机制，应对大规模内存管理

class ConstraintReducer:
    """
    实现论文核心算法：Constraint Reduction (约束缩减)。
    
    包含两个阶段：
    1. Geometric Sieve: 基于物理重叠（Link或UAV视场）筛选相关路径对。
    2. Logical Sieve: 基于集合包含关系（Dominance Rule）剔除冗余约束。
    
    优化特性：
    - 支持分批处理 (Batch Processing) 防止内存溢出。
    - 使用 Global Set 进行快速流式去重。
    """
    
    def __init__(self, inc_matrix, L_j, candidate_nodes, path_link_sets=None):
        """
        Args:
            inc_matrix: 路径-路段关联矩阵 (scipy.sparse)
            L_j (dict): UAV 覆盖关系 {uav_id: [link_indices]}
            candidate_nodes (list): 候选 UAV 节点 ID 列表
            path_link_sets (list of sets, optional): 预计算的每条路径 Link 集合，用于加速
        """
        self.inc_matrix = inc_matrix
        self.L_j = L_j
        self.candidate_nodes = candidate_nodes
        self.num_paths = inc_matrix.shape[0]
        self.num_links = inc_matrix.shape[1]
        
        # 预计算路径的 Link 集合，加速后续查询
        if path_link_sets:
            self.path_link_sets = path_link_sets
        else:
            self.path_link_sets = [set(inc_matrix.getrow(r).indices) for r in range(self.num_paths)]
            
        # 构建辅助矩阵以加速几何筛选和 UAV 查找
        self._build_auxiliary_matrices()

    def _build_auxiliary_matrices(self):
        """
        预计算 Path-UAV 关系矩阵，用于向量化加速。
        """
        # 1. 构建 UAV-Link 覆盖矩阵 (Sparse)
        rows, cols, data = [], [], []
        for u_idx, uid in enumerate(self.candidate_nodes):
            covered_links = self.L_j.get(uid, [])
            for l_idx in covered_links:
                if 0 <= l_idx < self.num_links:
                    rows.append(u_idx)
                    cols.append(l_idx)
                    data.append(1)
        
        uav_link_matrix = sp.csr_matrix(
            (data, (rows, cols)), 
            shape=(len(self.candidate_nodes), self.num_links), 
            dtype=int
        )

        # 2. 构建 Path-UAV 关联矩阵 (Sparse)
        # 公式: Path_UAV = Path_Link * Link_UAV.T
        self.path_uav_matrix = self.inc_matrix @ uav_link_matrix.T
        
        # 二值化：我们只关心是否有交集
        self.path_uav_matrix.data = np.ones_like(self.path_uav_matrix.data)

    def run(self, logical_reduction=False, batch_size=50000):
        """
        执行缩减流程。
        
        Args:
            logical_reduction (bool): 
                - False: 仅执行几何筛选 + 基础去重 (Fast, 适用于 Heuristic/Large Grid)。
                - True:  执行几何筛选 + 深度逻辑筛选 (Exact, 适用于 MIP/Small Grid)。
            batch_size (int): 
                - 每次处理的路径对数量。建议 20000-50000。
                - 较小的值能防止 Grid=40/50 时的内存溢出 (Error 0x10e)。
        """
        print(f"⚡ [Constraint Reduction] Starting... (Logical={logical_reduction}, Batch={batch_size})")
        
        # --- Phase 1: Geometric Sieve (物理重叠筛选) ---
        # 返回的是 numpy array 索引，内存占用可控
        rows, cols = self._geometric_sieve()
        total_pairs = len(rows)
        # print(f"   -> Found {total_pairs} geometrically relevant pairs.")

        # --- Phase 1.5: Constraint Generation & Fast Deduplication ---
        # 使用 Set 作为全局累加器，实现“边生成边去重”，避免 List+List 导致的内存爆炸
        final_constraints_set = set()

        # 预处理：提取辅助数据，避免在循环中重复访问 self
        uav_fov_sets = {uid: set(links) for uid, links in self.L_j.items()}
        # 预取 UAV 索引列表 (List of Arrays)，避免 getrow 开销
        path_uav_indices = [
            self.path_uav_matrix.indices[self.path_uav_matrix.indptr[i]:self.path_uav_matrix.indptr[i+1]] 
            for i in range(self.num_paths)
        ]

        # 分批处理循环
        num_batches = (total_pairs + batch_size - 1) // batch_size
        
        # 使用 tqdm 显示进度，但不在内部嵌套，避免刷屏
        for b in tqdm(range(num_batches), desc="   - Processing Batches"):
            start_idx = b * batch_size
            end_idx = min((b + 1) * batch_size, total_pairs)
            
            # 1. 切片提取当前批次 (Numpy Slicing 极快)
            batch_rows = rows[start_idx:end_idx]
            batch_cols = cols[start_idx:end_idx]
            
            # 2. 生成当前批次的约束 (Returns list of frozensets)
            batch_raw_constraints = self._generate_distinguishing_sets_batch(
                batch_rows, batch_cols, uav_fov_sets, path_uav_indices
            )
            
            # 3. 更新到全局 Set (哈希去重，原地更新，极快)
            if batch_raw_constraints:
                final_constraints_set.update(batch_raw_constraints)
            
            # 4. 显式清理内存：删除临时变量并强制 GC
            del batch_raw_constraints
            del batch_rows
            del batch_cols
            gc.collect()

        # 将 Set 转回 List
        # 此时得到的约束集合已经去除了完全重复项
        final_constraints_list = list(final_constraints_set)
        
        # --- Phase 2: Logical Sieve (逻辑筛选/子集剔除) ---
        # 仅当 logical_reduction=True 时执行，因为这是 O(N^2) 操作
        if logical_reduction:
            final_constraints_list = self._logical_sieve_strict(final_constraints_list)
        else:
            # 如果不进行逻辑筛选，我们已经有了“几何筛选+基础去重”的结果
            pass
            
        # print(f"   -> Reduction Complete. Final Constraints: {len(final_constraints_list)}")
        return final_constraints_list

    def _geometric_sieve(self):
        """
        Phase 1: 快速找出空间相关的路径对。
        使用矩阵乘法 P @ P.T，只返回非零元素的索引。
        """
        ground_interactions = self.inc_matrix @ self.inc_matrix.T
        aerial_interactions = self.path_uav_matrix @ self.path_uav_matrix.T
        total_interactions = ground_interactions + aerial_interactions
        
        # 提取上三角 (去重 + 去自环)
        triu_interactions = sp.triu(total_interactions, k=1)
        return triu_interactions.nonzero() # Returns (rows_array, cols_array)

    def _generate_distinguishing_sets_batch(self, rows, cols, uav_fov_sets, path_uav_indices):
        """
        生成指定批次的区分集合。
        静态化逻辑，尽量减少 self 调用。
        """
        constraint_sets = []
        
        # 使用 zip 迭代
        for r1, r2 in zip(rows, cols):
            dist_set = set()
            
            # --- Ground Logic (Links) ---
            diff_links = self.path_link_sets[r1].symmetric_difference(self.path_link_sets[r2])
            for idx in diff_links:
                dist_set.add(('l', idx))
            
            # --- Aerial Logic (UAVs) ---
            uavs_r1 = path_uav_indices[r1]
            uavs_r2 = path_uav_indices[r2]
            
            if len(uavs_r1) > 0 or len(uavs_r2) > 0:
                relevant_uav_indices = np.union1d(uavs_r1, uavs_r2)
                for u_idx in relevant_uav_indices:
                    uav_id = self.candidate_nodes[u_idx]
                    fov = uav_fov_sets.get(uav_id)
                    if not fov: continue
                    
                    sp1 = self.path_link_sets[r1].intersection(fov)
                    sp2 = self.path_link_sets[r2].intersection(fov)
                    
                    if sp1 != sp2:
                        dist_set.add(('u', u_idx))
            
            if dist_set:
                constraint_sets.append(frozenset(dist_set))
                
        return constraint_sets

    def _logical_sieve_strict(self, unique_constraints):
        """
        Phase 2: 严格的逻辑筛选 (Dominance Check)。
        剔除所有父集 (Supersets)，只保留最小集合 (Minimal Sets)。
        复杂度 O(N^2)，仅建议在 Exact MIP 模式或 N 较小时使用。
        """
        if not unique_constraints:
            return []
            
        # print(f"   [Logical Sieve] Starting rigorous dominance check on {len(unique_constraints)} items...")
        
        # 按长度排序，先处理短的集合
        sorted_sets = sorted(unique_constraints, key=len)
        kept_sets = []
        
        # 贪婪检查
        for current_set in tqdm(sorted_sets, desc="   - Logical Reduction"):
            is_redundant = False
            for kept_set in kept_sets:
                # 如果当前集合包含了一个已经保留的更小集合，则当前集合冗余
                if kept_set.issubset(current_set):
                    is_redundant = True
                    break
            
            if not is_redundant:
                kept_sets.append(current_set)
                
        return kept_sets