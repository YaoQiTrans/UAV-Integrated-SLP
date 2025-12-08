# src/algorithms/heuristics.py
import heapq
import time
from collections import defaultdict

class IterativeFleetExpansionSolver:
    """
    对应论文算法模块：Iterative Fleet Expansion with Residual Greedy Heuristic。
    
    直接利用 ConstraintReducer 的输出 (Reduced Constraints) 作为贪婪算法的 Universe。
    保证了启发式算法与 MIP 模型解决的是同一个精简后的问题。
    """
    
    def __init__(self, constraints_by_period, config):
        """
        Args:
            constraints_by_period (dict): {period_name: list_of_constraint_sets}
                                          每个 constraint_set 是一个 frozenset，包含 ('l', idx) 或 ('u', idx)
            config (Config): 全局配置对象
        """
        self.cfg = config
        self.constraints_by_period = constraints_by_period
        
        # 1. 构建倒排索引 (Profiles): Sensor -> List of Constraint Indices to cover
        # 这是贪婪算法需要的"列"视图
        self.avi_profiles, self.uav_profiles, self.total_constraints = self._build_profiles_from_constraints()

    def _build_profiles_from_constraints(self):
        """
        将基于行的约束 (Rows) 转换为基于列的覆盖能力 (Columns/Profiles)。
        同时处理时间维度。
        """
        print("   [Heuristic] Building profiles from reduced constraints...")
        
        avi_profiles = defaultdict(set) # link_idx -> set(global_constraint_indices)
        uav_profiles = defaultdict(set) # (u_idx, period_name) -> set(global_constraint_indices)
        
        global_idx = 0
        
        # 遍历每个时段的约束集
        for period_name, constraint_list in self.constraints_by_period.items():
            for constr_set in constraint_list:
                # constr_set 里的元素格式为: ('l', link_idx) 或 ('u', uav_idx)
                # 贪婪算法的目标是覆盖这个 global_idx
                
                for sensor_type, sensor_idx in constr_set:
                    if sensor_type == 'l':
                        # AVI (Link) 是静态的，一旦选中，在所有时段都生效吗？
                        # 注意：在动态模型中，AVI 是永久部署的 (Permanent)。
                        # 如果 AVI 能解决 t=1 的某个约束，它就能贡献 Gain。
                        # 如果它也能解决 t=2 的某个约束，它也能贡献 Gain。
                        # 因此 avi_profiles[link_idx] 包含不同时段的所有相关约束索引。
                        avi_profiles[sensor_idx].add(global_idx)
                        
                    elif sensor_type == 'u':
                        # UAV 是动态的，必须指定 (u_idx, period)
                        # 这个约束是属于 period_name 的，所以只有在该时段部署该 UAV 才能覆盖此约束
                        uav_profiles[(sensor_idx, period_name)].add(global_idx)
                
                global_idx += 1
                
        return avi_profiles, uav_profiles, global_idx

    def solve(self, max_fleet_size=None):
        """
        执行迭代求解 (K = 0 to K_max)。
        """
        if max_fleet_size is None:
            max_fleet_size = self.cfg.UAV_FLEET_SIZE_LIMIT
            
        print(f"🚀 [Heuristic] Starting Iterative Fleet Expansion (Universe Size: {self.total_constraints})...")
        
        best_solution = None
        min_total_cost = float('inf')
        
        # 迭代遍历每一个可能的机队规模 K
        for k in range(max_fleet_size + 1):
            sol = self._solve_for_fixed_fleet(k)
            
            # 计算总成本 (Permanent AVI + Fleet Investment)
            current_total_cost = len(sol['avi_solution']) * self.cfg.COST_AVI + k * self.cfg.COST_UAV
            
            if current_total_cost < min_total_cost:
                min_total_cost = current_total_cost
                best_solution = sol
                best_solution['total_cost'] = current_total_cost
                best_solution['optimal_fleet_size'] = k
            
            # 剪枝：如果光是机队成本就超了，后面不用看了
            if k * self.cfg.COST_UAV > min_total_cost:
                break
                
        print(f"✅ Heuristic Found Best Solution: K={best_solution['optimal_fleet_size']}, Cost={min_total_cost:.2f}")
        return best_solution

    def _solve_for_fixed_fleet(self, k):
        """
        在固定机队规模 K 下运行 Residual Greedy。
        """
        covered_indices = set()
        selected_avis = set()
        selected_uavs = [] # List of (u_idx, period_name)
        uav_usage_per_period = defaultdict(int)
        
        # 初始化优先队列
        # Queue Item: (-score, type, id)
        avi_queue = []
        uav_queue = []
        
        # --- 1. Fill Initial Queues ---
        for l_idx, indices in self.avi_profiles.items():
            gain = len(indices)
            if gain > 0:
                score = gain / self.cfg.COST_AVI
                heapq.heappush(avi_queue, (-score, l_idx))
        
        for u_key, indices in self.uav_profiles.items():
            # u_key is (u_idx, period_name)
            gain = len(indices)
            if gain > 0:
                # UAV Cost Logic:
                # If usage < K, cost ~ 0 (Sunk cost). 
                # If usage >= K, cost = inf (Capacity limit).
                # Since we start with usage=0, if K>0 score is infinite.
                score = float('inf') if k > 0 else -1.0
                heapq.heappush(uav_queue, (-score, u_key))

        # --- 2. Greedy Loop ---
        while len(covered_indices) < self.total_constraints:
            best_cand = None # (type, id, gain)
            
            # Try UAV (High Priority if free)
            while uav_queue:
                neg_score, u_key = heapq.heappop(uav_queue)
                _, period = u_key
                
                # Capacity Check
                if uav_usage_per_period[period] >= k:
                    continue 
                
                # Lazy Eval
                gain = len(self.uav_profiles[u_key].difference(covered_indices))
                if gain == 0: continue
                
                # Found valid free UAV option
                best_cand = ('uav', u_key, gain)
                break
            
            # If no UAV option, Try AVI
            if not best_cand:
                while avi_queue:
                    neg_score, l_idx = heapq.heappop(avi_queue)
                    
                    # Lazy Eval
                    gain = len(self.avi_profiles[l_idx].difference(covered_indices))
                    if gain == 0: continue
                    
                    curr_score = gain / self.cfg.COST_AVI
                    
                    # Heap Top Check
                    if avi_queue and -avi_queue[0][0] > curr_score:
                        heapq.heappush(avi_queue, (-curr_score, l_idx))
                        continue
                        
                    best_cand = ('avi', l_idx, gain)
                    break
            
            # Select
            if not best_cand:
                break
                
            ctype, cid, gain = best_cand
            if ctype == 'uav':
                selected_uavs.append(cid)
                covered_indices.update(self.uav_profiles[cid])
                uav_usage_per_period[cid[1]] += 1
            else:
                selected_avis.add(cid)
                covered_indices.update(self.avi_profiles[cid])
                
        return {
            'fleet_size': k,
            'avi_solution': selected_avis,
            'uav_solution': selected_uavs
        }