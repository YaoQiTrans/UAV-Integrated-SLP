import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
from src.algorithms.constraint_reduction import ConstraintReducer

class BDAGSLMSolver:
    """
    Model 4: Budget-Constrained Dynamic Air-Ground Sensor Location Model (BD-AGSLM)
    
    目标：
        在给定的总预算 B (Budget) 限制下，最大化被观测到的路径总价值（或数量）。
        Max Sum(w_pt * y_pt)
    
    核心特性：
        1. 预算约束：Cost_AVI + Cost_UAV + Cost_Dock <= B
        2. 机巢选址：引入 UAV Dock 建设决策 (y_h)，限制 UAV 的活动范围。
        3. 条件观测：覆盖和区分约束是 "Lazy" 的，仅当 y_pt=1 时生效。
        4. 约束处理：由于右端项 (y_p + y_q - 1) 是变量，不能使用 Logical Sieve，
           只能使用 Geometric Sieve 筛选相关对，然后添加 Pairwise 约束。
    """

    def __init__(self, data, config):
        """
        Args:
            data (dict): 统一预处理数据包
            config (Config): 全局配置对象
        """
        self.data = data
        self.cfg = config
        
        # 1. 解包基础数据
        self.sub_data = data['subnetwork_data']
        self.inc_by_period = data['dynamic_params']['inc_matrix_by_period']
        
        # 2. 修复数据加载 (兼容性处理)
        # 优先从顶层读取 L_j (新标准)，若无则尝试旧结构
        if 'L_j' in data:
            self.L_j = data['L_j']
        elif 'static_uav_params' in data:
            self.L_j = data['static_uav_params']['L_j']
        else:
            raise KeyError("Could not find 'L_j' in data bundle.")
            
        # 3. 初始化网络参数
        self.df_link = self.sub_data['df_link_sub']
        self.num_links = len(self.df_link) # 确保 num_links 存在
        
        self.candidate_nodes = self.sub_data['df_candidate_nodes_sub']
        self.candidate_ids = self.candidate_nodes['node_id'].tolist()
        self.num_uav_nodes = len(self.candidate_nodes)
        
        self.periods = list(self.inc_by_period.keys())
        self.num_periods = len(self.periods)
        
        # 4. 机巢 (Dock) 候选集准备
        # 默认假设所有 UAV 候选点都有潜力建机巢
        self.dock_candidates = self.candidate_nodes.copy() 
        self.num_docks = len(self.dock_candidates)
        
        # 预计算机巢服务矩阵 omega_hj
        self.omega = self._calculate_dock_serviceability()

    def _calculate_dock_serviceability(self):
        """
        计算参数 omega[h, j]: 机巢 h 是否能覆盖 UAV 节点 j。
        基于欧几里得距离 <= NEST_SERVICE_RADIUS
        """
        print("   Computing Dock serviceability matrix...")
        omega = {} # (dock_idx, uav_node_idx) -> 1
        
        # 获取坐标
        coords = self.candidate_nodes[['x_coord', 'y_coord']].values
        radius_sq = self.cfg.NEST_SERVICE_RADIUS ** 2
        
        for h_idx in range(self.num_docks):
            h_coord = coords[h_idx]
            for j_idx in range(self.num_uav_nodes):
                j_coord = coords[j_idx]
                dist_sq = np.sum((h_coord - j_coord) ** 2)
                if dist_sq <= radius_sq:
                    omega[(h_idx, j_idx)] = 1
                    
        return omega

    def solve(self, budget):
        """
        构建并求解 BD-AGSLM 模型。
        Args:
            budget (float): 总预算限制
        """
        print(f"🔨 Building BD-AGSLM Model (Budget={budget})...")
        model = gp.Model("BD-AGSLM")
        model.Params.OutputFlag = 1
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        
        # --- 1. 定义变量 ---
        
        # z_a: AVI 部署 (静态)
        z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
        
        # y_h: 机巢建设 (静态)
        y_dock = model.addVars(self.num_docks, vtype=GRB.BINARY, name="y_dock")
        
        # u_jt: UAV 部署 (动态)
        u = model.addVars(self.num_uav_nodes, self.num_periods, vtype=GRB.BINARY, name="u")
        
        # U_max: 机队规模
        U_max = model.addVar(vtype=GRB.INTEGER, name="U_max")
        
        # y_pt: 路径观测状态 (动态, 只有被观测才有收益)
        # 这是一个巨大的变量组，我们需要按时段存储
        y_path = {} 
        for t_idx, p_name in enumerate(self.periods):
            num_paths = self.inc_by_period[p_name].shape[0]
            y_path[p_name] = model.addVars(num_paths, vtype=GRB.BINARY, name=f"y_path_{p_name}")

        model.update()
        
        # --- 2. 目标函数 ---
        # Maximize Total Benefit (假设每条路径权重 w_pt = 1)
        # Total Benefit = Sum(y_pt)
        obj_expr = gp.LinExpr()
        for p_name in self.periods:
            obj_expr += y_path[p_name].sum()
        
        model.setObjective(obj_expr, GRB.MAXIMIZE)
        
        # --- 3. 约束条件 ---
        
        # (1) 预算约束 (Unified Budget)
        # Cost = AVI + Fleet + Docks <= B
        # 注意：这里使用 cfg 中的参数
        cost_expr = (z.sum() * self.cfg.COST_AVI + 
                     U_max * self.cfg.COST_UAV + 
                     y_dock.sum() * self.cfg.COST_NEST)
        
        model.addConstr(cost_expr <= budget, name="Budget_Limit")
        
        # (2) 机队规模约束 (按时段)
        for t_idx in range(self.num_periods):
            model.addConstr(u.sum('*', t_idx) <= U_max, name=f"Fleet_Size_t{t_idx}")
            
        # (3) 机巢服务约束 (Dock Serviceability)
        # 如果在 j 处部署 UAV，则必须有至少一个能覆盖 j 的机巢 h 被建设
        # u_jt <= Sum(omega_hj * y_h)
        for j in range(self.num_uav_nodes):
            # 找出能覆盖 j 的所有机巢 h
            covering_docks = [h for h in range(self.num_docks) if (h, j) in self.omega]
            
            if not covering_docks:
                # 如果没有任何机巢能覆盖该点，则该点不可部署 UAV
                for t in range(self.num_periods):
                    model.addConstr(u[j, t] == 0, name=f"NoDock_j{j}_t{t}")
            else:
                dock_capacity_expr = gp.LinExpr()
                for h in covering_docks:
                    dock_capacity_expr += y_dock[h]
                
                for t in range(self.num_periods):
                    model.addConstr(u[j, t] <= dock_capacity_expr, name=f"DockService_j{j}_t{t}")

        # (4) 可观测性约束 (Conditional Coverage & Distinguishability)
        print("   Generating conditional observability constraints...")
        
        for t_idx, p_name in enumerate(self.periods):
            inc_matrix = self.inc_by_period[p_name]
            current_y_path = y_path[p_name]
            
            # A. 覆盖约束: Coverage >= y_p
            # 如果决定观测路径 p (y_p=1)，则必须覆盖它
            for r in range(inc_matrix.shape[0]):
                links = inc_matrix.getrow(r).indices
                cov_expr = gp.LinExpr()
                
                # Ground
                for l in links: cov_expr += z[l]
                # Aerial (Simplified Check)
                path_link_set = set(links)
                for j, uid in enumerate(self.candidate_ids):
                    if not path_link_set.isdisjoint(self.L_j.get(uid, [])):
                        cov_expr += u[j, t_idx]
                
                model.addConstr(cov_expr >= current_y_path[r], name=f"Cov_{p_name}_p{r}")

            # B. 区分约束: Separation >= y_p + y_q - 1
            # 这里我们显式调用 Pairwise 生成逻辑
            self._add_pairwise_constraints_for_period(model, z, u, t_idx, inc_matrix, current_y_path)

        # 5. 求解
        print(f"🚀 Starting Optimization (Budget={budget})...")
        model.optimize()
        
        return self._extract_solution(model, z, u, y_dock, U_max, y_path, time.time())

    def _add_pairwise_constraints_for_period(self, model, z, u, t_idx, inc_matrix, y_vars):
        """
        为指定时段添加条件区分约束。
        Separation >= y_p + y_q - 1
        只针对几何相关的 Pair (Geometric Sieve)。
        """
        # 使用 Reducer 仅进行几何筛选，获取 Pair
        reducer = ConstraintReducer(inc_matrix, self.L_j, self.candidate_ids)
        pairs = reducer._geometric_sieve() 
        
        print(f"   -> Adding constraints for {len(pairs)} geometric pairs...")
        
        for (p, q) in pairs:
            sep_expr = gp.LinExpr()
            
            # Ground Difference
            links1 = set(inc_matrix.getrow(p).indices)
            links2 = set(inc_matrix.getrow(q).indices)
            for l in links1.symmetric_difference(links2):
                sep_expr += z[l]
            
            # Aerial Difference
            for j, uid in enumerate(self.candidate_ids):
                fov = set(self.L_j.get(uid, []))
                # 只有当 UAV 覆盖范围与任一路径有交集时才需检查 (优化)
                if not fov.isdisjoint(links1) or not fov.isdisjoint(links2):
                    sp1 = links1 & fov
                    sp2 = links2 & fov
                    if sp1 != sp2:
                        sep_expr += u[j, t_idx]
            
            # 添加条件约束 (Big-M form for binary variables)
            # 如果 y[p]=1 且 y[q]=1，则 sep_expr >= 1
            model.addConstr(sep_expr >= y_vars[p] + y_vars[q] - 1)

    def _extract_solution(self, model, z, u, y_dock, U_max, y_path, t_start):
        duration = time.time() - t_start
        res = {
            "model": "BD-AGSLM",
            "status": model.status,
            "solve_time": duration,
            "total_benefit": 0,
            "budget_used": 0,
            "observed_paths_count": 0,
            "cost_breakdown": {}
        }

        # 只要有可行解 (SolCount > 0) 就提取，哪怕没证明最优
        if model.SolCount > 0:
            res["total_benefit"] = model.ObjVal
            
            # 统计观测数量
            obs_count = 0
            for p_name in self.periods:
                obs_count += sum(1 for v in y_path[p_name].values() if v.X > 0.5)
            res["observed_paths_count"] = obs_count
            
            # 计算实际花费
            avi_count = sum(1 for v in z.values() if v.X > 0.5)
            fleet_size = round(U_max.X)
            dock_count = sum(1 for v in y_dock.values() if v.X > 0.5)
            
            cost = (avi_count * self.cfg.COST_AVI + 
                    fleet_size * self.cfg.COST_UAV + 
                    dock_count * self.cfg.COST_NEST)
            
            res["budget_used"] = cost
            res["cost_breakdown"] = {
                "avi_count": avi_count,
                "fleet_size": fleet_size,
                "dock_count": dock_count,
                "total_cost": cost
            }
        
        return res