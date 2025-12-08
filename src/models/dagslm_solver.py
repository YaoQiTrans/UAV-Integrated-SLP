import gurobipy as gp
from gurobipy import GRB
import time
from src.algorithms.constraint_reduction import ConstraintReducer
from src.algorithms.heuristics import IterativeFleetExpansionSolver

class DAGSLMSolver:
    """
    Model 3: Dynamic Air-Ground Sensor Location Model (D-AGSLM)
    
    目标：
        在满足所有时段全路网可观测性的前提下，最小化总投资成本。
        总成本 = (永久 AVI 数量 * Cost_AVI) + (UAV 机队规模 * Cost_UAV)
    
    核心特性：
        1. 动态调度：UAV 的部署位置随时间段变化 (u_jt)。
        2. 静态设施：AVI 传感器一旦部署，全时段可用 (z_a)。
        3. 算法加速：集成 Constraint Reduction 和 Heuristic Warm Start。
    """

    def __init__(self, data, config):
        """
        Args:
            data (dict): 包含 'subnetwork_data', 'dynamic_params' (按时段区分的 inc_matrix),
                         'L_j' (UAV 覆盖)
            config (Config): 全局配置对象
        """
        self.data = data
        self.cfg = config
        
        # 解包数据
        self.sub_data = data['subnetwork_data']
        self.inc_by_period = data['dynamic_params']['inc_matrix_by_period']
        
        # 兼容性处理：尝试从不同位置读取 L_j
        if 'L_j' in data:
            self.L_j = data['L_j']
        elif 'static_uav_params' in data:
            self.L_j = data['static_uav_params']['L_j']
        else:
            raise KeyError("Could not find 'L_j' in data bundle.")
            
        # 常用变量提取
        self.df_link = self.sub_data['df_link_sub']
        self.num_links = len(self.df_link)  # 确保此属性存在
        
        self.candidate_nodes = self.sub_data['df_candidate_nodes_sub']
        self.candidate_ids = self.candidate_nodes['node_id'].tolist()
        self.num_uav_nodes = len(self.candidate_nodes)
        
        self.periods = list(self.inc_by_period.keys())
        self.num_periods = len(self.periods)

    def solve(self, warm_start=True):
        """
        构建并求解 D-AGSLM 模型。
        
        Args:
            warm_start (bool): 是否使用启发式算法注入初始解。
                               在 Benchmark 中对比精确解时间时应设为 False。
        """
        # --- Fix 1: 计时器必须在函数最开始启动 ---
        t_start = time.time()
        
        print(f"🔨 Building Gurobi Model (TimeLimit={self.cfg.TIME_LIMIT}s)...")
        model = gp.Model("D-AGSLM")
        model.Params.OutputFlag = 1
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        
        # 1. 定义变量
        z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
        u = model.addVars(self.num_uav_nodes, self.num_periods, vtype=GRB.BINARY, name="u")
        U_max = model.addVar(vtype=GRB.INTEGER, name="U_max")
        
        # 2. 目标函数
        obj_expr = z.sum() * self.cfg.COST_AVI + U_max * self.cfg.COST_UAV
        model.setObjective(obj_expr, GRB.MINIMIZE)
        
        # 3. 约束生成
        # 我们收集约束供 Warm Start 使用
        reduced_constraints_by_period = {}
        
        print("   Generating constraints per period...")
        for t_idx, period_name in enumerate(self.periods):
            inc_matrix = self.inc_by_period[period_name]
            
            reducer = ConstraintReducer(inc_matrix, self.L_j, self.candidate_ids)
            reduced_constraints = reducer.run(logical_reduction=True)
            reduced_constraints_by_period[period_name] = reduced_constraints
            
            # C1: Fleet Size
            model.addConstr(u.sum('*', t_idx) <= U_max, name=f"Fleet_Size_{period_name}")

            # C2: Observability
            for c_idx, c_set in enumerate(reduced_constraints):
                expr = gp.LinExpr()
                for tag, idx in c_set:
                    if tag == 'l': expr += z[idx]
                    elif tag == 'u': expr += u[idx, t_idx]
                model.addConstr(expr >= 1, name=f"Obs_{period_name}_{c_idx}")

        model.update()

        # 4. Warm Start (条件执行)
        # --- Fix 2: 恢复参数控制逻辑 ---
        if warm_start:
            try:
                print("💉 Injecting Warm Start...")
                heuristic = IterativeFleetExpansionSolver(reduced_constraints_by_period, self.cfg)
                ws_sol = heuristic.solve() 
                
                if ws_sol:
                    print(f"   -> Heuristic found solution: Fleet={ws_sol['fleet_size']}, Cost={ws_sol['total_cost']:.2f}")
                    
                    # 注入解
                    U_max.Start = ws_sol['fleet_size']
                    for l_idx in ws_sol['avi_solution']:
                        z[l_idx].Start = 1.0
                    
                    uav_sol_by_period = ws_sol.get('uav_solution_by_period', {})
                    p_name_to_idx = {name: i for i, name in enumerate(self.periods)}
                    
                    for p_name, u_indices in uav_sol_by_period.items():
                        if p_name in p_name_to_idx:
                            t_idx = p_name_to_idx[p_name]
                            for u_idx in u_indices:
                                u[u_idx, t_idx].Start = 1.0
            except Exception as e:
                print(f"⚠️ Warm Start failed or skipped: {e}")
        else:
            print("🚫 Warm Start disabled (Pure MIP run).")

        # 5. 求解
        print("🚀 Starting MIP Optimization...")
        model.optimize()
        
        # --- Fix 3: 传入正确的 t_start ---
        return self._extract_solution(model, z, u, U_max, t_start)

    def _extract_solution(self, model, z, u, U_max, t_start):
        """结构化提取动态模型的解"""
        duration = time.time() - t_start
        res = {
            "model": "D-AGSLM",
            "status": model.status,
            "solve_time": duration,
            "obj_val": float('inf'),
            "fleet_size": 0,
            "avi_deployment": [],   # List of link_ids
            "uav_deployment": {},   # {period_name: [node_ids]}
            "cost_breakdown": {}
        }

        # GRB.OPTIMAL = 2, GRB.TIME_LIMIT = 9
        if model.SolCount > 0:
            res["obj_val"] = model.ObjVal
            res["fleet_size"] = round(U_max.X)
            
            # AVI (Static)
            res["avi_deployment"] = [
                self.df_link.iloc[i]['link_id'] 
                for i, var in z.items() if var.X > 0.5
            ]
            
            # UAV (Dynamic)
            for t_idx, p_name in enumerate(self.periods):
                deployed_nodes = [
                    self.candidate_ids[j]
                    for j in range(self.num_uav_nodes)
                    if u[j, t_idx].X > 0.5
                ]
                res["uav_deployment"][p_name] = deployed_nodes
            
            res["cost_breakdown"] = {
                "avi_cost": len(res["avi_deployment"]) * self.cfg.COST_AVI,
                "uav_cost": res["fleet_size"] * self.cfg.COST_UAV
            }
        
        return res