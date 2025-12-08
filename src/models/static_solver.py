import gurobipy as gp
from gurobipy import GRB
import time
from src.algorithms.constraint_reduction import ConstraintReducer

class StaticSolver:
    """
    静态模型统一求解器。
    支持三种模式：
    1. GSLM (Ground Sensor Location Model): 仅使用 AVI。
    2. ASLM (Aerial Sensor Location Model): 仅使用 UAV。
    3. AGSLM (Air-Ground Sensor Location Model): 空地协同。
    """

    def __init__(self, data, config):
        """
        初始化求解器。

        Args:
            data (dict): 预处理后的数据包，必须包含:
                         - 'sub_incidence_matrix': 路径-路段关联矩阵 (scipy.sparse)
                         - 'df_link_sub': 路段信息 DataFrame
                         - 'df_candidate_nodes_sub': UAV 候选节点 DataFrame
                         - 'L_j': UAV 覆盖关系字典 {node_id: [link_indices]}
            config (Config): 全局配置对象，包含 COST_AVI, COST_UAV, TIME_LIMIT 等。
        """
        self.data = data
        self.cfg = config
        
        # 解包常用数据
        self.inc_matrix = data['sub_incidence_matrix']
        self.df_link = data['df_link_sub']
        self.df_nodes = data['df_candidate_nodes_sub']
        self.L_j = data['L_j']
        
        # 获取基础维度
        self.num_links = len(self.df_link)
        self.candidate_ids = self.df_nodes['node_id'].tolist()
        self.num_uav_nodes = len(self.candidate_ids)
        self.num_paths = self.inc_matrix.shape[0]

    def solve(self, model_type="AGSLM", use_sieve=True):
        """
        执行求解。

        Args:
            model_type (str): 模型类型，可选 "GSLM", "ASLM", "AGSLM"。
            use_sieve (bool): 是否启用约束缩减 (Constraint Reduction)。建议始终为 True。

        Returns:
            dict: 包含求解状态、目标函数值、选中的传感器列表等信息的字典。
        """
        print(f"\n=== Solving Static Model: {model_type} (Sieve={use_sieve}) ===")
        t_start = time.time()
        
        # 1. 创建模型
        model = gp.Model(model_type)
        model.Params.OutputFlag = 1  # 开启日志以观察求解进度
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        
        # 2. 定义决策变量 & 目标函数
        z = None
        u = None
        obj = gp.LinExpr()
        
        # GSLM / AGSLM: 需要 AVI 变量 (z)
        if model_type in ["GSLM", "AGSLM"]:
            z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
            obj += z.sum() * self.cfg.COST_AVI
            
        # ASLM / AGSLM: 需要 UAV 变量 (u)
        if model_type in ["ASLM", "AGSLM"]:
            u = model.addVars(self.num_uav_nodes, vtype=GRB.BINARY, name="u")
            obj += u.sum() * self.cfg.COST_UAV
            
        model.setObjective(obj, GRB.MINIMIZE)
        
        # 3. 准备区分约束集 (使用 ConstraintReducer)
        constraint_sets = []
        if use_sieve:
            # 根据模型类型调整 Reducer 的输入，避免生成无效的区分项
            # 例如 GSLM 不需要计算 UAV 的区分能力，ASLM 不需要计算 AVI 的区分能力
            
            reducer_candidates = self.candidate_ids
            reducer_Lj = self.L_j
            
            if model_type == "GSLM":
                # GSLM 模式下，不传入 UAV 信息，Reducer 只会生成基于 Link 的区分集
                reducer_candidates = []
                reducer_Lj = {}
                
            # 初始化并运行 Reducer
            # 注意：Static 模型是全覆盖问题，logical_reduction 设为 True 以最大化加速
            reducer = ConstraintReducer(self.inc_matrix, reducer_Lj, reducer_candidates)
            constraint_sets = reducer.run(logical_reduction=True)
            
        else:
            # Fallback: 全量约束 (仅用于对比测试，生产环境极慢)
            print("⚠️ Warning: Solving without Sieve (Full Constraints). This might be extremely slow.")
            import itertools
            all_pairs = itertools.combinations(range(self.num_paths), 2)
            # 这里我们需要手动生成全量区分集，为了代码简洁，复用 Reducer 的内部方法
            # 但实际上如果不开启 Sieve，通常意味着也不开启逻辑剔除，这里仅做示意
            reducer = ConstraintReducer(self.inc_matrix, self.L_j, self.candidate_ids)
            constraint_sets = reducer._generate_distinguishing_sets(all_pairs)

        print(f"   Building MIP with {len(constraint_sets)} distinguishability constraints...")

        # 4. 添加约束
        
        # --- C1: 路径覆盖约束 (Path Coverage) ---
        # 每一条路径必须被至少一个传感器（AVI 或 UAV）覆盖
        # Coverage: sum(z[l] for l in path) + sum(u[j] if covers path) >= 1
        
        # 预计算路径的 Link Set 加速构建
        path_link_sets = [set(self.inc_matrix.getrow(r).indices) for r in range(self.num_paths)]
        
        # 预计算每个 UAV 覆盖的 Path Indices (仅当需要 UAV 时)
        uav_covered_paths = {} # uav_idx -> set(path_indices)
        if u:
            for j, uid in enumerate(self.candidate_ids):
                covered_links = set(self.L_j.get(uid, []))
                if not covered_links: continue
                # 如果路径与 UAV 视场有交集，则视为覆盖
                # 优化：倒排索引
                uav_covered_paths[j] = []
                for r in range(self.num_paths):
                    if not path_link_sets[r].isdisjoint(covered_links):
                        uav_covered_paths[j].append(r)

        for r in range(self.num_paths):
            expr = gp.LinExpr()
            
            # Ground Coverage
            if z:
                for l in path_link_sets[r]:
                    expr += z[l]
            
            # Aerial Coverage
            if u:
                # 遍历所有能覆盖路径 r 的 UAV
                # 为了构建速度，反向查找：哪些 UAV 覆盖了 r
                # (上面的 uav_covered_paths 结构有点反，这里直接遍历更直观，或者优化结构)
                for j in range(self.num_uav_nodes):
                    # 检查 UAV j 是否覆盖路径 r
                    # 这里使用了预计算的逻辑，实际为了更快可以用 uav_to_paths 映射
                     uid = self.candidate_ids[j]
                     # 简单检查：UAV 视场内的 Link 是否在路径上
                     # 注意：在大规模循环中这里可能较慢，建议生产环境使用倒排索引优化
                     if not path_link_sets[r].isdisjoint(self.L_j.get(uid, [])):
                         expr += u[j]

            model.addConstr(expr >= 1, name=f"Cov_{r}")

        # --- C2: 路径区分约束 (Path Distinguishability) ---
        # 基于 Reducer 返回的精简集合
        # 集合格式: {('l', link_idx), ('u', uav_idx), ...}
        
        for i, c_set in enumerate(constraint_sets):
            expr = gp.LinExpr()
            has_valid_term = False
            
            for tag, idx in c_set:
                if tag == 'l' and z: 
                    expr += z[idx]
                    has_valid_term = True
                elif tag == 'u' and u: 
                    expr += u[idx]
                    has_valid_term = True
            
            # 只有当约束集中包含当前模型类型可用的变量时，才添加约束
            # 如果 c_set 非空但没有有效项（例如 ASLM 遇到只有 Link 差异的 Pair），这意味着不可行
            # Gurobi 添加 expr >= 1 会导致 Infeasible，这是正确的
            model.addConstr(expr >= 1, name=f"Dist_{i}")

        # 5. 求解模型
        model.optimize()
        
        # 6. 提取结果
        return self._extract_solution(model, z, u, t_start)

    def _extract_solution(self, model, z, u, t_start):
        """
        统一提取求解结果。
        """
        duration = time.time() - t_start
        res = {
            "model_type": model.ModelName,
            "status": model.status,
            "solve_time": duration,
            "obj_val": float('inf'),
            "avi_solution": [],
            "uav_solution": [],
            "avi_count": 0,
            "uav_count": 0
        }

        if model.status == GRB.OPTIMAL:
            res["obj_val"] = model.ObjVal
            
            # 提取 AVI 结果
            if z:
                selected_links = [l for l, var in z.items() if var.X > 0.5]
                res["avi_solution"] = self.df_link.iloc[selected_links]['link_id'].tolist()
                res["avi_count"] = len(res["avi_solution"])
                
            # 提取 UAV 结果
            if u:
                selected_nodes = [j for j, var in u.items() if var.X > 0.5]
                res["uav_solution"] = self.df_nodes.iloc[selected_nodes]['node_id'].tolist()
                res["uav_count"] = len(res["uav_solution"])
        
        elif model.status == GRB.INFEASIBLE:
            print("❌ Model is Infeasible!")
            
        return res