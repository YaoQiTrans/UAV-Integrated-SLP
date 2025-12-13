import gurobipy as gp
from gurobipy import GRB
import time
from src.algorithms.constraint_reduction import ConstraintReducer

class StaticSolver:
    """
    1. GSLM (Ground Sensor Location Model): AVI only
    2. ASLM (Aerial Sensor Location Model): UAV only
    3. AGSLM (Air-Ground Sensor Location Model): AVI + UAV
    """
    def __init__(self, data, config):
        self.data = data
        self.cfg = config
        
        self.inc_matrix = data['sub_incidence_matrix']
        self.df_link = data['df_link_sub']
        self.df_nodes = data['df_candidate_nodes_sub']
        self.L_j = data['L_j']
        
        self.num_links = len(self.df_link)
        self.candidate_ids = self.df_nodes['node_id'].tolist()
        self.num_uav_nodes = len(self.candidate_ids)
        self.num_paths = self.inc_matrix.shape[0]

    def solve(self, model_type="AGSLM", use_sieve=True):
        print(f"\n=== Solving Static Model: {model_type} (Sieve={use_sieve}) ===")
        t_start = time.time()
        
        model = gp.Model(model_type)
        model.Params.OutputFlag = 1 
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        
        z = None
        u = None
        obj = gp.LinExpr()
        
        if model_type in ["GSLM", "AGSLM"]:
            z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
            obj += z.sum() * self.cfg.COST_AVI
            
        if model_type in ["ASLM", "AGSLM"]:
            u = model.addVars(self.num_uav_nodes, vtype=GRB.BINARY, name="u")
            obj += u.sum() * self.cfg.COST_UAV
            
        model.setObjective(obj, GRB.MINIMIZE)
        
        constraint_sets = []
        if use_sieve:
            reducer_candidates = self.candidate_ids
            reducer_Lj = self.L_j
            
            if model_type == "GSLM":
                reducer_candidates = []
                reducer_Lj = {}

            reducer = ConstraintReducer(self.inc_matrix, reducer_Lj, reducer_candidates)
            constraint_sets = reducer.run(logical_reduction=True)
            
        else:
            print("Warning: Solving without Sieve (Full Constraints). This might be extremely slow.")
            import itertools
            all_pairs = itertools.combinations(range(self.num_paths), 2)
            reducer = ConstraintReducer(self.inc_matrix, self.L_j, self.candidate_ids)
            constraint_sets = reducer._generate_distinguishing_sets(all_pairs)

        print(f"Building MIP with {len(constraint_sets)} distinguishability constraints...")

        # Coverage: sum(z[l] for l in path) + sum(u[j] if covers path) >= 1
        path_link_sets = [set(self.inc_matrix.getrow(r).indices) for r in range(self.num_paths)]
        uav_covered_paths = {} # uav_idx -> set(path_indices)
        if u:
            for j, uid in enumerate(self.candidate_ids):
                covered_links = set(self.L_j.get(uid, []))
                if not covered_links: continue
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
                for j in range(self.num_uav_nodes):
                     uid = self.candidate_ids[j]
                     if not path_link_sets[r].isdisjoint(self.L_j.get(uid, [])):
                         expr += u[j]

            model.addConstr(expr >= 1, name=f"Cov_{r}")

        # Path Distinguishability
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
            model.addConstr(expr >= 1, name=f"Dist_{i}")

        model.optimize()
        return self._extract_solution(model, z, u, t_start)

    def _extract_solution(self, model, z, u, t_start):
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
            
            if z:
                selected_links = [l for l, var in z.items() if var.X > 0.5]
                res["avi_solution"] = self.df_link.iloc[selected_links]['link_id'].tolist()
                res["avi_count"] = len(res["avi_solution"])
                
            if u:
                selected_nodes = [j for j, var in u.items() if var.X > 0.5]
                res["uav_solution"] = self.df_nodes.iloc[selected_nodes]['node_id'].tolist()
                res["uav_count"] = len(res["uav_solution"])
        
        elif model.status == GRB.INFEASIBLE:
            print("Model is Infeasible!")
            
        return res