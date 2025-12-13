import gurobipy as gp
from gurobipy import GRB
import numpy as np
import time
from src.algorithms.constraint_reduction import ConstraintReducer

class BDAGSLMSolver:
    def __init__(self, data, config):
        self.data = data
        self.cfg = config
        
        self.sub_data = data['subnetwork_data']
        self.inc_by_period = data['dynamic_params']['inc_matrix_by_period']
        
        if 'L_j' in data:
            self.L_j = data['L_j']
        elif 'static_uav_params' in data:
            self.L_j = data['static_uav_params']['L_j']
        else:
            raise KeyError("Could not find 'L_j' in data bundle.")
            
        self.df_link = self.sub_data['df_link_sub']
        self.num_links = len(self.df_link)
        
        self.candidate_nodes = self.sub_data['df_candidate_nodes_sub']
        self.candidate_ids = self.candidate_nodes['node_id'].tolist()
        self.num_uav_nodes = len(self.candidate_nodes)
        
        self.periods = list(self.inc_by_period.keys())
        self.num_periods = len(self.periods)
        
        self.dock_candidates = self.candidate_nodes.copy() 
        self.num_docks = len(self.dock_candidates)
        
        self.omega = self._calculate_dock_serviceability()

    def _calculate_dock_serviceability(self):
        print("Computing Dock serviceability matrix...")
        omega = {} # (dock_idx, uav_node_idx) -> 1
        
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
        print(f"Building BD-AGSLM Model (Budget={budget})...")
        model = gp.Model("BD-AGSLM")
        model.Params.OutputFlag = 1
        model.Params.TimeLimit = self.cfg.TIME_LIMIT
        # z_a
        z = model.addVars(self.num_links, vtype=GRB.BINARY, name="z")
        # y_h
        y_dock = model.addVars(self.num_docks, vtype=GRB.BINARY, name="y_dock")
        # u_jt
        u = model.addVars(self.num_uav_nodes, self.num_periods, vtype=GRB.BINARY, name="u")
        # U_max
        U_max = model.addVar(vtype=GRB.INTEGER, name="U_max")
        # y_pt
        y_path = {} 
        for t_idx, p_name in enumerate(self.periods):
            num_paths = self.inc_by_period[p_name].shape[0]
            y_path[p_name] = model.addVars(num_paths, vtype=GRB.BINARY, name=f"y_path_{p_name}")
        model.update()
        
        # Maximize Total Benefit (w_pt = 1)
        # Total Benefit = Sum(y_pt)
        obj_expr = gp.LinExpr()
        for p_name in self.periods:
            obj_expr += y_path[p_name].sum()
        
        model.setObjective(obj_expr, GRB.MAXIMIZE)
        
        # Cost = AVI + Fleet + Docks <= B
        cost_expr = (z.sum() * self.cfg.COST_AVI + 
                     U_max * self.cfg.COST_UAV + 
                     y_dock.sum() * self.cfg.COST_NEST)
        
        model.addConstr(cost_expr <= budget, name="Budget_Limit")
        
        for t_idx in range(self.num_periods):
            model.addConstr(u.sum('*', t_idx) <= U_max, name=f"Fleet_Size_t{t_idx}")
            
        # u_jt <= Sum(omega_hj * y_h)
        for j in range(self.num_uav_nodes):
            covering_docks = [h for h in range(self.num_docks) if (h, j) in self.omega]
            
            if not covering_docks:
                for t in range(self.num_periods):
                    model.addConstr(u[j, t] == 0, name=f"NoDock_j{j}_t{t}")
            else:
                dock_capacity_expr = gp.LinExpr()
                for h in covering_docks:
                    dock_capacity_expr += y_dock[h]
                
                for t in range(self.num_periods):
                    model.addConstr(u[j, t] <= dock_capacity_expr, name=f"DockService_j{j}_t{t}")

        print("Generating conditional observability constraints...")
        for t_idx, p_name in enumerate(self.periods):
            inc_matrix = self.inc_by_period[p_name]
            current_y_path = y_path[p_name]
            
            # A. Coverage >= y_p
            for r in range(inc_matrix.shape[0]):
                links = inc_matrix.getrow(r).indices
                cov_expr = gp.LinExpr()
                
                # Ground
                for l in links: cov_expr += z[l]
                # Aerial
                path_link_set = set(links)
                for j, uid in enumerate(self.candidate_ids):
                    if not path_link_set.isdisjoint(self.L_j.get(uid, [])):
                        cov_expr += u[j, t_idx]
                
                model.addConstr(cov_expr >= current_y_path[r], name=f"Cov_{p_name}_p{r}")

            # B. Separation >= y_p + y_q - 1
            self._add_pairwise_constraints_for_period(model, z, u, t_idx, inc_matrix, current_y_path)

        print(f"Starting Optimization (Budget={budget})...")
        model.optimize()
        
        return self._extract_solution(model, z, u, y_dock, U_max, y_path, time.time())

    def _add_pairwise_constraints_for_period(self, model, z, u, t_idx, inc_matrix, y_vars):
        reducer = ConstraintReducer(inc_matrix, self.L_j, self.candidate_ids)
        pairs = reducer._geometric_sieve() 
        
        print(f"Adding constraints for {len(pairs)} geometric pairs...")
        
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
                if not fov.isdisjoint(links1) or not fov.isdisjoint(links2):
                    sp1 = links1 & fov
                    sp2 = links2 & fov
                    if sp1 != sp2:
                        sep_expr += u[j, t_idx]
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

        if model.SolCount > 0:
            res["total_benefit"] = model.ObjVal
            
            obs_count = 0
            for p_name in self.periods:
                obs_count += sum(1 for v in y_path[p_name].values() if v.X > 0.5)
            res["observed_paths_count"] = obs_count
            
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