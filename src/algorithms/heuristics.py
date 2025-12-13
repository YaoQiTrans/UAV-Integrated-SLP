# src/algorithms/heuristics.py
import heapq
import time
from collections import defaultdict

class IterativeFleetExpansionSolver:
    """
    Iterative Fleet Expansion with Residual Greedy Heuristic。
    """
    
    def __init__(self, constraints_by_period, config):
        """
        constraints_by_period (dict): {period_name: list_of_constraint_sets}
        """
        self.cfg = config
        self.constraints_by_period = constraints_by_period
        
        # Sensor -> List of Constraint Indices to cover
        self.avi_profiles, self.uav_profiles, self.total_constraints = self._build_profiles_from_constraints()

    def _build_profiles_from_constraints(self):
        print("[Heuristic] Building profiles from reduced constraints...")
        avi_profiles = defaultdict(set) # link_idx -> set(global_constraint_indices)
        uav_profiles = defaultdict(set) # (u_idx, period_name) -> set(global_constraint_indices)
        global_idx = 0
        for period_name, constraint_list in self.constraints_by_period.items():
            for constr_set in constraint_list:
                for sensor_type, sensor_idx in constr_set:
                    if sensor_type == 'l':
                        avi_profiles[sensor_idx].add(global_idx)
                        
                    elif sensor_type == 'u':
                        uav_profiles[(sensor_idx, period_name)].add(global_idx)
                global_idx += 1
        return avi_profiles, uav_profiles, global_idx

    def solve(self, max_fleet_size=None):
        # K = 0 to K_max
        if max_fleet_size is None:
            max_fleet_size = self.cfg.UAV_FLEET_SIZE_LIMIT
        print(f"[Heuristic] Starting Iterative Fleet Expansion (Universe Size: {self.total_constraints})...")
        
        best_solution = None
        min_total_cost = float('inf')

        for k in range(max_fleet_size + 1):
            sol = self._solve_for_fixed_fleet(k)
            
            # Total cost = Permanent AVI + Fleet Investment
            current_total_cost = len(sol['avi_solution']) * self.cfg.COST_AVI + k * self.cfg.COST_UAV
            
            if current_total_cost < min_total_cost:
                min_total_cost = current_total_cost
                best_solution = sol
                best_solution['total_cost'] = current_total_cost
                best_solution['optimal_fleet_size'] = k
            
            if k * self.cfg.COST_UAV > min_total_cost:
                break
                
        print(f"Heuristic Found Best Solution: K={best_solution['optimal_fleet_size']}, Cost={min_total_cost:.2f}")
        return best_solution

    def _solve_for_fixed_fleet(self, k):
        # Residual Greedy under fixed fleet
        covered_indices = set()
        selected_avis = set()
        selected_uavs = [] # List of (u_idx, period_name)
        uav_usage_per_period = defaultdict(int)
        
        # Queue Item: (-score, type, id)
        avi_queue = []
        uav_queue = []
        
        # Fill Initial Queues
        for l_idx, indices in self.avi_profiles.items():
            gain = len(indices)
            if gain > 0:
                score = gain / self.cfg.COST_AVI
                heapq.heappush(avi_queue, (-score, l_idx))
        
        for u_key, indices in self.uav_profiles.items():
            # u_key is (u_idx, period_name)
            gain = len(indices)
            if gain > 0:
                # If usage < K, cost ~ 0 (Sunk cost). 
                # If usage >= K, cost = inf (Capacity limit).
                score = float('inf') if k > 0 else -1.0
                heapq.heappush(uav_queue, (-score, u_key))

        # Greedy Loop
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