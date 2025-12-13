# src/config.py
import os

class Config:
    def __init__(self):
        # 1. Path Configuration
        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        self.DATA_DIR = os.path.join(self.BASE_DIR, "data")
        self.OUTPUT_DIR = os.path.join(self.BASE_DIR, "output")
        self.PREPROCESSED_DIR = os.path.join(self.OUTPUT_DIR, "preprocessed")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        os.makedirs(self.PREPROCESSED_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR, exist_ok=True)

        self.LINK_FILE = os.path.join(self.DATA_DIR, "pneuma_link.csv")
        self.NODE_FILE = os.path.join(self.DATA_DIR, "pneuma_node.csv")
        
        # trajectory data. Remember to unzip the trajectory.rar file
        self.TRAJ_DIRS = {
            'period_1': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0800_0830'),
            'period_2':     os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0830_0900'),
            'period_3': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0900_0930'),
        }

        # 2. Data Processing
        self.NUM_TOP_PATHS = 200     # Top K path for each period
        self.MIN_PATH_LENGTH = 2     # minimal path length

        # 3. Params for UAV & Infrastructure
        self.UAV_FOV = (300.0, 300.0) # Width, Height (meters)
        self.NEST_SERVICE_RADIUS = 500.0 # dock service radius
        self.UAV_FLEET_SIZE_LIMIT = 20   # maximum uav fleet size

        # 4. Economic Parameters
        self.COST_AVI = 1.0
        self.COST_UAV = 7.0   
        self.COST_NEST = 10.0 # dock cost (only in BD-AGSLM)

        # 5. Solver Settings
        self.TIME_LIMIT = 3600  # Gurobi Time Limit (seconds)
        self.MIP_GAP = 0.0001   # Optimality Gap (optional)

    def set_static_mode_params(self):
        self.COST_UAV = 7.0
        print(f"Config set to STATIC mode. UAV Cost: {self.COST_UAV}")

    def set_dynamic_mode_params(self):
        self.COST_UAV = 5.0 # for BD-AGSLM with dock cost
        print(f"Config set to DYNAMIC mode. UAV Cost: {self.COST_UAV}")

# from src.config import config
config = Config()