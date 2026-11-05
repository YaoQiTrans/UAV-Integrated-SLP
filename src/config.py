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
        
        # trajectory data
        self.TRAJ_DIRS = {
            'period_1': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0800_0830'),
            'period_2': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0830_0900'),
            'period_3': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0900_0930'),
        }

        # 2. Data Processing
        self.NUM_TOP_PATHS = 1000 
        self.MIN_PATH_LENGTH = 2     
        self.DOCK_CANDIDATE_RATIO = 0.15

        # 3. Params for UAV & Infrastructure
        self.UAV_FOV = (300.0, 300.0) 
        self.DOCK_SERVICE_RADIUS = 500.0 
        self.UAV_FLEET_SIZE_LIMIT = 20   

        # 4. Economic Parameters
        self.COST_AVI = 1.0
        # Three-year reference scenario documented in the TRC R1 cost appendix.
        self.COST_UAV = 3.5
        self.COST_DOCK = 1.3

        # 5. Solver Settings
        self.TIME_LIMIT = 3600  
        self.MIP_GAP = 0.0001   

    def set_static_mode_params(self):
        self.COST_UAV = 3.5
        print(f"Config set to STATIC mode. UAV Cost: {self.COST_UAV}")

    def set_dynamic_mode_params(self):
        self.COST_UAV = 3.5
        print(f"Config set to MP-AGSLM mode. UAV Cost: {self.COST_UAV}, Dock Cost: {self.COST_DOCK}")

config = Config()
