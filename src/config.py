# src/config.py
import os

class Config:
    def __init__(self):
        # ==========================================
        # 1. 路径配置 (Path Configuration)
        # ==========================================
        # 自动获取当前项目的根目录 (假设 src/config.py 在项目根目录的 src 下)
        self.BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        
        # 数据存放目录
        self.DATA_DIR = os.path.join(self.BASE_DIR, "data")
        
        # 结果输出目录 (自动创建)
        self.OUTPUT_DIR = os.path.join(self.BASE_DIR, "output")
        self.PREPROCESSED_DIR = os.path.join(self.OUTPUT_DIR, "preprocessed")
        self.RESULTS_DIR = os.path.join(self.OUTPUT_DIR, "results")
        
        # 确保目录存在
        os.makedirs(self.PREPROCESSED_DIR, exist_ok=True)
        os.makedirs(self.RESULTS_DIR, exist_ok=True)

        # 基础网络文件
        self.LINK_FILE = os.path.join(self.DATA_DIR, "pneuma_link.csv")
        self.NODE_FILE = os.path.join(self.DATA_DIR, "pneuma_node.csv")
        
        # 轨迹数据文件夹 (对应不同时段)
        self.TRAJ_DIRS = {
            'period_1': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0800_0830'),
            'period_2':     os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0830_0900'),
            'period_3': os.path.join(self.DATA_DIR, 'trajectory', '20181029_dX_0900_0930'),
        }

        # ==========================================
        # 2. 数据处理参数 (Data Processing)
        # ==========================================
        self.NUM_TOP_PATHS = 200     # 每个时段提取的Top路径数
        self.MIN_PATH_LENGTH = 2     # 路径最小长度

        # ==========================================
        # 3. 无人机与设施参数 (UAV & Infrastructure)
        # ==========================================
        self.UAV_FOV = (300.0, 300.0) # Width, Height (meters)
        self.NEST_SERVICE_RADIUS = 500.0 # 机巢服务半径
        self.UAV_FLEET_SIZE_LIMIT = 20   # 最大机队规模限制

        # ==========================================
        # 4. 成本参数 (Economic Parameters)
        # ==========================================
        # 基础成本单位 (AVI = 1.0)
        self.COST_AVI = 1.0
        
        # 默认使用静态模型的比率 (Ratio = 7),
        # 我们可以在运行时通过 helper method 修改它
        self.COST_UAV = 7.0   
        
        self.COST_NEST = 10.0 # 机巢成本 (仅用于 BD-AGSLM)

        # ==========================================
        # 5. 求解器参数 (Solver Settings)
        # ==========================================
        self.TIME_LIMIT = 3600  # Gurobi Time Limit (seconds)
        self.MIP_GAP = 0.0001   # Optimality Gap (optional)

    def set_static_mode_params(self):
        """
        切换到静态模型的参数配置 (AGSLM, D-AGSLM)
        参考原 model_static/config.py
        """
        self.COST_UAV = 7.0
        print(f"🔧 Config set to STATIC mode. UAV Cost: {self.COST_UAV}")

    def set_dynamic_mode_params(self):
        """
        切换到预算模型的参数配置 (仅用于 BD-AGSLM)
        参考原 model_dynamic/config_model4.py
        """
        self.COST_UAV = 5.0
        print(f"🔧 Config set to DYNAMIC mode. UAV Cost: {self.COST_UAV}")

# 创建一个默认实例，方便简单脚本直接导入
# from src.config import config
config = Config()