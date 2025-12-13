# Figure 6. Scalability of constraint reduction strategies across two dimensions.
import subprocess
import sys

def run_suite():
    modes = ['A', 'B', 'D', 'C']
    scales = ['50', '100', '200', '300', '500', '1000', '2500', 'grid_5', 'grid_10', 'grid_15', 'grid_20', 'grid_25', 'grid_30']
    
    for scale in scales:
        for mode in modes:
            cmd = [sys.executable, "experiments/01_constraint_reduction_performance/run_hcra_isolated.py", "--mode", mode, "--scale", scale]
            print(f"\n[Manager] Launching isolated process for {mode} at {scale}...")
            subprocess.run(cmd)

if __name__ == "__main__":
    run_suite()