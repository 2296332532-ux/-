"""一条命令依次重跑必做 1-5 的全部实验脚本并更新 reports/。"""
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ["exp1_hyperparameters.py", "exp2_socialmf.py", "exp3_llm_eval.py",
           "exp4_performance.py", "exp5_explainability_audit.py"]


def main():
    t0 = time.time()
    for name in SCRIPTS:
        print(f"\n===== {name} =====", flush=True)
        t = time.time()
        subprocess.run([sys.executable, str(ROOT / "scripts" / name)], cwd=str(ROOT), check=True)
        print(f"----- {name} done in {time.time() - t:.1f}s -----", flush=True)
    print(f"\nall experiments done in {time.time() - t0:.1f}s -> {ROOT / 'reports'}")


if __name__ == "__main__":
    main()
