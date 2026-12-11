"""Step 5: record the hardware and software environment (Table 4)."""
import json
import os
import platform
import subprocess
import sys
from importlib.metadata import version

from common import TABLES

PACKAGES = ["pandas", "numpy", "scikit-learn", "xgboost", "optuna", "shap", "lime",
            "matplotlib", "statsmodels", "scipy"]


def _ps(cmd: str) -> str:
    try:
        return subprocess.run(["powershell", "-NoProfile", "-Command", cmd],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except Exception:
        return ""


def main():
    env = {
        "os": f"{platform.system()} {platform.release()} (build {platform.version()})",
        "machine": platform.machine(),
        "python": sys.version.split()[0],
        "logical_cpus": os.cpu_count(),
    }
    if platform.system() == "Windows":
        env["os_caption"] = _ps("(Get-CimInstance Win32_OperatingSystem).Caption")
        env["cpu"] = _ps("(Get-CimInstance Win32_Processor | Select-Object -First 1).Name")
        env["physical_cores"] = _ps("(Get-CimInstance Win32_Processor | Measure-Object NumberOfCores -Sum).Sum")
        ram = _ps("(Get-CimInstance Win32_ComputerSystem).TotalPhysicalMemory")
        env["ram_gb"] = round(int(ram) / 1024**3, 1) if ram.isdigit() else None
        env["gpu"] = _ps("(Get-CimInstance Win32_VideoController | ForEach-Object Name) -join '; '")
    else:
        env["cpu"] = platform.processor()
    env["gpu_used_by_analysis"] = "no (all models run on CPU)"
    env["packages"] = {p: version(p) for p in PACKAGES}
    with open(TABLES / "environment.json", "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)
    print(json.dumps(env, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
