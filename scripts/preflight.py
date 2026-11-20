"""Read-only hardware/dependency check; never downloads weights or exposes credentials."""

import importlib.metadata
import importlib.util
import json
import platform
from pathlib import Path
import shutil


def main():
    report = {"platform": platform.platform(), "python": platform.python_version(),
              "free_disk_gib": round(shutil.disk_usage(Path.cwd()).free / 2**30, 2),
              "packages": {}}
    for package in ["torch", "numpy", "opencv-python", "huggingface-hub", "pyyaml"]:
        try:
            report["packages"][package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            report["packages"][package] = None
    if importlib.util.find_spec("torch"):
        import torch
        report["cuda_available"] = torch.cuda.is_available()
        report["cuda_runtime"] = torch.version.cuda
        if report["cuda_available"]:
            gpu = torch.cuda.get_device_properties(0)
            report.update(gpu=gpu.name, vram_gib=round(gpu.total_memory / 2**30, 2),
                          bf16_supported=torch.cuda.is_bf16_supported())
    else:
        report["cuda_available"] = False
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
