"""在 nrc-pre 目录执行 python lab.py 阶段编号 [选项]。"""

import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STAGES = [
    "00-start/first_pixel.py",
    "01-micrograd/scalar.py",
    "02-regression-numpy/numpy_fit.py",
    "03-pytorch-fit/torch_fit.py",
    "04-encodings/compare.py",
    "05-noisy-online/noisy.py",
    "06-tracer/roomtrace.py",
    "07-offline-cache/offline.py",
    "08-nrc-online/online.py",
    "09-nrc-realtime/benchmark.py",
    "10-production/compare_runs.py",
]


def setup():
    # 保留学习顺序与目录名，跨阶段可直接导入先前的实现。
    for stage in STAGES:
        sys.path.insert(0, str((ROOT / stage).parent))
    sys.path.insert(0, str(ROOT / "sources" / "micrograd"))


if __name__ == "__main__":
    if len(sys.argv) < 2 or not sys.argv[1].isdigit() or int(sys.argv[1]) >= len(STAGES):
        print(__doc__)
        for i, name in enumerate(STAGES):
            print(f"{i:2}  {name}")
        sys.exit(0 if sys.argv[1:] in ([], ["--help"], ["-h"]) else 2)
    setup()
    script = ROOT / STAGES[int(sys.argv.pop(1))]
    sys.argv[0] = str(script)
    runpy.run_path(str(script), run_name="__main__")
