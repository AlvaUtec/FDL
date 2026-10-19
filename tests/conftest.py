import os

# Keep BLAS/OpenMP to one thread in tests: OpenBLAS aborts on machines with more than 128 cores
# (Engaging login nodes) when a library asks it for one thread per core.
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
