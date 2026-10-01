#!/bin/bash
# Run on an Engaging LOGIN node (compute nodes may not have internet). Takes ~10-30 min.
set -euo pipefail
ROOT=${SURYA_ROOT_PARENT:-$HOME/orcd/pool/fdl/external}
mkdir -p "$ROOT"; cd "$ROOT"
[ -d Surya ] || git clone https://github.com/NASA-IMPACT/Surya.git
cd Surya
export UV_CACHE_DIR="$ROOT/.uvcache"
if ! command -v uv >/dev/null; then python -m pip install --user uv; export PATH="$HOME/.local/bin:$PATH"; fi
uv sync                                   # creates .venv with torch cu126
source .venv/bin/activate
export HF_HUB_ENABLE_HF_TRANSFER=1
# foundation model + 5 validation files used by tests/test_surya.py
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("nasa-ibm-ai4science/Surya-1.0", local_dir="data/Surya-1.0",
                  allow_patterns=["config.yaml", "scalers.yaml", "surya.366m.v1.pt"])
snapshot_download("nasa-ibm-ai4science/Surya-1.0_validation_data", repo_type="dataset",
                  local_dir="data/Surya-1.0_validation_data", allow_patterns="20140107_1[5-9]??.nc")
PY
# solar-wind task: benchmark CSVs, fine-tuned weights, scalers, index CSVs, sample inference data
cd downstream_examples/solar_wind_forcasting
mkdir -p assets
bash download_data.sh
echo "---- sizes"; du -sh "$ROOT/Surya/data" assets
echo "OK: Surya ready in $ROOT/Surya"
