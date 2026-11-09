#!/bin/bash
# r26 (9 Nov): the r25 image Ridge + regime trained one more year (to 2024-06), checked against r25 on 2025-07
# onwards with the same loose rule (r25_check.py), then bundle candidate_v5avg_r26 + replay (used only if it passes).
# Usage: bash slurm/trained/submit_r26.sh
set -euo pipefail
BUNDLE=s8avg_r26 bash slurm/trained/submit_img.sh configs/trained_x3h_kmunet_s8_r26.yaml x3h_kmunet_s8_r25
