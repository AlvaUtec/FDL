#!/bin/bash
# DINO stage 1 (9 Nov, offline): DINOv2 ViT-S/14 embeddings of the 193/211 images (one CPU task per year),
# PCA on the training targets (2010-06 -> 2023-06), then the r25 image run + DINO features and its check
# against r25 on 2025-07 onwards (submit_img.sh). Not packaged: the live part does not exist yet.
# Before: the model in the hub cache, on the login node (compute nodes may have no internet):
#   python -c "import torch; torch.hub.load('facebookresearch/dinov2', 'dinov2_vits14')"
# Usage: bash slurm/trained/submit_dino.sh      Env: YEARS=2010-2026, PART_EMBED, CPUS (8), T_EMBED (08:00:00)
set -euo pipefail
YEARS=${YEARS:-2010-2026}
PART_EMBED=${PART_EMBED:-mit_normal}
CPUS=${CPUS:-8}
T_EMBED=${T_EMBED:-08:00:00}
EXCLUDE=${EXCLUDE-node1804}
S=slurm/trained
mkdir -p logs
X=(); [ -n "$EXCLUDE" ] && X=(--exclude="$EXCLUDE")
sb()  { sbatch --parsable --export=ALL ${X[@]+"${X[@]}"} "$@"; }
e=$(sb -p "$PART_EMBED" --array=$YEARS -c $CPUS --mem=24G -t $T_EMBED -J dino-embed -o logs/%x_%A_%a.out \
     --wrap "source $S/_env.sh && OMP_NUM_THREADS=1 python scripts/aia/dino_embed.py --year \$SLURM_ARRAY_TASK_ID --workers $((CPUS - 2)) --threads 2")
k=$(sb -p "${PART_CPU:-mit_normal}" --dependency=afterok:$e -c 4 --mem=32G -t 01:00:00 -J dino-pca -o logs/%x_%j.out \
     --wrap "source $S/_env.sh && OPENBLAS_NUM_THREADS=1 python scripts/aia/dino_pca.py --k 8")
echo "embed $e (logs/dino-embed_${e}_<year>.out) | pca $k (logs/dino-pca_$k.out)"
DEP=$k bash $S/submit_img.sh configs/trained_x3h_kmunet_dino_s8_r25.yaml x3h_kmunet_s8_r25
