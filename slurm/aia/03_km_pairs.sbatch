#!/bin/bash
# Exp X2 / km: validation pairs (exact Inceoglu preprocessing on level-1 4096^2 vs PSF-binned
# deconvolution of the 1024^2 synoptic images), one array task per year 2011 -> 2025, 26 dates each.
# Needs: aiapy, sunpy, drms ("pip install aiapy drms 'jax[cpu]'"), the PSFs from scripts/aia/bench_psf.py
# and an e-mail registered at JSOC:   JSOC_EMAIL=you@mit.edu sbatch slurm/aia/03_km_pairs.sbatch
# At most 4 tasks at a time so JSOC does not get too many simultaneous exports from one user.
#SBATCH --job-name=aia-km-pairs
#SBATCH --partition=mit_normal
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --array=0-14%4
#SBATCH --output=logs/%x_%A_%a.out
source slurm/trained/_env.sh
YEAR=$((2011 + ${SLURM_ARRAY_TASK_ID:-0}))
python scripts/aia/km_pairs.py --year "$YEAR" --email "${JSOC_EMAIL:?set JSOC_EMAIL}"
