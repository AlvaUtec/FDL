# ==============================================================
# Team Prisma — FDL Benchlab Solar Wind Prediction 2026
# Derived from the official template (Trillium-Technologies/benchlab-starter-kit,
# submission_pack/Dockerfile). The platform runs:  /app/run.sh <INFERENCE_TIMESTAMP>
# Build context = the root of the submitted ZIP (assembled by build_zip.py).
# ==============================================================
# ECR Public mirror of the Docker official image (avoids Docker Hub rate limits).
FROM public.ecr.aws/docker/library/python:3.11.16-slim

ENV DEBIAN_FRONTEND=noninteractive
WORKDIR /app

# ---- PLATFORM LAYER — needed for the upload helper -----------
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates curl jq \
    && rm -rf /var/lib/apt/lists/*
COPY upload.sh /app/upload.sh
# -------------------------------------------------------------

# ================= EDIT BELOW =================================
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

# CPU-only PyTorch (same version as the training env, without ~2 GB of CUDA).
RUN pip install --index-url https://download.pytorch.org/whl/cpu torch==2.14.0+cpu

# Same versions as the training environment (conda env "swp" on MIT Engaging).
COPY requirements.txt /tmp/requirements.txt
RUN pip install -r /tmp/requirements.txt

# Our package (src/swp): the live forecast uses the same code as training and backtests.
COPY swp/ /tmp/swp/
RUN pip install --no-deps /tmp/swp && rm -rf /tmp/swp

# Model bundle (weights, configs, blend weights, rules, manifest with md5): installed by fetch_bundle.py from
# bundle_src/ (the bundle zip itself, or a public URL in source.json, downloaded here). The zip md5 and every file
# are checked against the bundle's manifest.json; any mismatch fails the build. Run-time files below.
COPY bundle_src/ /tmp/bundle_src/
RUN python /tmp/bundle_src/fetch_bundle.py /tmp/bundle_src /app/bundle && rm -rf /tmp/bundle_src
COPY rules.json fallback.py /app/
ENV SWP_BUNDLE=/app/bundle SWP_KMUNET=/app/bundle/unet/unet.pt

# Fail the build early if an import or a bundle file is missing.
RUN python -c "import swp.live.forecast, swp.live.images, swp.live.models, swp.live.cme, swp.live.donki, swp.aia.unet, swp.aia.dino, sklearn, xgboost, torch, astropy.io.fits; print('imports ok: torch', torch.__version__, 'xgboost', xgboost.__version__)" \
    && test -f /app/bundle/candidate.json && test -f /app/bundle/manifest.json && test -f /app/bundle/unet/unet.pt \
    && python -c "import json; json.load(open('/app/rules.json'))" \
    && { test ! -d /app/bundle/dino || python -c "from swp.aia.dino import Embedder; Embedder(model_dir='/app/bundle/dino', device='cpu'); print('dino ok: ViT weights load from the bundle')"; }
# ================= EDIT ABOVE =================================

COPY run.sh /app/run.sh
# Official template ends with "chown -R runner /app"; we drop the recursive chown because it would
# duplicate the 1.3 GB bundle in a new layer. runner only needs to read /app (it never writes there).
RUN chmod +x /app/run.sh /app/upload.sh \
    && useradd --create-home --uid 1000 runner \
    && chown runner /app
USER runner
RUN if find /app -type f ! -readable | grep -q .; then echo "FATAL: files in /app not readable by runner"; exit 1; fi

ENTRYPOINT ["/app/run.sh"]
