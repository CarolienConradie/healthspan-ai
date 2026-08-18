# Multi-stage build for the HealthSpan AI API.
#
# Model artifacts are produced by the training pipeline and are not committed
# (see .gitignore), so they are baked into the image at build time from a
# working checkout. Build after running the pipeline:
#
#   healthspan-train && healthspan-sex-models && healthspan-evaluate \
#     && healthspan-explain && healthspan-fairness && healthspan-eda
#   docker build -t healthspan-api .
#
# .dockerignore keeps the tree ensembles out: the served models are the two
# sex-specific calibrated logistic pipelines, ~416 KB in total.

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-api.txt .
RUN pip install --upgrade pip && pip install -r requirements-api.txt


FROM python:3.12-slim AS runtime

# libgomp is required by scikit-learn's OpenMP-backed routines.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgomp1 \
    && rm -rf /var/lib/apt/lists/*

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    MPLBACKEND=Agg

COPY --from=builder /opt/venv /opt/venv

WORKDIR /app

COPY src/ ./src/
COPY app/backend/ ./app/backend/
COPY app/__init__.py ./app/
COPY configs/ ./configs/
COPY artifacts/ ./artifacts/
COPY data/processed/ ./data/processed/
COPY reports/ ./reports/

# Run as an unprivileged user.
RUN useradd --create-home --uid 10001 appuser && chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/api/health').status==200 else 1)"

CMD ["sh", "-c", "uvicorn app.backend.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
