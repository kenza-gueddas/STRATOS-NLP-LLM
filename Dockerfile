# STRATOS — CPU-only Streamlit dashboard image.
# Build:  docker build -t stratos .
# Run:    docker run --rm -p 8501:8501 \
#           -v "$PWD/checkpoints:/app/checkpoints:ro" -v "$PWD/data/raw:/app/data/raw:ro" stratos
# Open:   http://localhost:8501
# Model checkpoints and the Laptop-ACOS files are NOT baked into the image (licence not established):
# they are mounted read-only at run time. Experimental results (results/) are small and are copied.
FROM python:3.12-slim

ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    STRATOS_CHECKPOINT=/app/checkpoints/transformer \
    STRATOS_DATA_DIR=/app/data/raw \
    OMP_NUM_THREADS=2

WORKDIR /app
RUN useradd --create-home --uid 1000 stratos

COPY requirements.txt .
RUN pip install torch==2.15.0 --index-url ${TORCH_INDEX} \
 && pip install -r requirements.txt

COPY --chown=stratos:stratos configs/ configs/
COPY --chown=stratos:stratos models/ models/
COPY --chown=stratos:stratos src/ src/
COPY --chown=stratos:stratos data/scripts/ data/scripts/
COPY --chown=stratos:stratos results/ results/
COPY --chown=stratos:stratos .streamlit/ .streamlit/
COPY --chown=stratos:stratos app.py evaluate.py train.py ./
RUN mkdir -p checkpoints data/raw && chown -R stratos:stratos /app

USER stratos
EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=40s \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1
CMD ["streamlit", "run", "app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true", "--browser.gatherUsageStats=false"]
