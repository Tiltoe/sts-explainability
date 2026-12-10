# CPU-only image for the Streamlit demo.
#   docker build -t sts-explain .
#   docker run --rm -p 8501:8501 sts-explain
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/opt/hf \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# CPU build of PyTorch first (avoids pulling the multi-GB CUDA wheels), then the pinned rest.
COPY requirements.txt .
RUN TORCH_VERSION=$(grep -E '^torch==' requirements.txt | cut -d= -f3 | cut -d+ -f1) && \
    pip install "torch==${TORCH_VERSION}" --index-url https://download.pytorch.org/whl/cpu && \
    grep -vE '^(torch==|nvidia-|triton)' requirements.txt > /tmp/req.txt && \
    pip install -r /tmp/req.txt && \
    python -m spacy download en_core_web_sm

# Pre-fetch the zero-shot encoder so the container works offline.
RUN python -c "from transformers import AutoModel, AutoTokenizer; m='sentence-transformers/all-MiniLM-L6-v2'; AutoModel.from_pretrained(m); AutoTokenizer.from_pretrained(m)"

COPY configs ./configs
COPY models ./models
COPY src ./src
COPY app.py ./
# Seed-42 checkpoints of the fine-tuned models + the Ridge baseline (see .dockerignore).
COPY checkpoints ./checkpoints

RUN useradd --create-home --uid 1000 appuser && chown -R appuser /app /opt/hf
USER appuser
ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8501/_stcore/health', timeout=4).status == 200 else 1)"

CMD ["streamlit", "run", "app.py", "--server.port=8501", "--server.address=0.0.0.0"]
