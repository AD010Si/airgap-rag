# Offline image: code, Python runtime and the llama.cpp CPU server. Models and indexes are mounted
# read-only at run time (see docker/README section in README.md), so the image stays ~1.5 GB and
# nothing is downloaded when the container runs.
FROM python:3.12-slim-bookworm

RUN apt-get update \
 && apt-get install -y --no-install-recommends libgomp1 libbrotli1 \
 && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY docker/requirements.txt docker/requirements.txt
RUN pip install --no-cache-dir torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu \
 && pip install --no-cache-dir -r docker/requirements.txt

# prebuilt llama.cpp b13304 (scripts/fetch_models.py puts it here; see .dockerignore)
COPY models/llama.cpp/llama-b13304 /opt/llama
COPY src/ src/
COPY scripts/serve.py scripts/serve.py

ENV PYTHONPATH=/app/src \
    PYTHONUNBUFFERED=1 \
    LLAMA_DIR=/opt/llama \
    HF_HOME=/hf \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    AIRGAP_MODEL=/models/Qwen3-4B-Instruct-2507-Q4_K_M.gguf \
    AIRGAP_DB=/app/data/mission_logs.db \
    AIRGAP_EMB=/app/index/emb_bge-small_hdr.npy \
    AIRGAP_LLAMA_LOG=/tmp/llama-server.log

RUN useradd --create-home --uid 1000 airgap
USER airgap
EXPOSE 8000
ENTRYPOINT ["python", "scripts/serve.py"]
CMD ["serve"]
