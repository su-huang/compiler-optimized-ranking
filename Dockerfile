FROM python:3.11-slim
WORKDIR /app
# Required only when opting into CPU torch.compile.
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY requirements-serving.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-serving.txt
COPY src/ src/
COPY web/public/ web/public/
RUN useradd --create-home demo
USER demo
# Provision the checkpoint as a read-only runtime mount, never in the public image.
ENV MODEL_DIR=/models/ranker COMPILE_MODEL=false
EXPOSE 8000
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
