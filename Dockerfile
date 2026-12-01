FROM rust:1.85.1-slim AS web-build
WORKDIR /build
RUN rustup target add wasm32-unknown-unknown
COPY web/request-layout/ ./
RUN cargo test --locked && cargo build --locked --release --target wasm32-unknown-unknown

FROM python:3.11-slim
WORKDIR /app
# Required only when opting into CPU torch.compile.
RUN apt-get update && apt-get install -y --no-install-recommends g++ && rm -rf /var/lib/apt/lists/*
COPY requirements-serving.txt .
RUN pip install --no-cache-dir --extra-index-url https://download.pytorch.org/whl/cpu -r requirements-serving.txt
COPY src/ src/
COPY web/public/ web/public/
COPY --from=web-build /build/target/wasm32-unknown-unknown/release/request_layout.wasm web/public/wasm/request_layout.wasm
RUN useradd --create-home demo
USER demo
# Mount an approved local HF checkpoint here; no weights embedded in the image.
ENV MODEL_DIR=/models/ranker COMPILE_MODEL=false
EXPOSE 8000
CMD ["uvicorn", "src.serving.app:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1"]
