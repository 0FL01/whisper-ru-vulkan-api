# syntax=docker/dockerfile:1
FROM debian:13-slim AS base
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libsndfile1 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
WORKDIR /app

FROM base AS common
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchaudio==2.10.0
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install onnxruntime==1.32.0 hydra-core==1.3.* omegaconf==2.3.* \
        onnx==1.19.* numpy==2.* sentencepiece soundfile tqdm \
    && pip install --no-deps https://github.com/salute-developers/GigaAM/archive/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d.tar.gz

FROM common AS model-prep
RUN --mount=type=cache,target=/root/.cache/pip pip install transformers==4.57.6 safetensors onnx-ir==1.2.0
COPY prepare_model.py /app/
COPY native/prepare.py /app/prepare_native.py
COPY scripts/prepare-model /usr/local/bin/
CMD ["prepare-model"]

FROM rust:1.97.1-trixie AS native-build
WORKDIR /build
COPY native/Cargo.toml native/Cargo.lock ./
COPY native/src ./src
RUN cargo build --locked --release

FROM debian:13-slim AS runtime
ENV PATH=/opt/venv/bin:$PATH PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libstdc++6 python3-venv \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
WORKDIR /app
COPY requirements-server.txt .
RUN --mount=type=cache,target=/root/.cache/pip pip install -r requirements-server.txt
COPY --from=common /opt/venv/lib/python3.13/site-packages/onnxruntime/capi/libonnxruntime.so.1.32.0 /opt/ort/
COPY --from=common /opt/venv/lib/python3.13/site-packages/onnxruntime/LICENSE /opt/ort/LICENSE
COPY --from=common /opt/venv/lib/python3.13/site-packages/onnxruntime/ThirdPartyNotices.txt /opt/ort/
COPY LICENSE native/LICENSE-gigastt /usr/share/doc/asr-once/
COPY --from=native-build /build/target/release/asr-once /usr/local/bin/
COPY server.py audio_input.py vocabulary.py vocabulary.json /app/
CMD ["python", "/app/server.py"]
