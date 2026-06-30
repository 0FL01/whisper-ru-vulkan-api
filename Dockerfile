FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive

# ---------------------------------------------------------------------------
# System packages
# ---------------------------------------------------------------------------
RUN apt-get update && apt-get install -y --no-install-recommends \
        git cmake ninja-build build-essential pkg-config ca-certificates \
        python3 python3-pip python3-venv \
        ffmpeg \
        libavcodec-dev libavformat-dev libavutil-dev \
        vulkan-tools mesa-vulkan-drivers libvulkan-dev glslc \
        spirv-headers glslang-tools \
        libglvnd0 libegl1 libgl1 libglx0 libdrm2 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------------------------
# Python: CPU-only PyTorch + Hugging Face stack (for model conversion only)
# ---------------------------------------------------------------------------
RUN pip3 install --no-cache-dir --break-system-packages \
        torch --index-url https://download.pytorch.org/whl/cpu \
    && pip3 install --no-cache-dir --break-system-packages \
        transformers safetensors huggingface_hub \
        numpy tokenizers sentencepiece

# ---------------------------------------------------------------------------
# Python: FastAPI proxy deps (served by uvicorn at runtime)
# ---------------------------------------------------------------------------
COPY requirements-server.txt /tmp/requirements-server.txt
RUN pip3 install --no-cache-dir --break-system-packages \
        -r /tmp/requirements-server.txt

# ---------------------------------------------------------------------------
# whisper.cpp (Vulkan + FFmpeg)
# ---------------------------------------------------------------------------
RUN git clone --depth 1 https://github.com/ggml-org/whisper.cpp.git /opt/whisper.cpp \
    && git clone --depth 1 https://github.com/openai/whisper.git   /opt/openai-whisper

RUN cmake -S /opt/whisper.cpp -B /opt/whisper.cpp/build -G Ninja \
        -DGGML_VULKAN=1 \
        -DWHISPER_COMMON_FFMPEG=yes \
        -DCMAKE_BUILD_TYPE=Release \
    && cmake --build /opt/whisper.cpp/build -j "$(nproc)"

RUN ln -s /opt/whisper.cpp/build/bin/whisper-cli     /usr/local/bin/whisper-cli \
    && ln -s /opt/whisper.cpp/build/bin/whisper-server /usr/local/bin/whisper-server \
    && ln -s /opt/whisper.cpp/build/bin/whisper-quantize /usr/local/bin/whisper-quantize

# ---------------------------------------------------------------------------
# Silero VAD model (for server-side voice activity detection)
# ---------------------------------------------------------------------------
RUN cp /opt/whisper.cpp/models/for-tests-silero-v6.2.0-ggml.bin \
      /usr/local/share/whisper-vad-silero-v6.2.0.bin

# ---------------------------------------------------------------------------
# Entry-point scripts
# ---------------------------------------------------------------------------
COPY scripts/check-vulkan   /usr/local/bin/check-vulkan
COPY scripts/prepare-model  /usr/local/bin/prepare-model
COPY scripts/transcribe     /usr/local/bin/transcribe
COPY scripts/start-api      /usr/local/bin/start-api
COPY scripts/measure-rtf    /usr/local/bin/measure-rtf
RUN chmod +x /usr/local/bin/check-vulkan \
             /usr/local/bin/prepare-model \
             /usr/local/bin/transcribe \
             /usr/local/bin/start-api \
             /usr/local/bin/measure-rtf

# ---------------------------------------------------------------------------
# FastAPI proxy application
# ---------------------------------------------------------------------------
COPY server.py /app/server.py

# ---------------------------------------------------------------------------
# Runtime directories (volumes mount over these at runtime)
# ---------------------------------------------------------------------------
RUN mkdir -p /models /audio /out /work

WORKDIR /app
CMD ["start-api"]
