# syntax=docker/dockerfile:1
FROM debian:13-slim AS base
ENV DEBIAN_FRONTEND=noninteractive \
    PATH=/opt/venv/bin:$PATH \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1
RUN apt-get update && apt-get install -y --no-install-recommends \
        ca-certificates ffmpeg libsndfile1 libvulkan1 mesa-vulkan-drivers \
        python3-venv vulkan-tools \
    && rm -rf /var/lib/apt/lists/* \
    && python3 -m venv /opt/venv
WORKDIR /app

FROM base AS common
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --index-url https://download.pytorch.org/whl/cpu torch==2.10.0 torchaudio==2.10.0
COPY requirements-server.txt .
RUN --mount=type=cache,target=/root/.cache/pip \
    pip install -r requirements-server.txt \
    && pip install --no-deps https://github.com/salute-developers/GigaAM/archive/e9bbf2e773eedd217c6f0d3b89b9728c41332b7d.tar.gz

FROM common AS model-prep
RUN --mount=type=cache,target=/root/.cache/pip pip install transformers==4.57.6 safetensors onnx-ir==1.2.0
COPY prepare_model.py /app/
COPY scripts/prepare-model /usr/local/bin/
CMD ["prepare-model"]

FROM common AS runtime
# Let the pinned GigaAM segmenter consume the decoded waveform without changing
# its VAD/timestamp logic. Fail the build if the pinned source no longer matches.
RUN python - <<'PYTHON'
from importlib.util import find_spec
from pathlib import Path

path = Path(find_spec("gigaam").origin).with_name("vad_utils.py")
source = path.read_text()
before = '''    min_silence_duration: float = 0.1,
) -> Tuple[List[torch.Tensor], List[Tuple[float, float]]]:
    """Merge padded speech and split long segments at pauses or minimum speech probability."""
    audio = load_audio(wav_file)
'''
after = before.replace(') -> Tuple', '    *,\n    waveform: Optional[torch.Tensor] = None,\n) -> Tuple').replace(
    'audio = load_audio(wav_file)', 'audio = load_audio(wav_file) if waveform is None else waveform',
)
if source.count(before) != 1:
    raise SystemExit("GigaAM VAD waveform patch no longer matches pinned source")
path.write_text(source.replace(before, after))
PYTHON
COPY server.py audio_input.py inference.py vocabulary.py vocabulary.json /app/
COPY scripts/start-api scripts/check-vulkan /usr/local/bin/
CMD ["start-api"]
