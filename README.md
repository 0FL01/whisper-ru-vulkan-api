# whisper.cpp + Vulkan для AMD Radeon 780M

Dockerized-сборка [whisper.cpp](https://github.com/ggml-org/whisper.cpp) с GPU-ускорением
через Vulkan на **AMD Radeon 780M Graphics (RADV PHOENIX)**.

Целевая модель: [`dvislobokov/whisper-large-v3-turbo-russian`](https://huggingface.co/dvislobokov/whisper-large-v3-turbo-russian).

**Один сервис и один exposed-порт** — `whisper-api` (FastAPI + whisper-server,
`127.0.0.1:8001`).

**Не требует установки пакетов на хост.** Всё живёт внутри контейнеров Ubuntu 24.04.

## Public distribution layout

Этот репозиторий предназначен для публикации как **code repo**: Docker/FastAPI
proxy/scripts/docs/smoke tests. Модельные веса не хранятся в git.

Рекомендуемая схема публикации:

- GitHub/GitLab public repo — этот код без `models/`, `audio/`, `out/`, `.cache/`.
- Hugging Face model repo — GGML artifacts через Git LFS:
  - `ggml-large-v3-turbo-russian-q5_k.bin` — runtime model;
  - `ggml-large-v3-turbo-russian-f16.bin` — optional/private conversion artifact.

Шаблон Hugging Face model card и LFS attributes лежит в [`hf-model-repo/`](hf-model-repo/).
Перед публикацией на HF скопируйте содержимое этой директории в отдельный HF
model repository и добавьте `.bin` файлы через Git LFS.

Код распространяется под MIT License. Модельные артефакты являются производными
от [`dvislobokov/whisper-large-v3-turbo-russian`](https://huggingface.co/dvislobokov/whisper-large-v3-turbo-russian),
чья model card декларирует MIT license.

---

## Архитектура

```
Host → 127.0.0.1:8001 (FastAPI) → 127.0.0.1:8080 (whisper-server) → Vulkan GPU
       ^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
            exposed                    internal (whisper-api container)

```

Контейнер `whisper-api` запускает два процесса:
1. **whisper-server** — нативный HTTP API whisper.cpp на `127.0.0.1:8080` (недоступен с хоста).
2. **uvicorn** — FastAPI прокси на `0.0.0.0:8001` (доступен с хоста через `127.0.0.1:8001`).
---

## Требования к хосту

- Docker и Docker Compose (v2).
- Устройство `/dev/dri` доступно (`ls -la /dev/dri`).
- Vulkan видит GPU:
  ```bash
  vulkaninfo --summary | grep -i '780M\|RADV'
  # → deviceName = AMD Radeon 780M Graphics (RADV PHOENIX)
  ```
- **15–20 GB** на диске:
  - ~0.6 GB — готовый GGML Q5_K artifact в `models/`
  - до ~0.6 GB — Hugging Face cache для скачанного artifact
  - ~6 GB — Docker image (PyTorch CPU для конвертации)

---

## Быстрый старт

### 1. Сборка

```bash
docker compose build
```

Dockerfile пинит upstream commits через build args:

| ARG | Default |
|-----|---------|
| `WHISPER_CPP_REF` | `6fc7c33b4c3a2cec83e4b65abd5e96a890480375` |
| `OPENAI_WHISPER_REF` | `04f449b8a437f1bbd3dba5c9f826aca972e7709a` |

Это фиксирует воспроизводимость сборки и не зависит от floating `main`.

### 2. Проверка Vulkan

```bash
docker compose run --rm whisper-api check-vulkan
# → OK: Vulkan/RADV device is visible inside container.
```

### 3. Подготовка модели

```bash
docker compose run --rm whisper-api prepare-model
```

По умолчанию скачивает готовый GGML Q5_K artifact из
[`MECHUK/whisper-large-v3-turbo-russian`](https://huggingface.co/MECHUK/whisper-large-v3-turbo-russian).
Идемпотентно — при повторном запуске пропускает скачивание, если файл уже есть.

Если нужно пересобрать GGML из base model:

```bash
PREPARE_MODEL_FROM_SOURCE=true docker compose run --rm whisper-api prepare-model
```

### 4. Запуск API

```bash
docker compose up -d
```

API доступно на `http://127.0.0.1:8001`.

### 5. Проверка

```bash
curl http://127.0.0.1:8001/health
# → {"status":"ok","proxy":"whisper-api","upstream":"http://127.0.0.1:8080"}
```

---

## HTTP API

### `GET /health`

```bash
curl http://127.0.0.1:8001/health
# → {"status":"ok","proxy":"whisper-api","upstream":"http://127.0.0.1:8080"}
```

### `GET /health/upstream`

Проверка whisper-server:

```bash
curl http://127.0.0.1:8001/health/upstream
# → {"status":"ok"}
```

### `POST /asr` — транскрибация (Nemotron-совместимый)

```bash
curl -F "file=@audio.mp3" http://127.0.0.1:8001/asr
# → {"text":"Привет, мир!","segments":[{"start":0.0,"end":1.2,"text":"Привет, мир!"}]}
```

VAD включен по умолчанию. Параметры можно настроить per-request:

```bash
curl -F "file=@audio.mp3" -F "vad_min_silence_duration_ms=500" \
  http://127.0.0.1:8001/asr
```

### `POST /asr/raw` — сырые PCM-данные

```bash
curl http://127.0.0.1:8001/asr/raw \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  --data-binary "@audio.pcm"
# → {"text":"...","segments":[...]}
```

VAD включен по умолчанию. Параметры задаются заголовками:

```bash
curl http://127.0.0.1:8001/asr/raw \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  -H "X-VAD-Min-Silence-MS: 500" \
  --data-binary "@audio.pcm"
```

### `GET /v1/models` — список моделей (OpenAI)

```bash
curl http://127.0.0.1:8001/v1/models
# → {"object":"list","data":[{"id":"whisper-large-v3-turbo-russian",...}]}
```

### `POST /v1/audio/transcriptions` — OpenAI-compatible

```bash
# json
curl -F "file=@audio.mp3" -F "response_format=json" \
  http://127.0.0.1:8001/v1/audio/transcriptions
# → {"text":"Привет, мир!"}

# verbose_json (сегменты, таймкоды)
curl -F "file=@audio.mp3" -F "response_format=verbose_json" \
  http://127.0.0.1:8001/v1/audio/transcriptions
# → {"text":"...","segments":[...],...}

# text (plain text)
curl -F "file=@audio.mp3" -F "response_format=text" \
  http://127.0.0.1:8001/v1/audio/transcriptions
# → Привет, мир!
```

Параметры `/v1/audio/transcriptions`:

| Поле | Тип | Описание |
|------|-----|----------|
| `file` | file | Аудио (любой формат, поддерживаемый ffmpeg) |
| `model` | string | ID модели (опционально, по умолчанию `whisper-large-v3-turbo-russian`) |
| `language` | string | `ru`, `en`, `auto` (по умолчанию `ru`) |
| `response_format` | string | `json`, `verbose_json`, `text` |
| `vad` | bool | Включить/выключить Silero VAD (по умолчанию `true`; `false` = raw Whisper) |
| `vad_threshold` | float | Чувствительность VAD 0–1 (по умолчанию 0.5, ниже = чувствительнее) |
| `vad_min_silence_duration_ms` | int | Мин. тишина для разбиения сегментов (мс, по умолчанию 100) |
| `vad_min_speech_duration_ms` | int | Мин. длительность речи (мс, по умолчанию 250) |
| `vad_speech_pad_ms` | int | Паддинг вокруг речи (мс, по умолчанию 30) |

---

## VAD (Voice Activity Detection)

Сервер включает **Silero VAD v6.2.0** для детекции речи в аудио. VAD применяется
по умолчанию на всех transcription endpoint'ах, чтобы неречевой ввод не попадал
в Whisper decoder и не превращался в hallucination вроде `Продолжение следует...`.
Для отладки raw Whisper можно явно передать `vad=false` / `X-VAD: false`.

### Что даёт VAD

| | Без VAD | С VAD |
|---|---|---|
| Неречевое аудио (шум, тишина, музыка) | Галлюцинации ("Продолжение следует...") | Пустой результат (`text: ""`, `segments: []`) |
| Длинное аудио с паузами | Один длинный сегмент | Разбивка по паузам речи |
| Таймкоды | Менее точные | Точные границы речи |

### Параметры VAD

| Параметр | Где | По умолчанию | Описание |
|----------|-----|-------------|----------|
| `vad` | form-data / header | `true` | Включить VAD (`false` = raw Whisper) |
| `vad_threshold` | form-data / header | `0.5` | Чувствительность (0–1, ниже = чувствительнее) |
| `vad_min_silence_duration_ms` | form-data / header | `100` | Мин. тишина для разбиения (мс) |
| `vad_min_speech_duration_ms` | form-data / header | `250` | Мин. длительность речи (мс) |
| `vad_speech_pad_ms` | form-data / header | `30` | Паддинг вокруг речи (мс) |

Для `/asr` и `/v1/audio/transcriptions` параметры передаются как form-data поля.
Для `/asr/raw` — как HTTP-заголовки (`X-VAD`, `X-VAD-Threshold`,
`X-VAD-Min-Silence-MS`, `X-VAD-Min-Speech-MS`, `X-VAD-Speech-Pad-MS`).

---

## Use-case: диктовка промптов для LLM

Архитектура для голосового ввода промптов:

```
Пользователь говорит
  ↓
Client (browser/app)
  • захват аудио (Web Audio API / PyAudio)
  • client-side VAD: детектит тишину → конец фразы
  ↓
POST /asr/raw  (raw PCM, 16kHz mono s16le)
  + server-side VAD по умолчанию
  ↓
Whisper транскрибирует (q5_k, RTF 0.059 → 60с аудио за 3.5с)
  ↓
Текст → LLM-агент
```

**Два слоя VAD:**

1. **Client-side VAD** (обязательный) — детектит конец фразы по тишине (500мс).
   Без этого клиент не знает, когда отправлять аудио. Реализуется на клиенте
   (WebRTC VAD, Silero WASM, или energy-based).

2. **Server-side VAD** (включен по умолчанию, `vad=false` отключает) — очищает аудио внутри сервера:
   обрезает тишину, разбивает на сегменты, фильтрует неречевые участки.

**Рекомендуемые параметры для диктовки:**

```bash
curl http://127.0.0.1:8001/asr/raw \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  -H "X-VAD-Min-Silence-MS: 500" \
  --data-binary "@utterance.pcm"
```

---

## Переменные окружения

| Переменная | По умолчанию | Описание |
|-----------|-------------|----------|
| `MODEL` | `/models/ggml-large-v3-turbo-russian-q5_k.bin` | Путь к GGML-модели |
| `LANGUAGE` | `ru` | Язык по умолчанию |
| `THREADS` | `$(nproc)` | Количество потоков CPU |
| `WHISPER_SERVER_URL` | `http://127.0.0.1:8080` | URL whisper-server (внутренний) |
| `OPENAI_MODEL_ID` | `whisper-large-v3-turbo-russian` | ID модели в `/v1/models` |
| `MAX_FILE_MB` | `100` | Макс. размер файла (MB) |

### Model preparation variables

| Переменная | По умолчанию | Описание |
|-----------|-------------|----------|
| `GGML_MODEL_ID` | `MECHUK/whisper-large-v3-turbo-russian` | HF repo с готовым GGML artifact |
| `GGML_MODEL_FILE` | `ggml-large-v3-turbo-russian-q5_k.bin` | Файл в HF repo для скачивания |
| `GGML_Q5` | `/models/ggml-large-v3-turbo-russian-q5_k.bin` | Локальный путь runtime модели |
| `PREPARE_MODEL_FROM_SOURCE` | `false` | `true` включает конвертацию из base HF model |
| `HF_MODEL_ID` | `dvislobokov/whisper-large-v3-turbo-russian` | Base model для source conversion |

---

## Repository hygiene

Не коммитьте runtime artifacts:

- `models/` — GGML `.bin`, HF snapshots, conversion temp files;
- `.cache/` — Hugging Face cache;
- `audio/` — локальные входные записи;
- `out/` — локальные транскрипты/логи.

В git остаются только `.gitkeep` для пустых `audio/` и `out/`, smoke fixtures в
`.smoke/`, исходники и документация.

---

## Smoke-тесты

```bash
docker compose up -d
bash .smoke/smoke.sh http://127.0.0.1:8001
```

10 проверок: health, upstream, /asr, /asr/raw, /v1/models, /v1/transcriptions (json/verbose_json/text), wrong model 400, wrong format 400.

---

## CLI-утилиты

Помимо API, контейнер предоставляет CLI-команды:

### Транскрибация

```bash
cp /path/to/audio.mp3 ./audio/input.mp3
docker compose run --rm whisper-api transcribe /audio/input.mp3
```

Результат в `./out/`: `.txt`, `.srt`, `.log`.

### Измерение RTF

```bash
docker compose run --rm whisper-api measure-rtf /audio/input.mp3
```

RTF = время_инференса / длительность_аудио. RTF < 1.0 — быстрее реального времени (GPU).

Пример (AMD Radeon 780M, q5_k, 60 сек):
```
  Audio duration:    60.000s
  Wall time:         3.534s
  RTF:               0.059
  ✓ FASTER than real-time
```

### Квантование / source rebuild

Default `prepare-model` скачивает готовый Q5_K. Для пересборки другого quant из
base model включите source mode:

```bash
PREPARE_MODEL_FROM_SOURCE=true \
  QUANT_TYPE=q8_0 \
  GGML_Q5=/models/ggml-large-v3-turbo-russian-q8_0.bin \
  docker compose run --rm whisper-api prepare-model
```

---

## Остановка

```bash
docker compose down
```

---

## Troubleshooting

### В контейнере виден только llvmpipe

Контейнер не видит GPU.

1. `docker compose run --rm whisper-api ls -la /dev/dri` — должны быть `card0` и `renderD128`.
2. `docker-compose.yml` содержит `devices: - /dev/dri:/dev/dri`.
3. `docker compose run --rm whisper-api find /usr/share/vulkan/icd.d -maxdepth 1 -type f` — должен быть `radeon_icd.json`.
4. `docker compose run --rm whisper-api env | grep VK_ICD` — должно указывать на `radeon_icd.json`.

### Fedora / SELinux

`docker-compose.yml` уже содержит `security_opt: - label=disable`.
Если Docker ругается — удалите этот блок.

### Конвертация модели падает

- `docker compose run --rm whisper-api ls /models/hf/dvislobokov__whisper-large-v3-turbo-russian/`
- Нужны: `config.json`, `vocab.json`, `tokenizer.json`, `*.safetensors`.
- Не заменяйте модель на `openai/whisper-large-v3-turbo` молча.
- Не делайте fallback на CPU inference.

---

## Критерии готовности

### ASR (базовые)

- [ ] `docker compose build` завершается успешно.
- [ ] `docker compose run --rm whisper-api check-vulkan` показывает `AMD Radeon` или `RADV`.
- [ ] `docker compose run --rm whisper-api prepare-model` создаёт:
  - `/models/ggml-large-v3-turbo-russian-q5_k.bin`
- [ ] `docker compose up -d` поднимает API на `127.0.0.1:8001`.
- [ ] `bash .smoke/smoke.sh http://127.0.0.1:8001` — все 10 проверок пройдены.
- [ ] `docker compose run --rm whisper-api transcribe /audio/input.mp3` создаёт `.txt`, `.srt`, `.log`.
- [ ] `docker compose run --rm whisper-api measure-rtf /audio/input.mp3` — RTF < 1.0.

- [ ] `whisper-api` — единственный сервис с host port mapping (`127.0.0.1:8001`).
- [ ] `POST /asr/raw` работает без изменений.
- [ ] Нет host-side Python/Node workflow.
- [ ] Нет CUDA/ROCm/HIP — только Vulkan через `/dev/dri`.
