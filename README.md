# whisper.cpp + Vulkan для AMD Radeon 780M

Dockerized-сборка [whisper.cpp](https://github.com/ggml-org/whisper.cpp) с GPU-ускорением
через Vulkan на **AMD Radeon 780M Graphics (RADV PHOENIX)**.

Целевая модель: [`dvislobokov/whisper-large-v3-turbo-russian`](https://huggingface.co/dvislobokov/whisper-large-v3-turbo-russian).

**Один exposed-порт** — `whisper-api` (FastAPI + whisper-server, `127.0.0.1:8001`)
+ `llama-llm` (llama.cpp с Gemma 3 1B, внутренний, не exposed).

**Не требует установки пакетов на хост.** Всё живёт внутри контейнеров Ubuntu 24.04.

---

## Архитектура

```
Host → 127.0.0.1:8001 (FastAPI) → 127.0.0.1:8080 (whisper-server) → Vulkan GPU
       ^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
            exposed                    internal (whisper-api container)

Host → 127.0.0.1:8001 (FastAPI) → llama-llm:8080 (llama-server) → Vulkan GPU
       ^^^^^^^^^^^^^^^^^^^^^^^^^   ^^^^^^^^^^^^^^^^^^^^^^^^^^^^
            exposed                    internal (llama-llm container, not exposed)
```

Контейнер `whisper-api` запускает два процесса:
1. **whisper-server** — нативный HTTP API whisper.cpp на `127.0.0.1:8080` (недоступен с хоста).
2. **uvicorn** — FastAPI прокси на `0.0.0.0:8001` (доступен с хоста через `127.0.0.1:8001`).

Контейнер `llama-llm` запускает:
1. **llama-server** — HTTP API llama.cpp на `0.0.0.0:8080` (доступен только внутри
   Docker Compose сети как `http://llama-llm:8080`, не exposed на хост).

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
  - ~5 GB — HuggingFace-кэш + оригинальные веса
  - ~3 GB — GGML float16
  - ~2 GB — GGML quantized (q5_k)
  - ~6 GB — Docker image (PyTorch CPU для конвертации)

---

## Быстрый старт

### 1. Сборка

```bash
docker compose build
```

### 2. Проверка Vulkan

```bash
docker compose run --rm whisper-api check-vulkan
# → OK: Vulkan/RADV device is visible inside container.
```

### 3. Подготовка модели

```bash
docker compose run --rm whisper-api prepare-model
```

Скачивает модель с HuggingFace, конвертирует в GGML (float16), квантирует (q5_k).
Идемпотентно — при повторном запуске пропускает готовые шаги.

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

С VAD (фильтрация неречевых участков):

```bash
curl -F "file=@audio.mp3" -F "vad=true" -F "vad_min_silence_duration_ms=500" \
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

С VAD (через заголовки):

```bash
curl http://127.0.0.1:8001/asr/raw \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  -H "X-VAD: true" \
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
| `vad` | bool | Включить Silero VAD (фильтрация неречевых участков) |
| `vad_threshold` | float | Чувствительность VAD 0–1 (по умолчанию 0.5, ниже = чувствительнее) |
| `vad_min_silence_duration_ms` | int | Мин. тишина для разбиения сегментов (мс, по умолчанию 100) |

---

## VAD (Voice Activity Detection)

Сервер включает **Silero VAD v6.2.0** для детекции речи в аудио. VAD активируется
per-request — модель загружается при старте, но не применяется, если клиент не
запросил `vad=true`.

### Что даёт VAD

| | Без VAD | С VAD |
|---|---|---|
| Неречевое аудио (шум, тишина, музыка) | Галлюцинации ("Продолжение следует...") | Пустой результат (`text: ""`, `segments: []`) |
| Длинное аудио с паузами | Один длинный сегмент | Разбивка по паузам речи |
| Таймкоды | Менее точные | Точные границы речи |

### Параметры VAD

| Параметр | Где | По умолчанию | Описание |
|----------|-----|-------------|----------|
| `vad` | form-data / header | `false` | Включить VAD |
| `vad_threshold` | form-data / header | `0.5` | Чувствительность (0–1, ниже = чувствительнее) |
| `vad_min_silence_duration_ms` | form-data / header | `100` | Мин. тишина для разбиения (мс) |
| `vad_min_speech_duration_ms` | form-data / header | `250` | Мин. длительность речи (мс) |
| `vad_speech_pad_ms` | form-data / header | `30` | Паддинг вокруг речи (мс) |

Для `/asr` и `/v1/audio/transcriptions` параметры передаются как form-data поля.
Для `/asr/raw` — как HTTP-заголовки (`X-VAD`, `X-VAD-Threshold`, `X-VAD-Min-Silence-MS`).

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
  + X-VAD: true  (server-side VAD для очистки)
  ↓
Whisper транскрибирует (q5_k, RTF 0.059 → 60с аудио за 3.5с)
  ↓
Текст → LLM-агент
```

**Два слоя VAD:**

1. **Client-side VAD** (обязательный) — детектит конец фразы по тишине (500мс).
   Без этого клиент не знает, когда отправлять аудио. Реализуется на клиенте
   (WebRTC VAD, Silero WASM, или energy-based).

2. **Server-side VAD** (опциональный, `vad=true`) — очищает аудио внутри сервера:
   обрезает тишину, разбивает на сегменты, фильтрует неречевые участки.

**Рекомендуемые параметры для диктовки:**

```bash
curl http://127.0.0.1:8001/asr/raw \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  -H "X-VAD: true" \
  -H "X-VAD-Min-Silence-MS: 500" \
  --data-binary "@utterance.pcm"
```

---

## ASR + LLM Prompt Normalization

Raw ASR:
POST http://127.0.0.1:8001/asr/raw

ASR + Gemma prompt normalization:
POST http://127.0.0.1:8001/asr/prompt/raw

The voice plugin can switch its configured endpoint from `/asr/raw` to `/asr/prompt/raw` without changing the request body contract. Both endpoints accept raw PCM and return `{ "text": "..." }`.

`llama-llm` is internal-only and is not exposed to the host.

### Архитектура

```
Host app / voice plugin
  ↓
http://127.0.0.1:8001/asr/prompt/raw
  ↓
FastAPI server.py
  ↓
internal whisper-server: http://127.0.0.1:8080/inference
  ↓
raw Russian transcript
  ↓
internal llama-server: http://llama-llm:8080/v1/chat/completions
  ↓
normalized prompt
  ↓
JSON response: { "text": "<normalized prompt>", ... }
```

Второй контейнер `llama-llm` запускает **llama.cpp** сервер с моделью
**Gemma 3 1B** (QAT Q4_0 GGUF) через Vulkan. Контейнер внутренний —
не имеет `ports:` маппинга и доступен только внутри Docker Compose сети
как `http://llama-llm:8080`.

### Модель LLM

```bash
# Модель должна лежать в ./models/ (mounted volume):
ls -la ./models/gemma-3-1B-it-QAT-Q4_0.gguf
```

Модель: `gemma-3-1B-it-QAT-Q4_0.gguf` (~720 MB). Загрузите её с HuggingFace
и поместите в `./models/` перед запуском.

### Сборка и запуск

```bash
docker compose build        # собирает оба образа: whisper-api + llama-llm
docker compose up -d        # запускает оба сервиса
```

### Проверка LLM

```bash
curl http://127.0.0.1:8001/health/llm
# → {"llm_enabled":true,"upstream":"http://llama-llm:8080","status":"ok"}
```

### Fallback поведение

Если `llama-llm` недоступен (остановлен, ещё грузится, или вернул пустой
ответ), `/asr/prompt/raw` возвращает сырой ASR-текст:

```json
{
  "text": "сырой asr текст",
  "raw_text": "сырой asr текст",
  "normalized": false,
  "llm_error": "LLM unreachable: ..."
}
```

Диктовка никогда не ломается из-за сбоя LLM — `text` всегда содержит
пригодный для использования текст.

### `POST /asr/prompt/raw` — ASR + LLM нормализация

```bash
curl http://127.0.0.1:8001/asr/prompt/raw \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  --data-binary "@audio.pcm"
# → {"text":"pnpm test","raw_text":"пнпм тест","normalized":true}
```

Тот же контракт, что и `/asr/raw` — body = raw PCM, те же заголовки.
VAD работает идентично (`X-VAD: true` и т.д.).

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
| `LLM_ENABLED` | `false` | Включить LLM-нормализацию промптов |
| `LLM_BASE_URL` | `http://llama-llm:8080` | URL внутреннего llama-server |
| `LLM_MODEL` | `gemma-3-1b-it` | Имя модели для chat completions |
| `LLM_TIMEOUT_SECONDS` | `30` | Таймаут LLM-запроса (сек) |
| `LLM_TEMPERATURE` | `0` | Temperature (0 = deterministic) |
| `LLM_TOP_P` | `0.1` | Top-p sampling |
| `LLM_MAX_TOKENS` | `512` | Макс. токенов в ответе LLM |

---

## Smoke-тесты

```bash
docker compose up -d
bash .smoke/smoke.sh http://127.0.0.1:8001
```

13 тестов: health, upstream, /asr, /asr/raw, /v1/models, /v1/transcriptions (json/verbose_json/text), wrong model 400, wrong format 400, /health/llm, /asr/prompt/raw, llama-llm port isolation.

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

### Квантование

По умолчанию `q5_k`. Для другого типа:

```bash
QUANT_TYPE=q8_0 GGML_Q5=/models/ggml-large-v3-turbo-russian-q8_0.bin \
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

- [ ] `docker compose build` завершается успешно (оба образа).
- [ ] `docker compose run --rm whisper-api check-vulkan` показывает `AMD Radeon` или `RADV`.
- [ ] `docker compose run --rm whisper-api prepare-model` создаёт:
  - `/models/ggml-large-v3-turbo-russian-f16.bin`
  - `/models/ggml-large-v3-turbo-russian-q5_k.bin`
- [ ] `docker compose up -d` поднимает API на `127.0.0.1:8001`.
- [ ] `bash .smoke/smoke.sh http://127.0.0.1:8001` — все 13 тестов пройдены.
- [ ] `docker compose run --rm whisper-api transcribe /audio/input.mp3` создаёт `.txt`, `.srt`, `.log`.
- [ ] `docker compose run --rm whisper-api measure-rtf /audio/input.mp3` — RTF < 1.0.

### ASR + LLM Prompt Normalization

- [ ] `docker compose build` собирает `llama-llm` образ.
- [ ] `docker compose up -d` запускает оба сервиса: `whisper-api` и `llama-llm`.
- [ ] `whisper-api` — единственный сервис с host port mapping (`127.0.0.1:8001`).
- [ ] `llama-llm` доступен из `whisper-api` как `http://llama-llm:8080`.
- [ ] `POST /asr/raw` работает без изменений.
- [ ] `POST /asr/prompt/raw` возвращает нормализованный промпт.
- [ ] Если `llama-llm` остановлен, `/asr/prompt/raw` возвращает сырой ASR-текст.
- [ ] Нет host-side Python/Node workflow.
- [ ] Нет CUDA/ROCm/HIP — только Vulkan через `/dev/dri`.
