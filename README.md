# GigaAM Multilingual-v2 API для локальной диктовки

Распознавание русской речи с английской технической лексикой для OpenCode.
Одна FastAPI-служба, [GigaAM Multilingual-v2 RNN-T](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/rnnt)
(776 млн параметров), голова `e2e` (регистр и пунктуация). По умолчанию
подсказка `ru-en` для смешанной речи и словарь технических терминов без LLM.
CPU-сервис для Fedora / Ryzen 7 5700X. **Базовый бэкенд — предварительно
оптимизированный ONNX и адаптивный prepack** в Rust `asr-once` (ORT 1.32.0
CPU EP). Адрес и протокол OpenCode не меняются.

## Установка и запуск

```sh
docker compose build whisper-api prepare-model
docker compose run --rm prepare-model
docker compose up -d whisper-api
curl -fsS http://127.0.0.1:8001/health/upstream
```

`prepare-model` подготавливает закреплённый `mixed-attn8` и отдельный CPU-комплект
`models/gigaam-cpu-optimized/`. Повторный запуск переиспользует готовые файлы.
Оптимизированный комплект занимает около 596 MiB, зависит от версии ORT и ISA;
на другом CPU подготовьте его заново. Исходные квантованные веса не меняются.

HTTP-процесс не загружает модель. Один дочерний `asr-once` на запрос держит
сессии только на время транскрипции и освобождает память при выходе. При
отмене HTTP или таймауте сервер завершает процесс и дожидается его выхода.
Для одного VAD-сегмента до 5 с prepack энкодера пропускается; длинные входы
и несколько сегментов используют упаковку. Тишина с VAD не грузит энкодер.
У сервиса нет GPU-устройств, PyTorch и Python-пакета ORT; PyTorch нужен только
образу подготовки модели. Старый WebGPU-режим не входит в новый runtime.

Сырой mono PCM s16le / 16 кГц и стандартный PCM16 WAV идут без FFmpeg;
для остальных аудиоформатов FFmpeg запускается один раз. Вход нативного
процесса — нормализованный PCM, выход — сегменты; канонический словарь
применяется в HTTP-процессе.

## HTTP API

Адрес `http://127.0.0.1:8001`. `GET /health` и `GET /health/upstream` возвращают
`status: ok` после проверки наличия комплекта и построения словаря, без загрузки
модели. `GET /v1/models` по-прежнему
объявляет `whisper-large-v3-turbo-russian` — это совместимый ID, не имя бэкенда.

```sh
curl -fsS -F file=@audio/sample.wav http://127.0.0.1:8001/asr
curl -fsS -F file=@audio/sample.wav -F model=whisper-large-v3-turbo-russian \
  -F response_format=verbose_json http://127.0.0.1:8001/v1/audio/transcriptions
curl -fsS -H 'X-Sample-Rate: 16000' -H 'X-Channels: 1' -H 'X-Sample-Width: 2' \
  --data-binary @audio/sample.pcm http://127.0.0.1:8001/asr/raw
```

- `/asr` принимает multipart `file`, `/asr/raw` — PCM s16le (по умолчанию
  16 кГц, моно). Оба возвращают `{text, segments: [{start, end, text}]}`; время в секундах
  от начала записи. Как и раньше, `X-Sample-Width` принимается, но PCM всегда s16le.
- `/v1/audio/transcriptions`: multipart `file`, необязательные `model`, `language`
  (`ru` по умолчанию; также принимаются `en`, `auto`), `response_format`
  (`json` по умолчанию: `{text}`, `text`: plain text, `verbose_json`: метаданные и сегменты).
  `language=ru` использует подсказку `ru-en` для смешанной речи; `en` задаёт
  английскую подсказку, `auto` — автоматический режим. `/asr` и `/asr/raw` используют `ru-en`. `verbose_json` сохраняет ключи ответа; таймкоды — границы сегментов,
  а не выравнивание по словам. Недоступные в этом графе `words` и `tokens` — пустые
  массивы. Числа `avg_logprob=1.0` и `no_speech_prob=-1.0` — маркеры отсутствия
  оценок, а не вероятности; они сохраняют числовые типы полей для старых клиентов.
- Максимум 100 MiB на запись (настраивается `MAX_FILE_MB`). Ошибки `/v1` имеют
  оболочку `error` (`message`, `type`, опционально `param`, `code`); ошибки `/asr` — `detail`.

| Multipart (`/asr`, `/v1`) | Header (`/asr/raw`) | По умолчанию |
|---|---|---|
| `vad` | `X-VAD` | `true` |
| `vad_threshold` | `X-VAD-Threshold` | `0.5` |
| `vad_min_silence_duration_ms` | `X-VAD-Min-Silence-MS` | `100` |
| `vad_min_speech_duration_ms` | `X-VAD-Min-Speech-MS` | `250` |
| `vad_speech_pad_ms` | `X-VAD-Speech-Pad-MS` | `30` |

С `vad=false` / `X-VAD: false` тишина не отфильтровывается, но длинное аудио
всё равно делится на блоки по 30 с для ограничения памяти full-context attention.

## Словарь диктовки

[`vocabulary.json`](vocabulary.json) задаёт канонические написания и варианты
вывода ASR. Словарь охватывает названия моделей и инструментов (`Qwen`,
`Claude Code`, `OpenCode`, `Harness`, `Agent Ops`), инженерные сокращения (`GPU`, `JSONL`,
`SSH`, `MCP`), команды (`Docker Compose`, `git worktree`) и имена файлов
(`AGENTS.md`, `SKILL.md`, `docker-compose.yml`). Добавлены термины DevOps и
инференса, например `CI/CD`, `GitHub Actions`, `WebGPU`, `ONNX Runtime`,
`ROCm` и `KV cache`, аппаратные обозначения (`HIP`, `CUDA`, `RDNA`, `AVX512`),
имена движков (`Strata`, `PolyStrata`), инструменты команд (`helpdesk`,
`Mattermost`, `Confluence`, `Jira`, `GitLab`) и метрики. `TTFT` / `time to first token` —
время до первого токена; `time to correct result` — время от запуска агента до
корректного решения. Правила действуют на всех endpoints распознавания.

Дополнительные правила в `vocabulary.py` обрабатывают явно произнесённые версии
(«джи пи ти шесть точка два» → `GPT-6.2`) и формы слова «сабагент» без потери
окончаний. Цифры не переосмысливаются: `Qwen 38` не становится `Qwen 3.8`.
Поддерживаются форматы `F16`, `BF16`, `FP8`, `FP4`, `INT8`, имена `Unsloth` /
`UD 3.1` и обозначения GGUF вроде `Q4_0`, `IQ3_S`, `UD-Q3_K_XL`. Буквальные
имена файлов `.gguf` не переписываются.
Обычное английское `cloud` не заменяется, кроме сочетаний вроде `Cloud Sonnet`,
`Cloud Code` или «модель Cloud».

Это нормализация выхода, а не подсказки декодеру: если модель полностью
пропустила слово, словарь его не вставит. После правок пересоберите `whisper-api`
и пересоздайте контейнер.

## Проверка и измерения

```sh
cargo test --locked --manifest-path native/Cargo.toml
bash .smoke/smoke.sh
python3 -m unittest discover -s .smoke -p 'test_*.py'
docker compose run --rm --no-deps -v "$PWD/.smoke:/checks:ro" -e PYTHONPATH=/app \
  whisper-api python /checks/audio_input_tests.py
scripts/measure-rtf audio/sample.wav
```

Каждый HTTP-замер включает новый процесс, чтение модели, распознавание и
завершение процесса; «тёплый» здесь означает тёплый **файловый кэш ОС**.
Нативный CLI на 2 с PCM показал p50 **0,81 с**, p95 **0,88 с** и пиковый RSS
**746 MiB** при адаптивной упаковке (30 запусков). Холодные файлы модели
дали **1,14–1,23 с** (три запуска CLI). На продовом `/asr/raw` для тех же
2 с PCM: **0,77 с p50 / 0,83 с p95** (25 запросов с прогретым файловым
кэшем). HTTP-процесс в простое занимал **≈53 MiB PSS**, без модели и ORT.

[Прямой CLI, воспроизведение и ограничение режима](native/README.md) ·
[Профилирование и эксперименты](docs/goals/2026-12-09-native-oneshot.md).

Остановка: `docker compose stop whisper-api`.
