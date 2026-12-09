# GigaAM Multilingual-v2 API для локальной диктовки

Распознавание русской речи с английской технической лексикой для OpenCode.
Одна FastAPI-служба, [GigaAM Multilingual-v2 RNN-T](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/rnnt)
(776 млн параметров), голова `e2e` (регистр и пунктуация). По умолчанию
подсказка `ru-en` для смешанной речи и словарь технических терминов без LLM.
Основной режим: CPU. Проверено на Fedora с Ryzen 7 5700X; режим GPU —
Radeon RX 6700 XT (NAVI22), Mesa RADV/Vulkan.

## Установка и запуск

```sh
docker compose build whisper-api prepare-model
docker compose run --rm prepare-model
docker compose up -d whisper-api
docker compose logs -f whisper-api
curl -fsS http://127.0.0.1:8001/health/upstream
```

Имя Compose-сервиса `whisper-api` сохранено, чтобы `up` заменял старый сервис,
не требуя смены порта. В образе нет Whisper. Модель скачивается и экспортируется
отдельно: `prepare-model` использует закреплённый коммит ветки `rnnt` и официальный
`model.to_onnx()`. Из FP32-экспорта делает FP16-граф, затем квантует только
постоянные веса `MatMul` энкодера. В профиле `mixed-attn8` веса attention,
языковой подсказки и переходов между блоками остаются INT8 (87 операций),
остальные — INT4 (150 операций). Оба формата симметричные, блок 32,
`MatMulNBits` с `accuracy_level=4`, который разрешает быстрый целочисленный путь WebGPU.
Готовый комплект атомарно записывается в `models/gigaam-multilingual-v2-rnnt-mixed-attn8/`.
Скрипт переиспользует готовый комплект или существующий FP16-экспорт той же
ревизии без повторного скачивания и экспорта.
Предыдущие локальные GGML-файлы остаются на диске, но больше не используются.

Модели монтируются только для чтения, сессии создаются один раз. В режиме CPU
контейнер не получает `/dev/dri` и не занимает VRAM. Профиль `split` по умолчанию
оставляет энкодеру 8 потоков ORT, а VAD, RNN-T и PyTorch ограничивает двумя.
ORT прекращает активное ожидание по окончании вызова; в лёгких сессиях оно
отключено полностью. Модель и аудиопайплайн не меняются.

`THREADS=4 docker compose up -d whisper-api` задаёт бюджет энкодера; число
вспомогательных потоков не превышает его. Вернуть прежний режим CPU можно
без пересборки и других весов:

```sh
ASR_CPU_PROFILE=stock docker compose up -d whisper-api
# Вернуться к split:
docker compose up -d whisper-api
```

GPU-режим игнорирует `ASR_CPU_PROFILE`.

### Включить или отключить GPU

```sh
docker compose -f docker-compose.yml -f docker-compose.gpu.yml run --rm whisper-api check-vulkan
docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d whisper-api
# Вернуться на CPU (тот же сервис, порт и артефакт модели):
docker compose up -d whisper-api
```

GPU-override включает нативный WebGPU EP для энкодера (ORT 1.32.0 + плагин 0.6.0)
через Dawn/Vulkan; число CPU-потоков по умолчанию — 4. Через RADV и
`DRI_PRIME=1002:73df!` контейнер видит только целевой адаптер. При нескольких
одинаковых GPU задайте конкретный PCI адрес, например `DRI_PRIME=pci-0000_2d_00_0!`.
Если в GPU-режиме карта или GPU compute не подтверждаются при старте,
служба не открывает API и не переключается на CPU автоматически.

Аудио декодируется один раз в mono 16 кГц. Готовые PCM s16le / WAV PCM16
этого формата идут напрямую; для остальных форматов запускается один ffmpeg.
VAD и ASR получают одну и ту же декодированную волну без повторного запуска
ffmpeg. GigaAM VAD работает на CPU и выделяет участки речи; каждый участок до 30 с распознаётся в full-context, batch size 1.
В режиме GPU WebGPU читает упакованные INT8/INT4-веса напрямую; у энкодера
остаются FP16-активации. Для `mixed-attn8` прогрев должен исполнить все 237
`MatMulNBits` на GPU. Служебные операции энкодера могут выполняться на CPU.
RNN-T advance-граф всегда на CPU, без переносов состояния для каждого токена.

## HTTP API

Адрес `http://127.0.0.1:8001`. `GET /health` и `GET /health/upstream` возвращают
`status: ok` после загрузки и прогрева модели. `GET /v1/models` по-прежнему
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
PYTHONPATH=. python3 -m unittest discover -s .smoke -p 'test_*.py'
docker compose run --rm --no-deps -v "$PWD/.smoke:/checks:ro" -e PYTHONPATH=/app \
  whisper-api python /checks/audio_input_tests.py
bash .smoke/smoke.sh
scripts/transcribe audio/sample.wav
scripts/measure-rtf audio/sample.wav
```

Бенчмарк (`curl`, `ffprobe` на хосте) показывает медиану пяти тёплых HTTP-запросов
с декодированием аудио и VAD, RTF и, если доступен AMD sysfs, VRAM всей карты
и пиковую загрузку. `ASR_URL` перенаправляет утилиты на проверочный инстанс.
Для диагностики размещения операций в GPU-режиме:

```sh
WEBGPU_PROFILE=/out/encoder.json docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d --force-recreate whisper-api
```

Профиль содержит фактически исполненные ORT kernels на стартовом прогреве.

### Первоначальное сравнение CPU и GPU на пути диктовки OpenCode

До добавления CPU-профиля `split`. Один и тот же `mixed-attn8`, семь тёплых запросов на вход в `/asr/raw`
(PCM S16_LE, моно 16 кГц, VAD по умолчанию):

| Запись | RX 6700 XT | Ryzen 7 5700X, 8 потоков |
|---|---:|---:|
| 2,00 с | 77 мс | 158 мс |
| 4,81 с | 93 мс | 291 мс |
| 11,29 с | 210 мс | 647 мс |

После переключения резидентная VRAM процесса по AMD DRM снизилась с **639 MiB
до 0**; использование VRAM всей карты в контрольном замере — с 1636 до 981 MiB
(другие процессы тоже влияют на счётчик карты). Текст и таймкоды трёх записей совпали.

### CPU `stock` → `split`

Ryzen 7 5700X, тот же ONNX, тот же `/asr/raw` с VAD. При синтетической нагрузке
на CPU (28 запросов на длину и профиль):

| Запись | `stock` p50 / p95 | `split` p50 / p95 | RTF p50, `stock` → `split` |
|---|---:|---:|---:|
| 2,00 с | 178 / 204 мс | 148 / 158 мс | 0,0890 → 0,0742 |
| 4,81 с | 352 / 406 мс | 310 / 378 мс | 0,0731 → 0,0645 |
| 11,29 с | 811 / 937 мс | 724 / 789 мс | 0,0719 → 0,0641 |

CPU-время снизилось с 4,35 до 2,97 CPU-с на запрос; пиковый RSS после набора
с длинными записями — с 1836 до 1822 MiB. Текст и таймкоды 11 входов совпали.
Синтетическая нагрузка не заменяет проверку с конкретным соседним движком.
На отдельном 30-секундном входе **без VAD** p50 вырос с 2,20 до 2,34 с;
для такого режима можно вернуть `stock`.

### Предыдущие замеры квантования на GPU

До оптимизации декодирования аудио на RX 6700 XT (запись 11,29 с, медиана
пяти тёплых HTTP-запросов):

| Энкодер | ONNX на диске | VRAM процесса по AMD DRM | HTTP / RTF |
|---|---:|---:|---:|
| FP16 | 1477 MiB | 1584 MiB | 304 мс / 0,027 |
| INT8, прежний путь | 789 MiB | 896 MiB | 919 мс / 0,081 |
| INT8, `accuracy_level=4` | 789 MiB | 904 MiB | 427 мс / 0,038 |

При одинаковых VAD-сегментах (8,59 + 2,04 с) отдельно измеренный вызов
энкодера занял 213 / 915 / 287 мс соответственно; CPU-декодер — 23–25 мс.
Уровень 4 ускоряет INT8, сохраняя большую часть экономии VRAM. Цифры VRAM —
резидентная память процесса после запроса, не пик для любого аудио.

После перехода на единое декодирование медиана семи тёплых HTTP-запросов
`/asr/raw` на 2,0 с mono PCM 16 кГц снизилась с **191 до 81 мс**. Сравнение
статусов, текста и сегментов на PCM, WAV и AAC не показало различий.

В сравнительном профиле после оптимизации аудиовхода `mixed-attn8` снизил
резидентную VRAM процесса с **896 до 631 MiB** после запроса на 11,29 с;
на наборе с длинными входами измеренный пик снизился с **1207 до 942 MiB**.
На 2 с PCM медиана HTTP выросла с 77 до 96 мс. Это изолированное сравнение
на RX 6700 XT, без контролируемой нагрузки от второго inference-движка.
Квантование может изменить текст: на 650 с речи — 23 правки слов относительно
INT8 на 1243 слова (не WER, ручной эталон не использовался).

### Смена профиля квантования на GPU

**Чистый INT8** (больше VRAM, предыдущий профиль):

```sh
docker compose run --rm -e MODEL_PRECISION=int8 prepare-model
MODEL_DIR=/models/gigaam-multilingual-v2-rnnt-int8-a4 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d whisper-api
```

**FP16**, если важнее скорость и хватает VRAM:

```sh
docker compose run --rm -e MODEL_PRECISION=fp16 prepare-model
MODEL_DIR=/models/gigaam-multilingual-v2-rnnt-fp16 docker compose -f docker-compose.yml -f docker-compose.gpu.yml up -d whisper-api
```

Без `MODEL_DIR` используется `mixed-attn8` в обоих режимах.

Остановка: `docker compose stop whisper-api`.

Ссылки: [GigaAM source](https://github.com/salute-developers/GigaAM),
[ORT WebGPU EP](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html),
[native WebGPU plugin](https://pypi.org/project/onnxruntime-ep-webgpu/).
