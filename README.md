# GigaAM Multilingual-v2 API для локальной диктовки

Распознавание русской речи с английской технической лексикой для OpenCode.
Одна FastAPI-служба, [GigaAM Multilingual-v2 RNN-T](https://huggingface.co/ai-sage/GigaAM-Multilingual-v2/tree/rnnt)
(776 млн параметров), голова `e2e` (регистр и пунктуация). По умолчанию
подсказка `ru-en` для смешанной речи и словарь технических терминов без LLM.
Проверяемая цель: Fedora, Radeon RX 6700 XT (NAVI22), Mesa RADV/Vulkan.

## Установка и запуск

```sh
docker compose build whisper-api prepare-model
docker compose run --rm prepare-model
docker compose run --rm whisper-api check-vulkan
docker compose up -d whisper-api
docker compose logs -f whisper-api
curl -fsS http://127.0.0.1:8001/health/upstream
```

Имя Compose-сервиса `whisper-api` сохранено, чтобы `up` заменял старый сервис,
не требуя смены порта. В образе нет Whisper. Модель скачивается и экспортируется
отдельно: `prepare-model` использует закреплённый коммит ветки `rnnt` и официальный
`model.to_onnx()`. Из FP32-экспорта делает FP16-граф, затем квантует только
постоянные веса `MatMul` энкодера в симметричный INT8 (блок 32, `MatMulNBits`,
`accuracy_level=4`). Уровень 4 разрешает WebGPU использовать быстрый путь с
квантованием входов непосредственно внутри матричного оператора.
Готовый комплект атомарно записывается в `models/gigaam-multilingual-v2-rnnt-int8-a4/`.
Скрипт переиспользует готовый INT8 или, если он ещё не подготовлен, существующий
FP16-экспорт той же ревизии без повторного скачивания и экспорта.
Предыдущие локальные GGML-файлы остаются на диске, но больше не используются.

Runtime читает модели с read-only volume. Сессии создаются один раз. Нативный
WebGPU EP (ORT 1.32.0 + плагин 0.6.0) работает через Dawn/Vulkan; через RADV и
`DRI_PRIME=1002:73df!` контейнер видит только целевой адаптер. При нескольких
одинаковых GPU задайте конкретный PCI адрес, например `DRI_PRIME=pci-0000_2d_00_0!`.
Если карта или GPU compute не подтверждаются при старте, служба не открывает API.

Аудио декодируется один раз в mono 16 кГц. Готовые PCM s16le / WAV PCM16
этого формата идут напрямую; для остальных форматов запускается один ffmpeg.
VAD и ASR получают одну и ту же декодированную волну без повторного запуска
ffmpeg. GigaAM VAD работает на CPU и выделяет участки речи; каждый участок до 30 с распознаётся в full-context, batch size 1.
WebGPU читает упакованные INT8-веса напрямую; у энкодера остаются FP16
активации. Если прогрев не исполнил `MatMulNBits` на GPU или обнаружил такой
оператор на CPU, служба с INT8 не стартует. Служебные операции энкодера могут
выполняться на CPU. RNN-T advance-граф целиком на CPU, без переносов состояния
между устройствами для каждого токена.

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
с ffmpeg и VAD, RTF и, если доступен AMD sysfs, VRAM всей карты и пиковую загрузку.
`ASR_URL` перенаправляет утилиты на проверочный инстанс. Для диагностики размещения
операций: `WEBGPU_PROFILE=/out/encoder.json docker compose up -d --force-recreate whisper-api`.
Этот профиль содержит фактически исполненные ORT kernels на стартовом прогреве.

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

**Откат на FP16**, если важнее скорость и хватает VRAM:

```sh
docker compose run --rm -e MODEL_PRECISION=fp16 prepare-model
MODEL_DIR=/models/gigaam-multilingual-v2-rnnt-fp16 docker compose up -d whisper-api
```

Обычный `docker compose up -d whisper-api` без `MODEL_DIR` вернёт INT8.

Остановка: `docker compose stop whisper-api`.

Ссылки: [GigaAM source](https://github.com/salute-developers/GigaAM),
[ORT WebGPU EP](https://onnxruntime.ai/docs/execution-providers/WebGPU-ExecutionProvider.html),
[native WebGPU plugin](https://pypi.org/project/onnxruntime-ep-webgpu/).
