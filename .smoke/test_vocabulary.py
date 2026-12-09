import unittest
from pathlib import Path

from vocabulary import Vocabulary


class VocabularyTests(unittest.TestCase):
    dictionary = Vocabulary(Path(__file__).resolve().parents[1] / "vocabulary.json")

    def test_dictated_aliases(self):
        text = "Кодэкс, харнесс, эй-пи-ай, рест апи, опен код, квен, джеминай, джи пи ти, клауд код, клод."
        self.assertEqual(self.dictionary.normalize(text),
                         "Codex, Harness, API, REST API, OpenCode, Qwen, Gemini, GPT, Claude Code, Claude.")

    def test_boundaries_and_cloud(self):
        self.assertEqual(
            self.dictionary.normalize("cloud storage, Google Cloud, Cloud Sonnet, cloud code, модель Cloud, rapid_api."),
            "cloud storage, Google Cloud, Claude Sonnet, Claude Code, модель Claude, rapid_api.",
        )

    def test_qwen_model_context(self):
        self.assertEqual(self.dictionary.normalize("Meet Quinn. Use модель Квен and switch to QN 3 Coder."),
                         "Meet Quinn. Use модель Qwen and switch to Qwen 3 Coder.")

    def test_expanded_engineering_vocabulary(self):
        cases = {
            "Проверь джи пи ю, си пи ю и ви рам.": "Проверь GPU, CPU и VRAM.",
            "Джейсон эл, джейсон, ямл, эс эс эйч, эйч ти ти пи эс.": "JSONL, JSON, YAML, SSH, HTTPS.",
            "Си эл ай, эм си пи и и ту и.": "CLI, MCP и E2E.",
            "Докер компоуз, гит ворк три и гитхаб.": "Docker Compose, git worktree и GitHub.",
            "Агентс точка эм ди и ридми точка эм ди.": "AGENTS.md и README.md.",
            "Харнесса, дипсика, блекбокс, пишем на расте.": "Harness, DeepSeek, Blackbox, пишем на Rust.",
            "Без саб агентов. Суб агенту дать ревью.": "Без сабагентов. Сабагенту дать ревью.",
        }
        for original, normalized in cases.items():
            with self.subTest(original=original):
                self.assertEqual(self.dictionary.normalize(original), normalized)
                self.assertEqual(self.dictionary.normalize(normalized), normalized)

    def test_cloud_storage_and_network_vocabulary(self):
        cases = {
            "Amazon S three, эр-два, ди эн эс, Cloud Flare и си-ди-эн.":
                "Amazon S3, R2, DNS, Cloudflare и CDN.",
            "Залей бэкап в эс три и в клауд флэр ар ту.":
                "Залей бэкап в S3 и в Cloudflare R2.",
            "эс 3: s3://my-bucket/path/s3; эр 2: r2://my-bucket/path/dns.":
                "S3: s3://my-bucket/path/s3; R2: r2://my-bucket/path/dns.",
            "Cloud storage, с три часа, эр три, aws_s3 и worker_r2.":
                "Cloud storage, с три часа, эр три, aws_s3 и worker_r2.",
        }
        for original, normalized in cases.items():
            with self.subTest(original=original):
                self.assertEqual(self.dictionary.normalize(original), normalized)
                self.assertEqual(self.dictionary.normalize(normalized), normalized)

    def test_versions_preserve_explicit_numbers(self):
        text = "Квен четыре и квена три точка восемь. Джи пи ти шесть точка два. Qwen 38 и GPT-4o."
        self.assertEqual(self.dictionary.normalize(text),
                         "Qwen 4 и Qwen 3.8. GPT-6.2. Qwen 38 и GPT-4o.")

    def test_unrelated_words_and_counts_unchanged(self):
        text = "Джейсонов, клиника, МСП, агенты, раст, GPT три запроса, cloud storage."
        self.assertEqual(self.dictionary.normalize(text), text)

    def test_float_and_integer_quant_names(self):
        text = 'Fестнадцать, эф пи шестнадцать, эф пи восемь, фп4, инт восемь, int 4 и би эф шестнадцать.'
        self.assertEqual(self.dictionary.normalize(text), 'F16, FP16, FP8, FP4, INT8, INT4 и BF16.')

    def test_gguf_and_unsloth_quant_names(self):
        examples = {
            'ку четыре ноль, ай кью три эс, ай кью три икс икс эс': 'Q4_0, IQ3_S, IQ3_XXS',
            'ю ди ай кью один эс, уд ку три ка икс эль, ud q4 k m': 'UD-IQ1_S, UD-Q3_K_XL, UD-Q4_K_M',
            'ю ди три точка один, анслот и ггуф': 'UD 3.1, Unsloth и GGUF',
            'q4 km, iq 3 xxs, Q8 0': 'Q4_K_M, IQ3_XXS, Q8_0',
            'ку четыре андерскор ноль, IQ 3 underscore S': 'Q4_0, IQ3_S',
        }
        for original, normalized in examples.items():
            with self.subTest(original=original):
                self.assertEqual(self.dictionary.normalize(original), normalized)
                self.assertEqual(self.dictionary.normalize(normalized), normalized)

    def test_quant_labels_do_not_touch_filenames_or_unqualified_numbers(self):
        text = 'Qwen4-35B-A3B-UD-IQ3_XXS-abliterated-00001-of-00002.gguf'
        self.assertEqual(self.dictionary.normalize(text), text)
        self.assertEqual(self.dictionary.normalize(f'анслот: `{text.lower()}`.'), f'Unsloth: `{text.lower()}`.')
        text = 'Номер шестнадцать, три точка один. Q4 без суффикса. IQ3_ABC — неизвестный вариант.'
        self.assertEqual(self.dictionary.normalize(text), text)

    def test_agent_and_devops_vocabulary(self):
        cases = {
            'Эйджент опс, дэв опс и эм си пи сервер.': 'Agent Ops, DevOps и MCP-сервер.',
            'Проверь эл эс пи, эс ди кей, туи и тул колл.': 'Проверь LSP, SDK, TUI и tool call.',
            'Добавь си ай си ди и гитхаб экшенс в докер компоуз точка ямл.':
                'Добавь CI/CD и GitHub Actions в docker-compose.yml.',
            'Не меняй docker-compose.yaml, но проверь докер компоуз.':
                'Не меняй docker-compose.yaml, но проверь Docker Compose.',
            'Гит черри пик, гит ребейз, джурнал си ти эл и точка энв.':
                'git cherry-pick, git rebase, journalctl и .env.',
            'Kiwi cache и Kiwi Browser.': 'KV cache и Kiwi Browser.',
            'Проверь веб джи пи ю, онникс рантайм, рокм, рад ви, кей ви кэш и эм ти пи.':
                'Проверь WebGPU, ONNX Runtime, ROCm, RADV, KV cache и MTP.',
        }
        for original, normalized in cases.items():
            with self.subTest(original=original):
                self.assertEqual(self.dictionary.normalize(original), normalized)
                self.assertEqual(self.dictionary.normalize(normalized), normalized)

    def test_agent_terms_and_ambiguous_names_leave_prose_alone(self):
        text = 'Без сабагентов: агент сделал ревью, добавь скилл и план. Сделай ребейз. Не меняй compose и env.'
        self.assertEqual(self.dictionary.normalize(text), text)

    def test_hardware_and_inference_runtime_vocabulary(self):
        cases = {
            'Эйч ай пи, ар ди эн эй, рдна два, джи си эн и си ди эн эй.':
                'HIP, RDNA, RDNA2, GCN и CDNA.',
            'Проверь хип рантайм, кьюда, энвидия, интэл, эй эм четыре и райзен.':
                'Проверь HIP runtime, CUDA, NVIDIA, Intel, AM4 и Ryzen.',
            'Эй ви экс, эй ви икс два и эй ви экс пятьсот двенадцать.':
                'AVX, AVX2 и AVX512.',
            'Stretta and PolyStretta.': 'Strata and PolyStrata.',
            'Полистрата или страта, AVX-512, AM 4 и RDNA 3.':
                'PolyStrata или Strata, AVX512, AM4 и RDNA3.',
            'Куда идти? Куда ставить куда тулкит?':
                'Куда идти? Куда ставить CUDA Toolkit?',
        }
        for original, normalized in cases.items():
            with self.subTest(original=original):
                self.assertEqual(self.dictionary.normalize(original), normalized)
                self.assertEqual(self.dictionary.normalize(normalized), normalized)

    def test_inference_latency_metrics_are_distinct(self):
        text = 'Замерь ти ти эф ти, тайм ту фёрст токен и time to corrent result.'
        self.assertEqual(self.dictionary.normalize(text),
                         'Замерь TTFT, time to first token и time to correct result.')
        self.assertEqual(self.dictionary.normalize('Нужен корректный результат, не первый токен.'),
                         'Нужен корректный результат, не первый токен.')

    def test_collaboration_tools_and_gitlab_ci(self):
        text = 'Пиши в хэлп деск и маттермост, проверь конфлюэнс и карточку в джире. Открой гитлаб и гитлаб си ай.'
        self.assertEqual(self.dictionary.normalize(text),
                         'Пиши в helpdesk и Mattermost, проверь Confluence и карточку в Jira. Открой GitLab и GitLab CI.')
        self.assertEqual(self.dictionary.normalize('Мало жира.'), 'Мало жира.')
