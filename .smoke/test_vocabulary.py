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

    def test_versions_preserve_explicit_numbers(self):
        text = "Квен четыре и квена три точка восемь. Джи пи ти шесть точка два. Qwen 38 и GPT-4o."
        self.assertEqual(self.dictionary.normalize(text),
                         "Qwen 4 и Qwen 3.8. GPT-6.2. Qwen 38 и GPT-4o.")

    def test_unrelated_words_and_counts_unchanged(self):
        text = "Джейсонов, клиника, МСП, агенты, раст, GPT три запроса, cloud storage."
        self.assertEqual(self.dictionary.normalize(text), text)
