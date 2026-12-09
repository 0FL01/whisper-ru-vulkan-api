"""Normalize known spoken aliases, without changing unrelated words."""

import json
import re
from pathlib import Path


_DIGITS = dict(zip("ноль один два три четыре пять шесть семь восемь девять".split(), "0123456789"))
_NUMBER = r"[0-9]+|" + "|".join(_DIGITS) + r"|десять"
_MODEL_VERSION = re.compile(
    rf"(?<!\w)(Qwen|GPT)[ -]+({_NUMBER})(?!\w)"
    rf"(?:\s+(?:точка|point)\s+({_NUMBER})(?!\w)"
    r"|(?=\s*(?:$|[!?;,:]|\.(?!\d)|\b(?:и|или|Coder|Instruct|Thinking)\b)))",
    re.IGNORECASE,
)
_SUBAGENT = re.compile(r"(?<!\w)(саб|суб)[\s\-‐‑]*(агент(?:ами|ов|ам|ах|ом|а|у|е|ы)?)(?!\w)", re.IGNORECASE)


def _version(match):
    model, major, minor = match.groups()
    if minor is None and major.isascii() and major.isdecimal():
        return match[0]  # Never reinterpret an existing 38 as 3.8, or change its separator.

    def number(token):
        token = token.casefold()
        return _DIGITS.get(token, "10" if token == "десять" else token)

    version = number(major) + ("." + number(minor) if minor else "")
    return ("GPT-" if model.casefold() == "gpt" else "Qwen ") + version


class Vocabulary:
    def __init__(self, path):
        entries = json.loads(Path(path).read_text(encoding="utf-8"))
        self.aliases = {
            tuple(alias.casefold().split()): canonical
            for canonical, aliases in entries.items()
            for alias in (canonical, *aliases)
        }
        separator = r"[\s\-‐‑]+"
        self.separator = re.compile(separator)
        # Prefer multiword products such as Claude Code over Claude.
        phrases = sorted(self.aliases, key=lambda words: (len(words), len(" ".join(words))), reverse=True)
        alternatives = "|".join(separator.join(map(re.escape, words)) for words in phrases)
        self.pattern = re.compile(rf"(?<!\w)(?:{alternatives})(?!\w)", re.IGNORECASE) if phrases else None
        self.cloud_model = re.compile(
            rf"(?<!\w)(?P<prefix>(?:модель|модели|model){separator})cloud(?!\w)"
            rf"|(?<!\w)cloud(?={separator}(?:sonnet|opus|haiku|соннет|опус|хайку)\b)",
            re.IGNORECASE,
        )
        # QN/Quinn are ambiguous alone. Only rewrite them with an explicit
        # model cue or a Qwen variant such as "QN 3 Coder".
        self.qwen_model = re.compile(
            rf"(?<!\w)(?P<prefix>(?:модель|модели|model){separator})(?:qn|quin|quinn)(?!\w)"
            rf"|(?<!\w)(?:qn|quin|quinn)(?={separator}\d+(?:[.]\d+)*{separator}(?:coder|instruct|thinking)\b)",
            re.IGNORECASE,
        )

    def normalize(self, text):
        if self.pattern is None:
            return text
        for name, pattern in (("claude", self.cloud_model), ("qwen", self.qwen_model)):
            if canonical := self.aliases.get((name,)):
                text = pattern.sub(lambda m: (m["prefix"] or "") + canonical, text)
        text = self.pattern.sub(
            lambda m: self.aliases.get(tuple(self.separator.split(m[0].casefold())), m[0]), text,
        )
        text = _MODEL_VERSION.sub(_version, text)
        return _SUBAGENT.sub(lambda m: ("Саб" if m[1][0].isupper() else "саб") + m[2].lower(), text)
