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


def _number(token):
    token = token.casefold()
    return _DIGITS.get(token, "10" if token == "десять" else token)


def _version(match):
    model, major, minor = match.groups()
    if minor is None and major.isascii() and major.isdecimal():
        return match[0]  # Never reinterpret an existing 38 as 3.8, or change its separator.

    version = _number(major) + ("." + _number(minor) if minor else "")
    return ("GPT-" if model.casefold() == "gpt" else "Qwen ") + version


# Only complete, known GGUF labels; an ordinary number or a bare "Q4" is not
# enough to guess a variant. Alternatives below include Unsloth's XL tags.
_GGUF_LABELS = """
Q1_0 Q2_0 Q4_0 Q4_1 Q5_0 Q5_1 Q8_0 TQ1_0 TQ2_0
IQ1_S IQ1_M IQ2_XXS IQ2_XS IQ2_S IQ2_M IQ3_XXS IQ3_XS IQ3_S IQ3_M IQ4_NL IQ4_XS
Q2_K Q2_K_S Q2_K_XL Q3_K Q3_K_S Q3_K_M Q3_K_L Q3_K_XL
Q4_K Q4_K_S Q4_K_M Q4_K_XL Q5_K Q5_K_S Q5_K_M Q5_K_XL Q6_K Q6_K_XL
""".split()
_QUANT_JOIN = r"(?:[\s_\-‐‑]|(?<!\w)(?:underscore|андерскор|подч[её]ркивание)(?!\w))*"
_QUANT_PREFIXES = {"Q": r"q|кью|ку|кю", "IQ": rf"i{_QUANT_JOIN}q|ай{_QUANT_JOIN}(?:кью|ку|кю)", "TQ": rf"t{_QUANT_JOIN}q|ти{_QUANT_JOIN}(?:кью|ку|кю)"}
_QUANT_LETTERS = {"K": "k|кей|кэй|ка|к", "S": "s|эс|с", "M": "m|эм|м",
                  "X": "x|икс|экс|х", "L": "l|эл|эль|л", "N": "n|эн|н"}
_UD = rf"u{_QUANT_JOIN}d|ю{_QUANT_JOIN}ди|у{_QUANT_JOIN}дэ|уд"


def _gguf_pattern(label):
    prefix, suffix = label.split("_", 1)
    family, bit = prefix[:-1], prefix[-1]
    spoken_bit = next(word for word, digit in _DIGITS.items() if digit == bit)
    suffix_parts = [f"(?:{_QUANT_LETTERS[c]})" for c in suffix if c.isalpha()]
    suffix_pattern = _QUANT_JOIN.join(suffix_parts) if suffix_parts else ("(?:0|ноль)" if suffix == "0" else "(?:1|один)")
    return rf"(?:{_QUANT_PREFIXES[family]}){_QUANT_JOIN}(?:{bit}|{spoken_bit}){_QUANT_JOIN}{suffix_pattern}"


_GGUF = re.compile(
    rf"(?<!\w)(?:(?P<ud>{_UD}){_QUANT_JOIN})?(?:"
    + "|".join(f"(?P<{label}>{_gguf_pattern(label)})" for label in sorted(_GGUF_LABELS, key=len, reverse=True))
    + r")(?!\w)", re.IGNORECASE,
)
_LITERAL = re.compile(
    r"((?<![\w./-])[\w./-]+[.]gguf(?![\w/-])|(?<!\w)(?:s3|r2)://[^\s`'\"<>]+)",
    re.IGNORECASE,
)
_UD_VERSION = re.compile(
    rf"(?<!\w)(?:{_UD})[\s\-]+({_NUMBER})(?:[.]|\s+(?:point|точка)\s+)({_NUMBER})(?!\w)",
    re.IGNORECASE,
)


def _ud_version(match):
    major, minor = match.groups()
    return f"UD {_number(major)}.{_number(minor)}"


class Vocabulary:
    def __init__(self, path):
        entries = json.loads(Path(path).read_text(encoding="utf-8"))
        separator = r"[\s\-‐‑]+"
        self.separator = re.compile(separator)
        self.aliases = {
            tuple(self.separator.split(alias.casefold())): canonical
            for canonical, aliases in entries.items()
            for alias in (canonical, *aliases)
        }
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
        # Preserve literal GGUF filenames and object-storage URIs.
        parts = _LITERAL.split(text)
        return "".join(part if i % 2 else self._normalize_words(part) for i, part in enumerate(parts))

    def _normalize_words(self, text):
        if self.pattern is None:
            return text
        for name, pattern in (("claude", self.cloud_model), ("qwen", self.qwen_model)):
            if canonical := self.aliases.get((name,)):
                text = pattern.sub(lambda m: (m["prefix"] or "") + canonical, text)
        text = self.pattern.sub(
            lambda m: self.aliases.get(tuple(self.separator.split(m[0].casefold())), m[0]), text,
        )
        text = _MODEL_VERSION.sub(_version, text)
        text = _GGUF.sub(lambda m: ("UD-" if m["ud"] else "") + m.lastgroup, text)
        text = _UD_VERSION.sub(_ud_version, text)
        return _SUBAGENT.sub(lambda m: ("Саб" if m[1][0].isupper() else "саб") + m[2].lower(), text)
