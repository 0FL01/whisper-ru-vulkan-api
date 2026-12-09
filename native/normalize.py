"""One-shot bridge to the canonical dictionary; stdlib only, never imports ASR."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from vocabulary import Vocabulary

vocab = Vocabulary(ROOT / "vocabulary.json")
segments = json.load(sys.stdin)
for segment in segments:
    segment["start"] = round(segment["start"], 3)
    segment["end"] = round(segment["end"], 3)
    segment["text"] = vocab.normalize(segment["text"])
json.dump({"text": " ".join(s["text"] for s in segments), "segments": segments}, sys.stdout, ensure_ascii=False)
