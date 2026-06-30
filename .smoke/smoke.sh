#!/usr/bin/env bash
# Smoke-test all Whisper-ru API endpoints.
# Usage: ./smoke.sh [base_url]  (default: http://127.0.0.1:8001)
set -euo pipefail

BASE="${1:-http://127.0.0.1:8001}"
DIR="$(cd "$(dirname "$0")" && pwd)"
PASS=0
FAIL=0

ok()   { echo "  ✅ $1"; PASS=$((PASS + 1)); }
fail() { echo "  ❌ $1"; FAIL=$((FAIL + 1)); }

echo "=== Smoke test: $BASE ==="

# 1. GET /health
echo "1. GET /health"
resp=$(curl -sf "$BASE/health" || echo "ERROR")
if echo "$resp" | grep -q '"ok"'; then ok "health=ok"; else fail "health: $resp"; fi

# 2. GET /health/upstream
echo "2. GET /health/upstream"
resp=$(curl -sf "$BASE/health/upstream" || echo "ERROR")
if echo "$resp" | grep -q '"ok"'; then ok "upstream=ok"; else fail "upstream: $resp"; fi

# 3. POST /asr (test.wav — sine wave, expect empty/minimal text)
echo "3. POST /asr (test.wav)"
resp=$(curl -sf -F "file=@$DIR/test.wav" "$BASE/asr" || echo "ERROR")
has_text=$(echo "$resp" | python3 -c "import sys,json; print('text' in json.load(sys.stdin))" 2>/dev/null || echo "")
has_segs=$(echo "$resp" | python3 -c "import sys,json; print('segments' in json.load(sys.stdin))" 2>/dev/null || echo "")
if [ "$has_text" = "True" ] && [ "$has_segs" = "True" ]; then ok "asr: has text+segments"; else fail "asr: $resp"; fi

# 4. POST /asr/raw (silence.pcm, 16kHz mono 16-bit)
echo "4. POST /asr/raw (silence.pcm)"
resp=$(curl -sf "$BASE/asr/raw" \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  --data-binary "@$DIR/silence.pcm" || echo "ERROR")
has_segs=$(echo "$resp" | python3 -c "import sys,json; print('segments' in json.load(sys.stdin))" 2>/dev/null || echo "")
if [ "$has_segs" = "True" ]; then ok "asr/raw: has segments field"; else fail "asr/raw: $resp"; fi

# 5. GET /v1/models
echo "5. GET /v1/models"
resp=$(curl -sf "$BASE/v1/models" || echo "ERROR")
model_id=$(echo "$resp" | python3 -c "import sys,json; print(json.load(sys.stdin)['data'][0]['id'])" 2>/dev/null || echo "")
if echo "$model_id" | grep -qi "whisper"; then ok "v1/models: id=$model_id"; else fail "v1/models: $resp"; fi

# 6a. POST /v1/audio/transcriptions (json)
echo "6a. POST /v1/audio/transcriptions (json)"
resp=$(curl -sf -F "file=@$DIR/test.wav" -F "response_format=json" "$BASE/v1/audio/transcriptions" || echo "ERROR")
has_text=$(echo "$resp" | python3 -c "import sys,json; print('text' in json.load(sys.stdin))" 2>/dev/null || echo "")
if [ "$has_text" = "True" ]; then ok "v1/json: has text"; else fail "v1/json: $resp"; fi

# 6b. POST /v1/audio/transcriptions (verbose_json)
echo "6b. POST /v1/audio/transcriptions (verbose_json)"
resp=$(curl -sf -F "file=@$DIR/test.wav" -F "response_format=verbose_json" "$BASE/v1/audio/transcriptions" || echo "ERROR")
has_segs=$(echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); print('segments' in d and len(d['segments'])>=0)" 2>/dev/null || echo "")
if [ "$has_segs" = "True" ]; then ok "v1/verbose_json: valid"; else fail "v1/verbose_json: $resp"; fi

# 6c. POST /v1/audio/transcriptions (text)
echo "6c. POST /v1/audio/transcriptions (text)"
resp=$(curl -sf -F "file=@$DIR/test.wav" -F "response_format=text" "$BASE/v1/audio/transcriptions" || echo "ERROR")
if [ -n "$resp" ] && [ "$resp" != "ERROR" ]; then ok "v1/text: len=${#resp}"; else fail "v1/text: empty"; fi

# 7. Error: wrong model id → 400 + OpenAI envelope
echo "7. Error: wrong model id"
code=$(curl -s -o /dev/null -w "%{http_code}" -F "file=@$DIR/test.wav" -F "model=wrong-model" "$BASE/v1/audio/transcriptions")
if [ "$code" = "400" ]; then ok "wrong model → 400"; else fail "wrong model → $code"; fi

# 8. Error: wrong response_format → 400 + OpenAI envelope
echo "8. Error: wrong response_format"
code=$(curl -s -o /dev/null -w "%{http_code}" -F "file=@$DIR/test.wav" -F "response_format=xml" "$BASE/v1/audio/transcriptions")
if [ "$code" = "400" ]; then ok "wrong format → 400"; else fail "wrong format → $code"; fi

# ─── LLM prompt-normalization tests ─────────────────────────────────────
# These require the llama-llm service to be running alongside whisper-api.

# 9. GET /health/llm — check llama-server health
echo "9. GET /health/llm"
resp=$(curl -sf "$BASE/health/llm" || echo "ERROR")
has_fields=$(echo "$resp" | python3 -c "import sys,json; d=json.load(sys.stdin); print('llm_enabled' in d and 'status' in d and 'upstream' in d)" 2>/dev/null || echo "")
if [ "$has_fields" = "True" ]; then ok "health/llm: has llm_enabled+status+upstream"; else fail "health/llm: $resp"; fi

# 10. POST /asr/prompt/raw — same PCM contract as /asr/raw, returns {text, raw_text, normalized}
echo "10. POST /asr/prompt/raw (silence.pcm)"
resp=$(curl -sf "$BASE/asr/prompt/raw" \
  -H "Content-Type: application/octet-stream" \
  -H "X-Sample-Rate: 16000" \
  -H "X-Channels: 1" \
  -H "X-Sample-Width: 2" \
  --data-binary "@$DIR/silence.pcm" || echo "ERROR")
has_text=$(echo "$resp" | python3 -c "import sys,json; print('text' in json.load(sys.stdin))" 2>/dev/null || echo "")
has_norm=$(echo "$resp" | python3 -c "import sys,json; print('normalized' in json.load(sys.stdin))" 2>/dev/null || echo "")
if [ "$has_text" = "True" ] && [ "$has_norm" = "True" ]; then ok "asr/prompt/raw: has text+normalized"; else fail "asr/prompt/raw: $resp"; fi

# 11. Verify llama-llm has no host port mapping (internal-only)
echo "11. Verify llama-llm is not exposed on host"
COMPOSE_FILE="$DIR/../docker-compose.yml"
ports_line=$(docker compose -f "$COMPOSE_FILE" ps 2>/dev/null | grep 'llama-llm' || true)
if [ -n "$ports_line" ] && ! echo "$ports_line" | grep -q '\->'; then
  ok "llama-llm: no host port mapping"
elif [ -z "$ports_line" ]; then
  fail "llama-llm: service not found in docker compose ps"
else
  fail "llama-llm: has host port mapping: $ports_line"
fi

echo ""
echo "=== Results: $PASS passed, $FAIL failed ==="
[ "$FAIL" -eq 0 ]
