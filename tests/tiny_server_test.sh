#!/usr/bin/env bash
# Runs the patched llama-server on the CPU with a ~19 MB model (stories15M, a toy model, nothing
# like Qwen4) and checks the patched behavior end to end, in seconds:
#   - dynamic KV quantization: f16 -> q8_0 -> q4_0 while one request grows, back to f16 after;
#   - --strict-model: only the served model id is accepted.
#   LLAMA_SERVER=<path to llama-server>  TINY_MODEL=<gguf> (default: downloaded into ~/.cache/sqush)
set -euo pipefail
LLAMA_SERVER="${LLAMA_SERVER:?set LLAMA_SERVER to a patched llama-server}"
PORT="${PORT:-18094}"
URL="https://huggingface.co/ggml-org/models/resolve/main/tinyllamas/stories15M-q4_0.gguf"
TINY_MODEL="${TINY_MODEL:-${HOME}/.cache/sqush/stories15M-q4_0.gguf}"
if [[ ! -s "${TINY_MODEL}" ]]; then
    mkdir -p "$(dirname "${TINY_MODEL}")"
    curl -fsSL --retry 3 -o "${TINY_MODEL}.part" "${URL}"
    mv "${TINY_MODEL}.part" "${TINY_MODEL}"
fi

LOG="$(mktemp)"
FAILED=0
ok() { echo "  ok   $1"; }
fail() { echo "  FAIL $1"; FAILED=1; }

# The model was trained on 128 tokens: raise its context so 1024 cells are usable. Past 128 the
# text is garbage, which does not matter here.
"${LLAMA_SERVER}" -m "${TINY_MODEL}" --override-kv llama.context_length=int:1024 \
    --host 127.0.0.1 --port "${PORT}" -c 1024 -np 1 --kv-unified -fa on -t 2 \
    --kv-stages f16,q8_0,q4_0 --kv-requant-margin 64 -lv 4 \
    --alias tiny --strict-model > "${LOG}" 2>&1 &
PID=$!
trap 'kill ${PID} 2>/dev/null || true; rm -f "${LOG}"' EXIT
for _ in $(seq 60); do
    curl -sf "http://127.0.0.1:${PORT}/health" >/dev/null && break
    kill -0 "${PID}" 2>/dev/null || { cat "${LOG}"; echo "llama-server exited"; exit 1; }
    sleep 1
done

# $1: JSON body; prints "<http code> <body>".
post() {
    curl -s -o /dev/stdout -w ' %{http_code}' "http://127.0.0.1:${PORT}$1" \
        -H 'Content-Type: application/json' -d "$2"
}

echo "dynamic KV quantization"
res="$(post /completion '{"prompt": "Once upon a time", "n_predict": 900, "ignore_eos": true}')"
[[ "${res}" == *' 200' ]] && ok "900-token completion" || fail "completion: ${res:0:200}"
grep -q "converted KV cache f16 -> q8_0" "${LOG}" && ok "f16 -> q8_0" || fail "no f16 -> q8_0 conversion"
grep -q "converted KV cache q8_0 -> q4_0" "${LOG}" && ok "q8_0 -> q4_0" || fail "no q8_0 -> q4_0 conversion"
res="$(post /completion '{"prompt": "The cat", "n_predict": 16}')"
grep -q "converted KV cache q4_0 -> f16" "${LOG}" && ok "back to f16 on a new prompt" || fail "no restore to f16"
python3 -c 'import json,sys; t=json.loads(sys.argv[1].rsplit(" ",1)[0])["content"]; sys.exit(0 if t.strip() and all(c.isprintable() or c in "\n\t" for c in t) else 1)' "${res}" \
    && ok "readable text after the restore" || fail "text after the restore: ${res:0:200}"

echo "--strict-model"
chat='"messages": [{"role": "user", "content": "hi"}], "max_tokens": 4'
res="$(post /v1/chat/completions "{\"model\": \"tiny\", ${chat}}")"
[[ "${res}" == *' 200' ]] && ok "served id accepted" || fail "served id: ${res:0:200}"
res="$(post /v1/chat/completions "{${chat}}")"
[[ "${res}" == *' 200' ]] && ok "no model field accepted" || fail "no model field: ${res:0:200}"
res="$(post /v1/chat/completions "{\"model\": \"qwen4-35b-a3b\", ${chat}}")"
[[ "${res}" == *' 400' && "${res}" == *"serves 'tiny'"* ]] && ok "other id rejected" || fail "other id: ${res:0:200}"

[[ "${FAILED}" -eq 0 ]] || { echo "--- server log (tail)"; tail -40 "${LOG}"; }
exit "${FAILED}"
