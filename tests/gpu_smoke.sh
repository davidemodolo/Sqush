#!/usr/bin/env bash
# Manual test on a machine with the GPU and the models: starts ./serve.sh with the given arguments
# on a spare port and checks the real server. Run it before a release, for each mode you touched:
#   tests/gpu_smoke.sh               # Qwen4 + vision + MTP
#   tests/gpu_smoke.sh --no-vision
#   tests/gpu_smoke.sh --1bit        # the ~8 GB pipeline
#   LONG=1 tests/gpu_smoke.sh        # also a ~200k-token prompt: KV stages, MTP suspension, recall
# Stops the server it started at the end. PORT=18080 by default.
set -euo pipefail
REPO_DIR="$(cd "$(dirname "$0")/.." && pwd)"
export PORT="${PORT:-18080}"
HOST="http://127.0.0.1:${PORT}"
LOG="$(mktemp --suffix=.log)"
FAILED=0
ok() { echo "  ok   $1"; }
fail() { echo "  FAIL $1"; FAILED=1; }

if curl -sf "${HOST}/health" >/dev/null 2>&1; then
    echo "something already answers on port ${PORT}: stop it or set PORT"; exit 1
fi

VISION=1 ID=qwen4-35b-a3b OTHER=qwen3.8-27b-1bit
for arg in "$@"; do
    case "${arg}" in
        --no-vision) VISION=0 ;;
        --1bit) VISION=0 ID=qwen3.8-27b-1bit OTHER=qwen4-35b-a3b ;;
    esac
done
if grep -qx "VARIANT=1bit" "${REPO_DIR}/config.env" 2>/dev/null && [[ " $* " != *" --1bit "* ]]; then
    VISION=0 ID=qwen3.8-27b-1bit OTHER=qwen4-35b-a3b
fi

echo "==> ./serve.sh $*  (log: ${LOG})"
"${REPO_DIR}/serve.sh" "$@" > "${LOG}" 2>&1 &
PID=$!
trap 'kill ${PID} 2>/dev/null || true; wait ${PID} 2>/dev/null || true' EXIT
for _ in $(seq 600); do
    curl -sf "${HOST}/health" >/dev/null 2>&1 && break
    kill -0 "${PID}" 2>/dev/null || { tail -30 "${LOG}"; echo "serve.sh exited"; exit 1; }
    sleep 1
done
curl -sf "${HOST}/health" >/dev/null || { echo "the server did not start in 10 minutes"; exit 1; }

python3 - "${HOST}" "${ID}" "${OTHER}" "${VISION}" <<'EOF' || FAILED=1
import base64, json, struct, sys, urllib.error, urllib.request, zlib

host, model_id, other, vision = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4] == "1"
failed = False

def check(cond, what):
    global failed
    print(("  ok   " if cond else "  FAIL ") + what)
    failed |= not cond

def chat(content, model=model_id, max_tokens=64):
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": max_tokens,
            "temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
    if model:
        body["model"] = model
    req = urllib.request.Request(host + "/v1/chat/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=600))
        return 200, r["choices"][0]["message"].get("content") or ""
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()

def png(rgb, size=64):
    row = b"\x00" + bytes(rgb) * size
    chunk = lambda t, d: struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d))
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(row * size)) + chunk(b"IEND", b""))

models = [m["id"] for m in json.load(urllib.request.urlopen(host + "/v1/models"))["data"]]
check(models == [model_id], f"/v1/models lists only {model_id} (got {models})")
code, text = chat("What is 17 + 25? Answer with the number only.")
check(code == 200 and "42" in text, f"answers a question ({text.strip()[:40]!r})")
code, text = chat("hi", model=other)
check(code == 400 and model_id in text, f"rejects the model id {other}")
image = [{"type": "text", "text": "What color is this image? One word."},
         {"type": "image_url", "image_url": {"url": "data:image/png;base64," + base64.b64encode(png((220, 20, 20))).decode()}}]
code, text = chat(image)
if vision:
    check(code == 200 and "red" in text.lower(), f"sees a red image ({text.strip()[:40]!r})")
else:
    check(code != 200, "refuses images in text-only mode")
sys.exit(1 if failed else 0)
EOF

if [[ "${LONG:-0}" == "1" ]]; then
    # ~360 tokens per rep: ~200k tokens for Qwen4, ~83k for the 96k-context 1-bit model.
    REPS=560
    [[ "${ID}" != "qwen3.8-27b-1bit" ]] || REPS=230
    echo "==> long prompt (${REPS} reps, a few minutes)"
    if python3 "${REPO_DIR}/bench/needle_test.py" --host "${HOST}" --reps "${REPS}"; then
        ok "recall of a key at the start of the long prompt"
    else
        fail "recall of a key at the start of the long prompt"
    fi
    grep -q "converted KV cache q8_0 -> q4_0" "${LOG}" && ok "KV reached q4_0" || fail "no q4_0 conversion"
    if [[ "${ID}" == "qwen4-35b-a3b" && " $* " != *" --kv-static "* ]]; then
        grep -q "speculative decoding suspended" "${LOG}" && ok "MTP suspended in q4_0" || fail "MTP not suspended"
    fi
fi

PEAK="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 || true)"
[[ -z "${PEAK}" ]] || echo "==> VRAM used now: ${PEAK} MiB"
[[ "${FAILED}" -eq 0 ]] && echo "==> all good" || echo "==> FAILED (server log: ${LOG})"
exit "${FAILED}"
