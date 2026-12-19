#!/usr/bin/env bash
# serve.sh builds the right llama-server command for every mode (no GPU or model needed).
set -euo pipefail
source "$(dirname "$0")/lib.sh"
make_sandbox
trap drop_sandbox EXIT

echo "default: Qwen4 + vision + MTP, dynamic KV, full context"
run_serve --
expect_rc 0
expect_args --alias qwen4-35b-a3b
expect_args --strict-model
expect_args -c 262144
expect_args --kv-stages f16,q8_0,q4_0
expect_args --spec-type draft-mtp
expect_args --spec-suspend-last-stage
expect_args --spec-draft-n-ubatch 32
expect_args --mmproj "${SANDBOX}/models/qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
expect_args -ot per_layer_token_embd=CPU
expect_args -m "${SANDBOX}/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"

echo "--no-vision"
run_serve -- --no-vision
expect_rc 0
expect_args --alias qwen4-35b-a3b
expect_args --no-mmproj
expect_no_args --mmproj
expect_args --spec-type draft-mtp

echo "--kv-static: q4_0 cache, no MTP"
run_serve -- --kv-static
expect_rc 0
expect_args -ctk q4_0
expect_no_args --kv-stages f16,q8_0,q4_0
expect_no_args --spec-type draft-mtp
expect_args --mmproj "${SANDBOX}/models/qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf"

echo "--1bit: the ~8 GB pipeline"
run_serve -- --1bit
expect_rc 0
expect_args --alias qwen3.8-27b-1bit
expect_args --strict-model
expect_args -m "${SANDBOX}/models/1bit/Qwen3.8-27B-UD-IQ1_S.gguf"
expect_args -c 98304
expect_args --kv-stages f16,q8_0,q4_0
expect_args --no-mmproj
expect_args -b 512
expect_args --cache-ram 4096
expect_no_args --spec-type draft-mtp

echo "VARIANT=1bit (after a 1-bit install) is the same as --1bit"
run_serve VARIANT=1bit --
expect_rc 0
expect_args --alias qwen3.8-27b-1bit

echo "1-bit on an 8 GB GPU fits, on a 6 GB GPU it stops with a hint"
run_serve FAKE_VRAM_TOTAL=8192 FAKE_VRAM_FREE=8000 -- --1bit
expect_rc 0
run_serve FAKE_VRAM_TOTAL=6144 FAKE_VRAM_FREE=6000 -- --1bit
expect_rc 1
expect_out "ONEBIT_CTX=65536"

echo "config.env is read, the environment wins"
printf 'PORT=9001\nCTX=131072\n' > "${SANDBOX}/config.env"
run_serve PORT=9002 --
expect_args --port 9002
expect_args -c 131072
rm "${SANDBOX}/config.env"

echo "vision without the projector fails with a hint"
mv "${SANDBOX}/models/qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf" "${SANDBOX}/mmproj.bak"
run_serve --
expect_rc 1
expect_out "--no-vision"
mv "${SANDBOX}/mmproj.bak" "${SANDBOX}/models/qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf"

echo "bad input"
run_serve -- --bogus
expect_rc 1
run_serve VARIANT=full --
expect_rc 1
expect_out "install.sh"

exit "${FAILED}"
