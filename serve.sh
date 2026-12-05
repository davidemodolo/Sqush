#!/usr/bin/env bash
set -euo pipefail

# Usage: ./serve.sh [--vision] [--1bit] [--kv-static]
#   (default)    Qwen4-35B-A3B (MoE), text only, full 262k context, dynamic KV quantization
#                (f16 -> q8_0 -> q4_0); the engram table stays in RAM/SSD
#   --vision     adds the image projector (~23 GB VRAM, same context)
#   --1bit       Qwen3.8-27B UD-IQ1_S for ~8 GB VRAM: ~96k context, no MTP, no vision
#                (default after a 1-bit install)
#   --kv-static  one KV type for the whole context (KV_TYPE, default q4_0)
#
# Settings come from the environment, then config.env (written by install.sh), then the defaults:
#   HOST=127.0.0.1  PORT=8080  MODEL_DIR=./models  VARIANT=qwen4|1bit
#   HF_REPO=unsloth/Qwen4-35B-A3B-GGUF  QUANT=UD-IQ4_XS  CTX=262144  IMAGE_MAX_TOKENS=1024
#   SPEC_TYPE=none (draft-mtp fits only with CTX=131072)  N_MAX=2
#   ONEBIT_HF_REPO=unsloth/Qwen3.8-27B-GGUF  ONEBIT_QUANT=UD-IQ1_S  ONEBIT_CTX=98304
#   KV_STAGES=f16,q8_0,q4_0  KV_MARGIN=4096  KV_TYPE=q4_0  CACHE_RAM=16384 (MiB, 4096 in 1-bit mode)
#   BATCH="-b 2048 -ub 512" ("-b 512 -ub 128" in 1-bit mode)
#   ALIAS=<model id>  LLAMA_SERVER=<path>  LV=<log verbosity>

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"

load_config() {
    local file="$1" key value
    [[ -f "${file}" ]] || return 0
    while IFS='=' read -r key value; do
        [[ "${key}" =~ ^[A-Z_][A-Z0-9_]*$ ]] || continue
        [[ -n "${!key+x}" ]] || export "${key}=${value}"
    done < "${file}"
}
load_config "${SCRIPT_DIR}/config.env"

case "${VARIANT:-qwen4}" in
    qwen4|1bit) ;;
    full)
        echo "!! the Qwen3.8-27B full variant was replaced by Qwen4-35B-A3B: run ./install.sh again" >&2
        exit 1 ;;
    *) echo "!! VARIANT must be qwen4 or 1bit" >&2; exit 1 ;;
esac

VISION=0
ONEBIT=0
[[ "${VARIANT:-}" != "1bit" ]] || ONEBIT=1
DYNAMIC=1
for arg in "$@"; do
    case "${arg}" in
        --vision) VISION=1 ;;
        --1bit) ONEBIT=1 ;;
        --kv-static) DYNAMIC=0 ;;
        *) echo "unknown argument: ${arg} (usage: ./serve.sh [--vision] [--1bit] [--kv-static])" >&2; exit 1 ;;
    esac
done
if [[ "${VISION}" -eq 1 ]] && [[ "${ONEBIT}" -eq 1 ]]; then
    echo "!! --vision does not work with --1bit" >&2
    exit 1
fi

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8080}"
MODEL_DIR="${MODEL_DIR:-${SCRIPT_DIR}/models}"
N_MAX="${N_MAX:-2}"
KV_STAGES="${KV_STAGES:-f16,q8_0,q4_0}"
KV_MARGIN="${KV_MARGIN:-4096}"
KV_TYPE="${KV_TYPE:-q4_0}"
LLAMA_SERVER="${LLAMA_SERVER:-${SCRIPT_DIR}/llama.cpp/build/bin/llama-server}"

[[ "${DYNAMIC}" -eq 1 ]] || KV_STAGES=""

if [[ ! -x "${LLAMA_SERVER}" ]]; then
    echo "!! ${LLAMA_SERVER} not found, run ./build.sh first" >&2
    exit 1
fi

export LLAMA_CACHE="${MODEL_DIR}"
export LD_LIBRARY_PATH="$(dirname "${LLAMA_SERVER}"):${LD_LIBRARY_PATH:-}"
mkdir -p "${MODEL_DIR}"

free_vram_mib() {
    nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits 2>/dev/null | head -1
}

# $1: free VRAM needed in MiB, $2: what for.
warn_free_vram() {
    local free_mib
    free_mib="$(free_vram_mib)"
    if [[ -n "${free_mib}" ]] && [[ "${free_mib}" -lt "$1" ]]; then
        echo "!! WARNING: only ${free_mib} MiB of free VRAM, $2: close other GPU apps"
    fi
}

MMPROJ_ARGS=(--no-mmproj)
EXTRA_ARGS=()
if [[ "${ONEBIT}" -eq 1 ]]; then
    MODEL_NAME="Qwen3.8-27B"
    ALIAS="${ALIAS:-qwen3.8-27b-1bit}"
    HF_REPO="${ONEBIT_HF_REPO:-unsloth/Qwen3.8-27B-GGUF}"
    QUANT="${ONEBIT_QUANT:-UD-IQ1_S}"
    CTX="${ONEBIT_CTX:-98304}"
    SPEC_TYPE="none"
    BATCH="${BATCH:--b 512 -ub 128}"
    CACHE_RAM="${CACHE_RAM:-4096}"
    echo "==> 1-bit mode: ${MODEL_NAME} ${QUANT}, ctx=${CTX}, no MTP"
    # Measured: model 5497 MiB + recurrent state 150 MiB + ~22.3 KiB per token (q4_0 KV + compute).
    NEED_MIB="$(awk "BEGIN{printf \"%.0f\", 5497 + 150 + (${CTX} * 22.3 / 1024)}")"
    TOTAL_MIB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -1)"
    if [[ -n "${TOTAL_MIB}" ]] && [[ "${TOTAL_MIB}" -lt "${NEED_MIB}" ]]; then
        echo "!! the GPU has ${TOTAL_MIB} MiB of VRAM but ctx ${CTX} needs ~${NEED_MIB} MiB" >&2
        echo "!! lower it, e.g. ONEBIT_CTX=65536 ./serve.sh --1bit" >&2
        exit 1
    fi
    warn_free_vram "${NEED_MIB}" "~${NEED_MIB} needed"
else
    MODEL_NAME="Qwen4-35B-A3B"
    HF_REPO="${HF_REPO:-unsloth/Qwen4-35B-A3B-GGUF}"
    QUANT="${QUANT:-UD-IQ4_XS}"
    CTX="${CTX:-262144}"
    # MTP needs ~1.1 GB more VRAM: it does not fit at the full context.
    SPEC_TYPE="${SPEC_TYPE:-none}"
    # A larger ubatch is ~40% faster on the prompt for this MoE model.
    BATCH="${BATCH:--b 2048 -ub 512}"
    CACHE_RAM="${CACHE_RAM:-16384}"
    # The engram table (per_layer_token_embd, ~11.5 GB) is read lazily from RAM/SSD instead of VRAM.
    EXTRA_ARGS=(--lazy-mode on -ot per_layer_token_embd=CPU)
    if [[ "${VISION}" -eq 1 ]]; then
        ALIAS="${ALIAS:-qwen4-35b-a3b-vision}"
        IMAGE_MAX_TOKENS="${IMAGE_MAX_TOKENS:-1024}"
        MMPROJ="$(find "${MODEL_DIR}" -name "mmproj-${MODEL_NAME}-Q8_0.gguf" -print -quit 2>/dev/null || true)"
        [[ -n "${MMPROJ}" ]] || MMPROJ="$(find "${MODEL_DIR}" -name "mmproj-${MODEL_NAME}*.gguf" -print -quit 2>/dev/null || true)"
        if [[ -z "${MMPROJ}" ]]; then
            echo "!! --vision needs mmproj-${MODEL_NAME}-Q8_0.gguf in ${MODEL_DIR}, run ./install.sh first" >&2
            exit 1
        fi
        echo "==> mmproj: ${MMPROJ}"
        MMPROJ_ARGS=(--mmproj "${MMPROJ}" --image-min-tokens "$((IMAGE_MAX_TOKENS < 1024 ? IMAGE_MAX_TOKENS : 1024))" --image-max-tokens "${IMAGE_MAX_TOKENS}")
        # Measured at 262k with a 200k-token prompt and an image: 22.8 GB peak, encoder ~0.3 s per image.
        warn_free_vram 23300 "vision at full context needs ~22.8 GB"
    else
        ALIAS="${ALIAS:-qwen4-35b-a3b}"
        echo "==> text-only mode, the '-vision' model in opencode needs ./serve.sh --vision"
    fi
fi

SPEC_ARGS=()
if [[ "${SPEC_TYPE}" != "none" ]]; then
    SPEC_ARGS=(--spec-type "${SPEC_TYPE}" --spec-draft-n-max "${N_MAX}" -ctkd q4_0 -ctvd q4_0)
fi

if [[ -n "${KV_STAGES}" ]]; then
    # The stage conversion messages are logged at level 4.
    KV_ARGS=(--kv-stages "${KV_STAGES}" --kv-requant-margin "${KV_MARGIN}" -lv "${LV:-4}")
    echo "==> dynamic KV quantization: ${KV_STAGES} (convert when < ${KV_MARGIN} free cells)"
else
    KV_ARGS=(-ctk "${KV_TYPE}" -ctv "${KV_TYPE}")
    [[ -z "${LV:-}" ]] || KV_ARGS+=(-lv "${LV}")
    echo "==> static KV cache: ${KV_TYPE}"
fi

# A model downloaded by hand anywhere under MODEL_DIR is used as it is, otherwise -hf fetches it.
MODEL_ARGS=(-hf "${HF_REPO}:${QUANT}")
LOCAL_MODEL="$(find "${MODEL_DIR}" \( -name "${MODEL_NAME}-${QUANT}.gguf" -o -name "${MODEL_NAME}-${QUANT}-00001-of-*.gguf" \) 2>/dev/null | head -1)"
if [[ -n "${LOCAL_MODEL}" ]]; then
    MODEL_ARGS=(-m "${LOCAL_MODEL}")
    echo "==> model file: ${LOCAL_MODEL}"
fi

echo "==> ${MODEL_NAME}: ctx=${CTX}, quant=${QUANT}, speculative=${SPEC_TYPE}"
echo "==> API: http://${HOST}:${PORT}/v1 (model id: ${ALIAS})"

exec "${LLAMA_SERVER}" \
    "${MODEL_ARGS[@]}" \
    --alias "${ALIAS}" \
    --host "${HOST}" \
    --port "${PORT}" \
    -c "${CTX}" \
    "${KV_ARGS[@]}" \
    ${SPEC_ARGS[@]+"${SPEC_ARGS[@]}"} \
    -fa on \
    -ngl 99 \
    -np 1 \
    ${BATCH} \
    --reasoning auto \
    --kv-unified \
    --metrics \
    --cache-ram "${CACHE_RAM}" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
    "${MMPROJ_ARGS[@]}"
