# Helpers for the script tests: a sandbox copy of the repo scripts with fake models and tools.
# shellcheck shell=bash
# shellcheck disable=SC2034  # FAILED, OUT and RC are read by the test scripts

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
FAILED=0

# Creates $SANDBOX with copies of the scripts, fake model files, a fake llama-server that prints
# its arguments one per line, and a bin/ dir for fake tools (put first in PATH).
make_sandbox() {
    SANDBOX="$(mktemp -d)"
    cp "${REPO_DIR}/serve.sh" "${REPO_DIR}/install.sh" "${SANDBOX}/"
    mkdir -p "${SANDBOX}/bin" "${SANDBOX}/models/qwen4" "${SANDBOX}/models/1bit"
    : > "${SANDBOX}/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
    : > "${SANDBOX}/models/qwen4/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
    truncate -s 2M "${SANDBOX}/models/qwen4/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
    : > "${SANDBOX}/models/1bit/Qwen3.8-27B-UD-IQ1_S.gguf"
    cat > "${SANDBOX}/bin/llama-server" <<'EOF'
#!/usr/bin/env bash
printf '%s\n' "$@"
EOF
    # No GPU unless a test sets FAKE_VRAM_TOTAL / FAKE_VRAM_FREE (MiB).
    cat > "${SANDBOX}/bin/nvidia-smi" <<'EOF'
#!/usr/bin/env bash
case "$*" in
    *memory.total*) [[ -z "${FAKE_VRAM_TOTAL:-}" ]] || echo "${FAKE_VRAM_TOTAL}" ;;
    *memory.free*) [[ -z "${FAKE_VRAM_FREE:-}" ]] || echo "${FAKE_VRAM_FREE}" ;;
esac
[[ -n "${FAKE_VRAM_TOTAL:-}" ]]
EOF
    chmod +x "${SANDBOX}/bin/"*
}

drop_sandbox() {
    rm -rf "${SANDBOX}"
}

# Runs serve.sh in the sandbox with a clean environment plus the given VAR=value words,
# then the serve.sh arguments after "--". Output in $OUT, exit code in $RC.
run_serve() {
    local envs=()
    while [[ $# -gt 0 && "$1" != "--" ]]; do envs+=("$1"); shift; done
    [[ $# -eq 0 ]] || shift
    set +e
    OUT="$(env -i PATH="${SANDBOX}/bin:/usr/bin:/bin" HOME="${SANDBOX}" \
        LLAMA_SERVER="${SANDBOX}/bin/llama-server" MODEL_DIR="${SANDBOX}/models" \
        ${envs[@]+"${envs[@]}"} bash "${SANDBOX}/serve.sh" "$@" 2>&1)"
    RC=$?
    set -e
}

ok() { echo "  ok   $1"; }
fail() { echo "  FAIL $1"; FAILED=1; }

# has_args a b ...: the fake llama-server got these arguments in a row.
has_args() {
    local want=("$@") i=0 lines
    mapfile -t lines <<< "${OUT}"
    for ((i = 0; i < ${#lines[@]}; i++)); do
        local j match=1
        for ((j = 0; j < ${#want[@]}; j++)); do
            [[ "${lines[i + j]:-}" == "${want[j]}" ]] || { match=0; break; }
        done
        [[ "${match}" -eq 0 ]] || return 0
    done
    return 1
}

expect_args() { if has_args "$@"; then ok "args: $*"; else fail "args: $* (missing)"; fi; }
expect_no_args() { if has_args "$@"; then fail "args: $* (unexpected)"; else ok "no args: $*"; fi; }
expect_rc() { if [[ "${RC}" -eq "$1" ]]; then ok "exit code $1"; else fail "exit code ${RC}, expected $1"; echo "${OUT}" | sed 's/^/       /'; fi; }
expect_out() { if grep -qF -- "$1" <<< "${OUT}"; then ok "output: $1"; else fail "output: $1 (missing)"; fi; }
