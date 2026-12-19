#!/usr/bin/env bash
# install.sh, non-interactive, with the models already there and no build: config.env and the
# opencode registration (one model id per variant, other providers and settings untouched).
set -euo pipefail
source "$(dirname "$0")/lib.sh"
make_sandbox
trap drop_sandbox EXIT
command -v jq >/dev/null || { echo "jq is needed"; exit 1; }

printf '#!/usr/bin/env bash\necho "fake llama $*"\n' > "${SANDBOX}/bin/llama"
chmod +x "${SANDBOX}/bin/llama"
CFG="${SANDBOX}/opencode.json"
cat > "${CFG}" <<'JSON'
{
  "theme": "dark",
  "provider": {
    "other": {"models": {"x": {}}},
    "sqush": {"options": {"baseURL": "http://old/v1"},
              "models": {"qwen3.8-27b": {}, "qwen4-35b-a3b-vision": {}, "qwen4-35b-a3b": {}}}
  }
}
JSON

# shellcheck disable=SC2034  # OUT and RC are read by lib.sh
run_install() {
    set +e
    OUT="$(env -i PATH="${SANDBOX}/bin:/usr/bin:/bin" HOME="${SANDBOX}" MODEL_DIR="${SANDBOX}/models" \
        OPENCODE_CONFIG="${CFG}" SKIP_BUILD=1 PORT=8123 "$@" bash "${SANDBOX}/install.sh" < /dev/null 2>&1)"
    RC=$?
    set -e
}
expect_jq() {
    local got
    got="$(jq -c "$1" "${CFG}")"
    if [[ "${got}" == "$2" ]]; then ok "opencode $1 = $2"; else fail "opencode $1 = ${got}, expected $2"; fi
}

echo "qwen4 install"
run_install VARIANT=qwen4
expect_rc 0
expect_jq '.provider.sqush.models | keys' '["qwen4-35b-a3b"]'
expect_jq '.provider.sqush.models["qwen4-35b-a3b"].modalities.input' '["text","image"]'
expect_jq '.provider.sqush.models["qwen4-35b-a3b"].limit.context' '262144'
expect_jq '.provider.sqush.options.baseURL' '"http://127.0.0.1:8123/v1"'
expect_jq '.provider.other' '{"models":{"x":{}}}'
expect_jq '.theme' '"dark"'
if grep -qx "VARIANT=qwen4" "${SANDBOX}/config.env" && grep -qx "PORT=8123" "${SANDBOX}/config.env"; then
    ok "config.env"; else fail "config.env: $(cat "${SANDBOX}/config.env")"; fi

echo "switch to 1bit"
run_install VARIANT=1bit
expect_rc 0
expect_jq '.provider.sqush.models | keys' '["qwen3.8-27b-1bit"]'
expect_jq '.provider.sqush.models["qwen3.8-27b-1bit"].modalities.input' '["text"]'
expect_jq '.provider.sqush.models["qwen3.8-27b-1bit"].limit.context' '98304'
grep -qx "VARIANT=1bit" "${SANDBOX}/config.env" && ok "config.env VARIANT=1bit" || fail "config.env VARIANT"

echo "serve.sh picks the installed variant from config.env"
run_serve --
expect_args --alias qwen3.8-27b-1bit

echo "a fresh opencode config is created"
rm "${CFG}"
run_install VARIANT=qwen4
expect_rc 0
expect_jq '.provider.sqush.models | keys' '["qwen4-35b-a3b"]'

echo "bad variant"
run_install VARIANT=nope
expect_rc 1

exit "${FAILED}"
