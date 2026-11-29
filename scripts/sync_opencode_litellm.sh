#!/usr/bin/env bash
set -euo pipefail

# Syncs models hosted on a LiteLLM Proxy into an OpenCode config file's
# providers.<provider_id> block (creating the provider if it does not exist).

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ENV_FILE="${SCRIPT_DIR}/../LocalLLMManager/.env"
ENV_FILE_EXPLICIT=0

PROVIDER_ID="local-litellm"
PROVIDER_NAME="Local LiteLLM"
PROXY_URL="${LITELLM_PROXY_URL:-}"
API_KEY="${LITELLM_MASTER_KEY:-}"
CONFIG_PATH="${OPENCODE_CONFIG:-}"
DEFAULT_CONTEXT=131000
DEFAULT_OUTPUT=8192
DRY_RUN=0
VERBOSE=0

log_debug() {
    if [[ "$VERBOSE" -eq 1 ]]; then
        echo "[DEBUG] $*"
    fi
}

mask_key() {
    local k="$1"
    if [[ -z "$k" ]]; then
        echo "(none)"
    elif [[ ${#k} -le 10 ]]; then
        echo "****"
    else
        echo "${k:0:7}...${k: -4}"
    fi
}

usage() {
    cat <<EOF
Usage: $(basename "$0") [options]

Queries a LiteLLM Proxy with curl and updates the 'models' section of a
provider in OpenCode's config file (creating the provider if missing).

Options:
  -e, --env-file PATH    Path to .env file to read proxy URL/port/key from
                         (default: ${ENV_FILE})
  -u, --url URL          LiteLLM Proxy base URL (e.g. http://127.0.0.1:4000)
                         Overrides LITELLM_PROXY_URL and .env
  -k, --api-key KEY      LiteLLM API / Master key
                         Overrides LITELLM_MASTER_KEY and .env
  -c, --config PATH      Path to OpenCode config file
                         Defaults to \$XDG_CONFIG_HOME/opencode/opencode.json(c) or ~/.config/opencode/opencode.json(c)
  -p, --provider ID      Provider ID in OpenCode config (default: local-litellm)
  -n, --name NAME        Display name if creating the provider (default: "Local LiteLLM")
      --context TOKENS   Default context limit for new models (default: 32768)
      --output TOKENS    Default output limit for new models (default: 8192)
      --dry-run          Print the updated provider block without modifying the config file
  -v, --verbose, --debug Print detailed debug output (resolved URLs, .env values, detected models)
  -h, --help             Show this help message
EOF
}

URL_SOURCE=""
KEY_SOURCE=""
[[ -n "$PROXY_URL" ]] && URL_SOURCE="environment (LITELLM_PROXY_URL)"
[[ -n "$API_KEY" ]] && KEY_SOURCE="environment (LITELLM_MASTER_KEY)"

while [[ $# -gt 0 ]]; do
    case "$1" in
        -e|--env-file) ENV_FILE="$2"; ENV_FILE_EXPLICIT=1; shift 2 ;;
        -u|--url)      PROXY_URL="$2"; URL_SOURCE="--url flag"; shift 2 ;;
        -k|--api-key)  API_KEY="$2"; KEY_SOURCE="--api-key flag"; shift 2 ;;
        -c|--config)   CONFIG_PATH="$2"; shift 2 ;;
        -p|--provider) PROVIDER_ID="$2"; shift 2 ;;
        -n|--name)     PROVIDER_NAME="$2"; shift 2 ;;
        --context)     DEFAULT_CONTEXT="$2"; shift 2 ;;
        --output)      DEFAULT_OUTPUT="$2"; shift 2 ;;
        --dry-run)     DRY_RUN=1; shift ;;
        -v|--verbose|--debug) VERBOSE=1; shift ;;
        -h|--help)     usage; exit 0 ;;
        *)
            echo "Error: Unknown option: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
done

if [[ "$ENV_FILE_EXPLICIT" -eq 1 && ! -f "$ENV_FILE" ]]; then
    echo "Error: Specified .env file does not exist: ${ENV_FILE}" >&2
    exit 1
fi

# Helper to read a key from a .env file if present
read_env_var() {
    local key="$1"
    local env_file="$2"
    if [[ -f "$env_file" ]]; then
        (grep -E "^[[:space:]]*${key}=" "$env_file" || true) | tail -n 1 | cut -d '=' -f 2- | tr -d '\r' | sed -e 's/^["'\'']//' -e 's/["'\'']$//'
    fi
}

if [[ -f "$ENV_FILE" ]]; then
    log_debug "Using .env file: ${ENV_FILE}"
else
    log_debug "Default .env file not found (skipping): ${ENV_FILE}"
fi

# Fill missing URL / API key from .env if available
if [[ -z "$PROXY_URL" ]]; then
    ENV_URL="$(read_env_var "LITELLM_PROXY_URL" "$ENV_FILE")"
    if [[ -n "$ENV_URL" ]]; then
        PROXY_URL="$ENV_URL"
        URL_SOURCE="${ENV_FILE} (LITELLM_PROXY_URL)"
    else
        ENV_PORT="$(read_env_var "PROXY_PORT" "$ENV_FILE")"
        if [[ -n "$ENV_PORT" ]]; then
            PROXY_URL="http://127.0.0.1:${ENV_PORT}"
            URL_SOURCE="${ENV_FILE} (PROXY_PORT=${ENV_PORT})"
        else
            PROXY_URL="http://127.0.0.1:4000"
            URL_SOURCE="default"
        fi
    fi
fi

if [[ -z "$API_KEY" ]]; then
    API_KEY="$(read_env_var "LITELLM_MASTER_KEY" "$ENV_FILE")"
    if [[ -n "$API_KEY" ]]; then
        KEY_SOURCE="${ENV_FILE} (LITELLM_MASTER_KEY)"
    else
        KEY_SOURCE="none"
    fi
fi

# Strip trailing slash and optional /v1 suffix so we can build endpoints cleanly
PROXY_URL="${PROXY_URL%/}"
PROXY_URL="${PROXY_URL%/v1}"

# Resolve OpenCode config path
if [[ -z "$CONFIG_PATH" ]]; then
    XDG_DIR="${XDG_CONFIG_HOME:-$HOME/.config}/opencode"
    if [[ -f "${XDG_DIR}/opencode.jsonc" ]]; then
        CONFIG_PATH="${XDG_DIR}/opencode.jsonc"
    elif [[ -f "${XDG_DIR}/opencode.json" ]]; then
        CONFIG_PATH="${XDG_DIR}/opencode.json"
    else
        CONFIG_PATH="${XDG_DIR}/opencode.json"
    fi
fi

log_debug "Resolved Proxy URL: ${PROXY_URL} (source: ${URL_SOURCE})"
log_debug "Resolved API Key:   $(mask_key "$API_KEY") (source: ${KEY_SOURCE})"
log_debug "Target Config:      ${CONFIG_PATH} (exists: $([[ -f "$CONFIG_PATH" ]] && echo yes || echo no))"
log_debug "Provider ID/Name:   ${PROVIDER_ID} / ${PROVIDER_NAME}"
log_debug "Default Limits:     context=${DEFAULT_CONTEXT}, output=${DEFAULT_OUTPUT}"

# Query LiteLLM Proxy via curl (/v1/models is standard OpenAI; /model/info adds metadata if available)
CURL_AUTH=()
if [[ -n "$API_KEY" ]]; then
    CURL_AUTH=(-H "Authorization: Bearer ${API_KEY}")
fi

echo "Querying LiteLLM Proxy at ${PROXY_URL}..."
log_debug "GET ${PROXY_URL}/v1/models"
MODELS_JSON=""
if MODELS_JSON="$(curl -fsS --max-time 10 "${CURL_AUTH[@]}" "${PROXY_URL}/v1/models" 2>/dev/null)"; then
    log_debug "/v1/models response: ${MODELS_JSON}"
else
    echo "Error: Failed to query ${PROXY_URL}/v1/models. Is LiteLLM Proxy running and is the API key valid?" >&2
    exit 1
fi

# Best-effort fetch of /model/info for context limits if master key has access
log_debug "GET ${PROXY_URL}/model/info"
if MODEL_INFO_JSON="$(curl -fsS --max-time 10 "${CURL_AUTH[@]}" "${PROXY_URL}/model/info" 2>/dev/null)"; then
    log_debug "/model/info fetched successfully (${#MODEL_INFO_JSON} bytes)"
else
    log_debug "/model/info unavailable or unauthorized; falling back to default limits"
    MODEL_INFO_JSON='{"data":[]}'
fi

# Patch OpenCode config using Python (handles JSONC comments & trailing commas safely)
MODELS_JSON="$MODELS_JSON" MODEL_INFO_JSON="$MODEL_INFO_JSON" VERBOSE="$VERBOSE" \
python3 - "$CONFIG_PATH" "$PROVIDER_ID" "$PROVIDER_NAME" "${PROXY_URL}/v1" "$API_KEY" "$DEFAULT_CONTEXT" "$DEFAULT_OUTPUT" "$DRY_RUN" <<'PYEOF'
import json
import os
import re
import sys

config_path = sys.argv[1]
provider_id = sys.argv[2]
provider_name = sys.argv[3]
base_url = sys.argv[4]
api_key = sys.argv[5]
default_ctx = int(sys.argv[6])
default_out = int(sys.argv[7])
dry_run = sys.argv[8] == "1"
verbose = os.environ.get("VERBOSE") == "1"


def debug(msg: str) -> None:
    if verbose:
        print(f"[DEBUG] {msg}")

models_payload = json.loads(os.environ["MODELS_JSON"])
model_info_payload = json.loads(os.environ["MODEL_INFO_JSON"])


def strip_jsonc(text: str) -> str:
    """Remove // and /* */ comments and trailing commas while preserving strings."""
    out = []
    i, n = 0, len(text)
    in_str = False
    escape = False
    while i < n:
        ch = text[i]
        if in_str:
            out.append(ch)
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            i += 1
        else:
            if ch == '"':
                in_str = True
                out.append(ch)
                i += 1
            elif ch == "/" and i + 1 < n and text[i + 1] == "/":
                i += 2
                while i < n and text[i] != "\n":
                    i += 1
            elif ch == "/" and i + 1 < n and text[i + 1] == "*":
                i += 2
                while i + 1 < n and not (text[i] == "*" and text[i + 1] == "/"):
                    i += 1
                i += 2
            else:
                out.append(ch)
                i += 1
    cleaned = "".join(out)
    cleaned = re.sub(r",(\s*[}\]])", r"\1", cleaned)
    return cleaned


# Build lookup of extra metadata from /model/info
info_by_name = {}
for item in model_info_payload.get("data", []):
    m_name = item.get("model_name")
    if m_name:
        info_by_name[m_name] = item.get("model_info") or {}

# Collect unique model IDs from /v1/models
discovered_ids = []
seen = set()
for item in models_payload.get("data", []):
    mid = item.get("id")
    if mid and mid not in seen:
        seen.add(mid)
        discovered_ids.append(mid)

# Load existing OpenCode config or start fresh
if os.path.exists(config_path):
    with open(config_path, "r", encoding="utf-8") as f:
        raw = f.read().strip()
    config = json.loads(strip_jsonc(raw)) if raw else {}
else:
    config = {}

if "$schema" not in config:
    config["$schema"] = "https://opencode.ai/config.json"

providers = config.setdefault("providers", {})
existing_provider = providers.get(provider_id)

if not isinstance(existing_provider, dict):
    provider = {
        "name": provider_name,
        "package": "@opencode/ai/providers/openai-compatible",
        "settings": {
            "baseURL": base_url,
        },
        "models": {},
    }
    if api_key:
        provider["settings"]["apiKey"] = api_key
    providers[provider_id] = provider
    action = "Created"
else:
    provider = existing_provider
    provider.setdefault("name", provider_name)
    provider.setdefault("package", "@opencode/ai/providers/openai-compatible")
    settings = provider.setdefault("settings", {})
    settings["baseURL"] = base_url
    if api_key:
        settings["apiKey"] = api_key
    action = "Updated"

existing_models = provider.get("models") if isinstance(provider.get("models"), dict) else {}
new_models = {}

debug(f"Detected {len(discovered_ids)} model(s) from proxy: {discovered_ids}")

for mid in discovered_ids:
    if mid in existing_models and isinstance(existing_models[mid], dict):
        # Preserve any user-customized limits/capabilities for already-known models
        new_models[mid] = existing_models[mid]
        debug(f"  Model '{mid}': preserved existing config entry")
    else:
        mi = info_by_name.get(mid, {})
        ctx_limit = mi.get("max_input_tokens") or mi.get("max_tokens") or default_ctx
        out_limit = mi.get("max_output_tokens") or default_out
        new_models[mid] = {
            "name": mid,
            "limit": {
                "context": int(ctx_limit),
                "output": int(out_limit),
            },
        }
        src = "/model/info" if (mi.get("max_input_tokens") or mi.get("max_tokens")) else "defaults"
        debug(f"  Model '{mid}': added (context={ctx_limit}, output={out_limit}, source={src})")

removed_ids = [mid for mid in existing_models if mid not in new_models]
if removed_ids:
    debug(f"Removed {len(removed_ids)} stale model(s) no longer on proxy: {removed_ids}")

provider["models"] = new_models

if dry_run:
    print(f"[DRY RUN] {action} provider '{provider_id}' in {config_path}:")
    print(json.dumps({provider_id: provider}, indent=2))
else:
    os.makedirs(os.path.dirname(os.path.abspath(config_path)), exist_ok=True)
    if os.path.exists(config_path):
        backup_path = config_path + ".bak"
        with open(config_path, "rb") as src, open(backup_path, "wb") as dst:
            dst.write(src.read())
    with open(config_path, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)
        f.write("\n")
    print(f"{action} provider '{provider_id}' in {config_path} with {len(new_models)} model(s):")
    for mid in discovered_ids:
        print(f"  - {provider_id}/{mid}")
PYEOF
