import logging
import os
import re
import secrets
import shlex

from dotenv import load_dotenv

logger = logging.getLogger(__name__)

APP_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_MODEL_DIR = os.path.join(APP_DIR, "models")
DATABASE_FILE = os.path.join(APP_DIR, "models.db")

STARTING_PORT = 8100
MULTI_PART_REGEX = re.compile(r"\d{5}-of-\d{5}.gguf$")

FORBIDDEN_FLAGS = {
    "-m", "--model", "-mu", "--model-url",
    "-dr", "--docker-repo",
    "-hf", "-hfr", "--hf-repo",
    "-hfd", "-hfrd", "--hf-repo-draft",
    "-hff", "--hf-file",
    "-hfv", "-hfrv", "--hf-repo-v",
    "-hffv", "--hf-file-v",
    "--log-disable", "--log-file",
    "--host", "--port", "--api-prefix", "--no-webui",
    "-a", "--alias",
}


def _restrict_env_permissions(env_path: str) -> None:
    """Restricts .env file permissions to owner read/write (0o600) on POSIX systems."""
    if os.name == "posix" and os.path.exists(env_path):
        try:
            os.chmod(env_path, 0o600)
        except OSError as e:
            print(f"WARNING: Could not set permissions on {env_path}: {e}")


def check_default_env(app_dir: str = APP_DIR) -> None:
    """Creates a default .env file if one does not already exist."""
    env_path = os.path.join(os.path.abspath(app_dir), ".env")

    if not os.path.exists(env_path):
        default_env_content = (
            "# --- LocalLLMManager Environment Variables ---\n\n"
            "# Path to llama-server executable\n"
            "# LLAMA_BIN_PATH=\n\n"
            "# Flask session secret key (auto-generated on first run)\n"
            f"APP_SECRET_KEY={secrets.token_hex(32)}\n\n"
            "# Host for the main web application\n"
            "# Default: 0.0.0.0 (listens on all available network interfaces)\n"
            "APP_HOST=0.0.0.0\n\n"
            "# Port for the main web application\n"
            "# Default: 5001\n"
            "APP_PORT=5001\n\n"
            "# Enable/disable Flask debug mode\n"
            "# Default: false\n"
            "APP_DEBUG=false\n\n"
            "# Enable/disable verbose (DEBUG level) logging\n"
            "# Default: false\n"
            "APP_VERBOSE=false\n\n"
            "# Host for the OpenAI-compatible LiteLLM proxy server\n"
            "# Default: 0.0.0.0\n"
            "PROXY_HOST=0.0.0.0\n\n"
            "# Port for the OpenAI-compatible LiteLLM proxy server\n"
            "# Default: 4000\n"
            "PROXY_PORT=4000\n\n"
            "# --- LiteLLM Proxy Configuration ---\n"
            "# Whether LocalLLMManager starts/stops LiteLLM Proxy via Docker (default: true)\n"
            "# Set to false to connect to an existing, unmanaged LiteLLM Proxy instance\n"
            "LITELLM_MANAGED=true\n\n"
            "# External LiteLLM Proxy URL (only needed when LITELLM_MANAGED=false)\n"
            "# Example: http://127.0.0.1:4000\n"
            "# LITELLM_PROXY_URL=\n\n"
            "# Master key and salt key for LiteLLM Proxy (auto-generated on first run)\n"
            f"LITELLM_MASTER_KEY=sk-llm-{secrets.token_hex(16)}\n"
            f"LITELLM_SALT_KEY=sk-salt-{secrets.token_hex(16)}\n\n"
            "# Optional override for how LiteLLM reaches local llama-server instances\n"
            "# Defaults to host.docker.internal when LITELLM_MANAGED=true, or 127.0.0.1 when false\n"
            "# LITELLM_LOCAL_NODE_HOST=\n\n"
            "# Directory to store downloaded GGUF models\n"
            "# Default: (path to LocalLLMManager/models)\n"
            "# You can override this with an absolute path if you like:\n"
            "# MODEL_DIR=\n\n"
            "# --- Multi-Node Cluster Configuration ---\n"
            "# Whether to include the local machine as Node 0 (default: true)\n"
            "# USE_LOCAL_NODE=true\n\n"
            "# Space-separated lists of hostnames, usernames, and SSH keyfiles\n"
            "# NODE_HOSTNAMES=\n"
            "# NODE_USERNAMES=\n"
            "# NODE_KEYFILES=\n\n"
            "# Space-separated lists matching NODE_HOSTNAMES for directories and bin paths on remote nodes\n"
            "# REMOTE_MODEL_DIRS=\n"
            "# REMOTE_LLAMA_BIN_PATHS=\n"
        )
        try:
            with open(env_path, "w") as f:
                f.write(default_env_content)
            _restrict_env_permissions(env_path)
            print(f"INFO: No .env file found. Created a default .env file at {env_path}")
        except Exception as e:
            print(f"WARNING: Failed to create default .env file at {env_path}: {e}")


def ensure_env_secrets(app_dir: str = APP_DIR) -> None:
    """Ensures APP_SECRET_KEY, LITELLM_MASTER_KEY, and LITELLM_SALT_KEY exist in .env."""
    env_path = os.path.join(os.path.abspath(app_dir), ".env")
    if not os.path.exists(env_path):
        return

    try:
        with open(env_path, "r") as f:
            content = f.read()

        additions = []
        if not re.search(r"^\s*APP_SECRET_KEY\s*=", content, re.MULTILINE):
            additions.append(f"APP_SECRET_KEY={secrets.token_hex(32)}")
        if not re.search(r"^\s*LITELLM_MASTER_KEY\s*=", content, re.MULTILINE):
            additions.append(f"LITELLM_MASTER_KEY=sk-llm-{secrets.token_hex(16)}")
        if not re.search(r"^\s*LITELLM_SALT_KEY\s*=", content, re.MULTILINE):
            additions.append(f"LITELLM_SALT_KEY=sk-salt-{secrets.token_hex(16)}")

        if additions:
            prefix = "\n\n# --- Auto-generated Secrets ---\n"
            with open(env_path, "a") as f:
                f.write(prefix + "\n".join(additions) + "\n")
            print(f"INFO: Added auto-generated secret(s) to {env_path}")

        _restrict_env_permissions(env_path)
    except Exception as e:
        print(f"WARNING: Failed to ensure secrets in {env_path}: {e}")


def init_env(app_dir: str = APP_DIR) -> None:
    """Ensures default .env and required secrets exist, then loads .env into os.environ."""
    check_default_env(app_dir)
    ensure_env_secrets(app_dir)
    load_dotenv(os.path.join(os.path.abspath(app_dir), ".env"))


def parse_space_separated_env(var_name: str) -> list[str]:
    val = os.getenv(var_name, "").strip()
    if not val:
        return []
    try:
        return shlex.split(val)
    except ValueError as e:
        logger.warning(f"Error parsing environment variable {var_name}: {e}")
        return val.split()


def load_nodes_config(
    model_dir: str = DEFAULT_MODEL_DIR,
    llama_bin_path: str = "",
    use_local_node_flag: bool | None = None,
) -> list[dict]:
    """
    Parses and returns the configured list of nodes.
    A node is a dict with keys: id, host, username, keyfile, model_dir, llama_bin_path, is_local.
    """
    nodes = []

    if use_local_node_flag is not None:
        use_local = use_local_node_flag
    else:
        env_val = os.getenv("USE_LOCAL_NODE", "true").lower()
        use_local = env_val in ("true", "1", "yes")

    if use_local:
        nodes.append({
            "id": 0,
            "host": "localhost",
            "username": "",
            "keyfile": "",
            "model_dir": model_dir,
            "llama_bin_path": llama_bin_path,
            "is_local": True,
        })

    hostnames = parse_space_separated_env("NODE_HOSTNAMES")
    usernames = parse_space_separated_env("NODE_USERNAMES")
    keyfiles = parse_space_separated_env("NODE_KEYFILES")
    model_dirs = parse_space_separated_env("REMOTE_MODEL_DIRS")
    llama_bin_paths = parse_space_separated_env("REMOTE_LLAMA_BIN_PATHS")

    num_remotes = len(hostnames)
    if not (
        len(usernames) == num_remotes
        and len(keyfiles) == num_remotes
        and len(model_dirs) == num_remotes
        and len(llama_bin_paths) == num_remotes
    ):
        logger.error(
            f"Inconsistent remote nodes configuration. Hostnames: {len(hostnames)}, "
            f"Usernames: {len(usernames)}, Keyfiles: {len(keyfiles)}, "
            f"Model dirs: {len(model_dirs)}, Bin paths: {len(llama_bin_paths)}"
        )

    for i in range(num_remotes):
        nodes.append({
            "id": len(nodes),
            "host": hostnames[i],
            "username": usernames[i] if i < len(usernames) else "",
            "keyfile": keyfiles[i] if i < len(keyfiles) else "",
            "model_dir": model_dirs[i] if i < len(model_dirs) else "",
            "llama_bin_path": llama_bin_paths[i] if i < len(llama_bin_paths) else "",
            "is_local": False,
        })

    return nodes


def update_nodes_env(remote_nodes: list[dict], app_dir: str = APP_DIR) -> None:
    """
    Rewrites the remote node environment variables in .env.
    remote_nodes is a list of node dicts (excluding local node 0).
    """
    env_path = os.path.join(os.path.abspath(app_dir), ".env")

    new_vars = {
        "NODE_HOSTNAMES": shlex.join([n["host"] for n in remote_nodes]),
        "NODE_USERNAMES": shlex.join([n["username"] for n in remote_nodes]),
        "NODE_KEYFILES": shlex.join([n["keyfile"] for n in remote_nodes]),
        "REMOTE_MODEL_DIRS": shlex.join([n["model_dir"] for n in remote_nodes]),
        "REMOTE_LLAMA_BIN_PATHS": shlex.join([n["llama_bin_path"] for n in remote_nodes]),
    }

    lines = []
    if os.path.exists(env_path):
        with open(env_path, "r") as f:
            lines = f.readlines()

    keys_updated = set()
    new_lines = []

    for line in lines:
        line_stripped = line.strip()
        matched_key = None
        for key in new_vars:
            if line_stripped.startswith(f"{key}=") or line_stripped.startswith(f"# {key}="):
                matched_key = key
                break
        if matched_key:
            new_lines.append(f"{matched_key}={new_vars[matched_key]}\n")
            keys_updated.add(matched_key)
        else:
            new_lines.append(line)

    for key, val in new_vars.items():
        if key not in keys_updated:
            new_lines.append(f"{key}={val}\n")

    with open(env_path, "w") as f:
        f.writelines(new_lines)

    _restrict_env_permissions(env_path)
    load_dotenv(env_path, override=True)
