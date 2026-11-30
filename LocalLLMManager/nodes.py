import glob
import json
import logging
import os
import pathlib
import re
import shlex
import subprocess

from config import APP_DIR, load_nodes_config

logger = logging.getLogger(__name__)


def run_ssh_command(node: dict, command: str, timeout: int = 60) -> tuple[int, str, str]:
    """Runs a command on a node (local or remote via SSH). Returns (returncode, stdout, stderr)."""
    if node["is_local"]:
        try:
            res = subprocess.run(
                command,
                shell=True,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return res.returncode, res.stdout, res.stderr
        except subprocess.TimeoutExpired as e:
            return -1, "", f"Local command timed out: {e}"
        except Exception as e:
            return -1, "", f"Local command failed: {e}"
    else:
        ssh_cmd = [
            "ssh",
            "-i", node["keyfile"],
            "-o", "StrictHostKeyChecking=accept-new",
            f"{node['username']}@{node['host']}",
            command,
        ]
        try:
            res = subprocess.run(
                ssh_cmd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
            return res.returncode, res.stdout, res.stderr
        except subprocess.TimeoutExpired as e:
            return -1, "", f"SSH command timed out: {e}"
        except Exception as e:
            return -1, "", f"SSH connection or execution failed: {e}"


def run_remote_agent(
    node: dict,
    subcommand: str,
    *args: str,
    timeout: int = 60,
) -> tuple[bool, object]:
    """
    Invokes node_agent.py on a remote node via SSH with safely shell-quoted arguments.
    Returns (success, parsed_json_or_error_message).
    """
    parts = [
        '"$HOME"/LocalLLMManager/.venv/bin/python3',
        '"$HOME"/LocalLLMManager/LocalLLMManager/node_agent.py',
        "--model-dir",
        shlex.quote(node["model_dir"]),
        shlex.quote(subcommand),
    ]
    parts.extend(shlex.quote(str(a)) for a in args)
    cmd = " ".join(parts)

    rc, stdout, stderr = run_ssh_command(node, cmd, timeout=timeout)
    out = stdout.strip()
    if rc != 0:
        # If the agent returned structured JSON on stdout (e.g., download failure), surface its message
        if out:
            try:
                parsed = json.loads(out.splitlines()[-1])
                if isinstance(parsed, dict) and "message" in parsed:
                    return False, parsed["message"]
            except Exception:
                pass
        err_msg = stderr.strip() or out or f"Remote agent exited with code {rc}"
        return False, err_msg

    try:
        json_line = next((line.strip() for line in reversed(out.splitlines()) if line.strip()), "{}")
        return True, json.loads(json_line)
    except Exception as e:
        return False, f"Failed to parse remote agent JSON: {e}"


def sync_code_to_node(node: dict, app_dir: str = APP_DIR) -> tuple[bool, str]:
    """Syncs all local Python modules, templates, and static assets (excluding models/DB/.env) via SCP."""
    if node["is_local"]:
        return True, "No sync needed for local node."

    try:
        py_files = sorted(glob.glob(os.path.join(app_dir, "*.py")))
        dest_dir = f"{node['username']}@{node['host']}:~/LocalLLMManager/LocalLLMManager/"

        if py_files:
            res = subprocess.run(
                [
                    "scp",
                    "-i", node["keyfile"],
                    "-o", "StrictHostKeyChecking=accept-new",
                    *py_files,
                    dest_dir,
                ],
                capture_output=True,
                text=True,
                timeout=30,
            )
            if res.returncode != 0:
                return False, f"Failed to sync Python modules: {res.stderr.strip()}"

        for subdir in ("templates", "static"):
            src = os.path.join(app_dir, subdir)
            if os.path.exists(src):
                res = subprocess.run(
                    [
                        "scp",
                        "-i", node["keyfile"],
                        "-o", "StrictHostKeyChecking=accept-new",
                        "-r",
                        src,
                        dest_dir,
                    ],
                    capture_output=True,
                    text=True,
                    timeout=30,
                )
                if res.returncode != 0:
                    return False, f"Failed to sync {subdir}: {res.stderr.strip()}"

        return True, "Code sync complete."
    except Exception as e:
        return False, str(e)


def setup_remote_node(node: dict, app_dir: str = APP_DIR) -> tuple[bool, str]:
    """
    Sets up the remote node by verifying Python 3.11+, cloning the repo,
    setting up a virtual environment, installing requirements, and syncing local code.
    """
    if node["is_local"]:
        return True, "Local node is already set up."

    py_check_cmd = "python3 -c 'import sys; print(f\"{sys.version_info.major}.{sys.version_info.minor}\")'"
    rc, stdout, stderr = run_ssh_command(node, py_check_cmd)
    if rc != 0:
        return False, f"Failed to run python3 check on remote node: {stderr.strip()}"

    version_str = stdout.strip()
    try:
        major, minor = map(int, version_str.split("."))
        if major < 3 or (major == 3 and minor < 11):
            return False, f"Python version on remote node is too old: {version_str}. Require >= 3.11."
    except Exception as e:
        return False, f"Could not parse python version '{version_str}': {e}"

    clone_cmd = (
        'if [ ! -d "$HOME/LocalLLMManager" ]; then '
        'git clone https://github.com/orcephrye/LocalLLMManager.git "$HOME"/LocalLLMManager; '
        'else '
        'cd "$HOME"/LocalLLMManager && (git pull --ff-only || true); '
        'fi'
    )
    rc, stdout, stderr = run_ssh_command(node, clone_cmd)
    if rc != 0:
        return False, f"Failed to check/clone repository: {stderr.strip()}"

    venv_cmd = (
        'if [ ! -d "$HOME/LocalLLMManager/.venv" ]; then '
        'python3 -m venv "$HOME"/LocalLLMManager/.venv; '
        'else '
        'echo "Virtual environment already exists."; '
        'fi'
    )
    rc, stdout, stderr = run_ssh_command(node, venv_cmd)
    if rc != 0:
        return False, f"Failed to create virtual environment: {stderr.strip()}"

    pip_install_cmd = (
        '"$HOME"/LocalLLMManager/.venv/bin/pip install --upgrade pip && '
        '"$HOME"/LocalLLMManager/.venv/bin/pip install -r "$HOME"/LocalLLMManager/requirements.txt'
    )
    rc, stdout, stderr = run_ssh_command(node, pip_install_cmd, timeout=180)
    if rc != 0:
        return False, f"Failed to install requirements: {stderr.strip()}"

    sync_success, sync_msg = sync_code_to_node(node, app_dir=app_dir)
    if not sync_success:
        return False, f"Initial code sync failed: {sync_msg}"

    return True, "Remote node setup completed successfully."


def parse_device_line(line: str) -> dict | None:
    """
    Parses a single device line from 'llama-server --list-devices'.
    Returns a dict with 'device_id', 'device_name', 'memory_info', and 'raw'.
    """
    if ":" not in line:
        return None
    device_id, rest = line.split(":", 1)
    device_id = device_id.strip()
    rest = rest.strip()

    match = re.match(
        r"^(.*?)\s*\(([^()]*?(?:MiB|GiB|MB|GB|B|free|total|used|RAM)[^()]*?)\)$",
        rest,
        re.IGNORECASE,
    )
    if not match:
        match = re.match(r"^(.*?)\s*\(([^()]+)\)$", rest)

    if match:
        dev_name = match.group(1).strip()
        mem_info = match.group(2).strip()
    else:
        dev_name = rest
        mem_info = "N/A"

    if not dev_name:
        dev_name = device_id

    return {
        "device_id": device_id,
        "device_name": dev_name,
        "memory_info": mem_info,
        "raw": line.strip(),
    }


def get_node_devices(node_or_id, nodes_list: list[dict] | None = None) -> list[dict]:
    """
    Retrieves compute/acceleration devices seen by llama-server via 'llama-server --list-devices'.
    """
    if isinstance(node_or_id, dict):
        node = node_or_id
    else:
        try:
            nid = int(node_or_id)
            candidates = nodes_list if nodes_list is not None else load_nodes_config()
            node = next((n for n in candidates if n["id"] == nid), None)
        except (ValueError, TypeError):
            node = None

    if not node:
        raise ValueError(f"Node '{node_or_id}' not found.")

    llama_bin = node.get("llama_bin_path", "")
    llama_server_cmd = str(pathlib.Path(llama_bin).joinpath("llama-server")) if llama_bin else "llama-server"

    devices_cmd = f"{shlex.quote(llama_server_cmd)} --list-devices"
    rc, stdout, stderr = run_ssh_command(node, devices_cmd)

    if rc != 0:
        raise RuntimeError(f"Failed to list devices on node {node['id']} ({node['host']}): {stderr.strip()}")

    devices = []
    found_header = False
    for line in stdout.splitlines():
        line_str = line.strip()
        if not line_str:
            continue
        if "Available devices:" in line_str:
            found_header = True
            continue
        if found_header:
            parsed = parse_device_line(line_str)
            if parsed:
                devices.append(parsed)

    return devices


def validate_node(node: dict, app_dir: str = APP_DIR) -> tuple[bool, str]:
    """
    Validates a node configuration:
      1. Tests SSH connection.
      2. Sets up remote repo/venv or syncs latest code.
      3. Verifies llama-server --list-devices has at least 1 device.
      4. Verifies remote node_agent.py --help runs cleanly.
    """
    if node["is_local"]:
        return True, "Local node is active."

    rc, stdout, stderr = run_ssh_command(node, "echo 'ping'")
    if rc != 0:
        return False, f"SSH connection failed: {stderr.strip()}"

    rc_setup, _, _ = run_ssh_command(node, '[ -d "$HOME/LocalLLMManager/.venv" ]')
    if rc_setup != 0:
        logger.info(f"Node {node['id']} ({node['host']}) setup not found. Initiating remote setup...")
        setup_success, setup_msg = setup_remote_node(node, app_dir=app_dir)
        if not setup_success:
            return False, f"Remote setup failed: {setup_msg}"
    else:
        sync_success, sync_msg = sync_code_to_node(node, app_dir=app_dir)
        if not sync_success:
            return False, f"Remote code sync failed: {sync_msg}"

    try:
        device_dicts = get_node_devices(node)
        if len(device_dicts) < 1:
            return False, "No active acceleration/compute devices found on the remote node (zero devices)."
        devices = [d["device_name"] for d in device_dicts]
    except Exception as e:
        return False, f"Failed to list devices on remote node: {e}"

    help_cmd = '"$HOME"/LocalLLMManager/.venv/bin/python3 "$HOME"/LocalLLMManager/LocalLLMManager/node_agent.py --help'
    rc_help, stdout_help, stderr_help = run_ssh_command(node, help_cmd)
    if rc_help != 0:
        return False, f"Failed to run remote node_agent.py --help: {stderr_help.strip()}"

    if "usage: node_agent.py" not in stdout_help:
        return False, "Remote node_agent.py help output format invalid."

    return True, f"Node is valid and active. Detected devices: {', '.join(devices)}"


def find_remote_port(node: dict) -> int:
    """Finds an available ephemeral port on the remote node."""
    cmd = 'python3 -c "import socket; s=socket.socket(); s.bind((\'\', 0)); print(s.getsockname()[1]); s.close()"'
    rc, stdout, _ = run_ssh_command(node, cmd)
    if rc == 0:
        try:
            return int(stdout.strip())
        except ValueError:
            pass
    return 8100
