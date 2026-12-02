import logging
import os
import signal
import socket
import subprocess
import time

import requests

from nodes import run_ssh_command

logger = logging.getLogger(__name__)


def parse_logs(log_line: str, metrics: dict) -> None:
    """Parses a llama-server 'eval time =' log line and updates cumulative TPS metrics."""
    lines = log_line.strip().split()
    try:
        tokens_per_sec = float(lines[-4])
        metrics["total_requests"] += 1
        metrics["last_tps"] = tokens_per_sec
        n = metrics["total_requests"]
        metrics["average_tps"] += (tokens_per_sec - metrics["average_tps"]) / n
    except ValueError as e:
        logger.warning(f"Failed to get tokens per second with error: {e}")
        logger.debug(f"llama-server (log): {log_line.strip()}")
    except Exception as e:
        logger.error(f"Error parsing log line: {e} | Line: {log_line.strip()}")


def drain_server_stream(stream, stream_name: str, metrics: dict | None = None, recent_lines=None) -> None:
    """
    Drains a subprocess stream (stdout or stderr) in a background thread to prevent
    pipe buffers from filling up and stalling the server.
    """
    try:
        for line in iter(stream.readline, ""):
            if not line:
                break
            stripped = line.strip()
            if recent_lines is not None:
                recent_lines.append(stripped)
            if metrics is not None and "eval time =" in line:
                parse_logs(line, metrics)
            logger.debug(f"llama-server ({stream_name}): {stripped}")
        logger.info(f"Log reader thread ({stream_name}) exiting.")
    except Exception as e:
        logger.error(f"Log reader thread ({stream_name}) crashed: {e}")


def wait_for_llama_server(
    host: str,
    port: int,
    proc=None,
    node: dict | None = None,
    remote_pid: int | None = None,
    timeout: int = 120,
    poll_interval: float = 1.0,
) -> tuple[bool, str]:
    """
    Polls llama-server's GET /health endpoint until it returns 200 OK,
    the process exits unexpectedly, or the timeout expires.
    """
    probe_host = "127.0.0.1" if host in ("localhost", "0.0.0.0") else host
    health_url = f"http://{probe_host}:{port}/health"
    deadline = time.time() + timeout
    last_remote_check = 0.0

    while time.time() < deadline:
        if proc is not None and remote_pid is None and proc.poll() is not None:
            return False, f"Local llama-server exited prematurely with return code {proc.returncode}."

        if node is not None and remote_pid is not None and (time.time() - last_remote_check) >= 3.0:
            rc_check, _, _ = run_ssh_command(node, f"ps -p {remote_pid}", timeout=10)
            last_remote_check = time.time()
            if rc_check != 0:
                return False, f"Remote llama-server (PID {remote_pid}) exited unexpectedly."

        try:
            resp = requests.get(health_url, timeout=2)
            if resp.status_code == 200:
                return True, "Ready"
        except requests.RequestException:
            pass

        time.sleep(poll_interval)

    return False, f"Timed out after {timeout}s waiting for llama-server on {probe_host}:{port} to become ready."


def fetch_llama_server_metadata(host: str, port: int, timeout: int = 5) -> dict:
    """
    Queries a running llama-server's GET /props and GET /v1/models endpoints
    to extract active context size, output token limit, modalities, capabilities,
    and GGUF architecture metadata. Best-effort: never raises on HTTP/parse errors.
    """
    probe_host = "127.0.0.1" if host in ("localhost", "0.0.0.0") else host
    base_url = f"http://{probe_host}:{port}"
    metadata: dict = {}

    # 1. GET /props (active runtime settings, slots, modalities, chat template caps)
    try:
        props_resp = requests.get(f"{base_url}/props", timeout=timeout)
        if props_resp.status_code == 200:
            props = props_resp.json() or {}
            gen_settings = props.get("default_generation_settings") or {}
            n_ctx = gen_settings.get("n_ctx")
            if isinstance(n_ctx, int) and n_ctx > 0:
                metadata["n_ctx"] = n_ctx

            params = gen_settings.get("params") or {}
            n_predict = params.get("n_predict")
            if isinstance(n_predict, int) and n_predict > 0:
                metadata["n_predict"] = n_predict

            total_slots = props.get("total_slots")
            if isinstance(total_slots, int) and total_slots > 0:
                metadata["total_slots"] = total_slots

            modalities = props.get("modalities")
            if isinstance(modalities, dict):
                if "vision" in modalities:
                    metadata["supports_vision"] = bool(modalities["vision"])
                if "audio" in modalities:
                    metadata["supports_audio_input"] = bool(modalities["audio"])

            caps = props.get("chat_template_caps")
            if isinstance(caps, dict):
                if "supports_tools" in caps or "supports_tool_calls" in caps:
                    metadata["supports_function_calling"] = bool(
                        caps.get("supports_tools") or caps.get("supports_tool_calls")
                    )
                if "supports_thinking" in caps:
                    metadata["supports_reasoning"] = bool(caps.get("supports_thinking"))
    except Exception as e:
        logger.warning(f"Could not fetch /props from llama-server at {base_url}: {e}")

    # 2. GET /v1/models (GGUF architecture metadata & capabilities)
    try:
        models_resp = requests.get(f"{base_url}/v1/models", timeout=timeout)
        if models_resp.status_code == 200:
            body = models_resp.json() or {}
            data_list = body.get("data") or []
            if data_list and isinstance(data_list[0], dict):
                first = data_list[0]
                meta = first.get("meta") or {}
                if isinstance(meta.get("n_ctx_train"), int) and meta["n_ctx_train"] > 0:
                    metadata["n_ctx_train"] = meta["n_ctx_train"]
                if isinstance(meta.get("n_params"), int) and meta["n_params"] > 0:
                    metadata["n_params"] = meta["n_params"]
                if isinstance(meta.get("size"), int) and meta["size"] > 0:
                    metadata["model_size_bytes"] = meta["size"]

                model_caps = first.get("capabilities")
                if isinstance(model_caps, list):
                    lower_caps = {str(c).lower() for c in model_caps}
                    if "multimodal" in lower_caps and "supports_vision" not in metadata:
                        metadata["supports_vision"] = True
                    if "tools" in lower_caps and "supports_function_calling" not in metadata:
                        metadata["supports_function_calling"] = True
    except Exception as e:
        logger.warning(f"Could not fetch /v1/models from llama-server at {base_url}: {e}")

    return metadata


def terminate_server_context(
    context: dict,
    nodes_list: list[dict],
    litellm_manager=None,
    unregister_litellm: bool = True,
) -> None:
    """
    Cleanly stops a tracked llama-server context (local or remote),
    unregisters it from LiteLLM (if requested), and joins its log threads.
    """
    proc = context.get("process")
    model_name = context.get("name", "unknown")
    stderr_thread = context.get("metrics_thread_stderr")
    stdout_thread = context.get("metrics_thread_stdout")
    node_id = context.get("node_id", 0)
    remote_pid = context.get("remote_pid")

    node = next((n for n in nodes_list if n["id"] == node_id), None)

    if unregister_litellm and litellm_manager and context.get("litellm_model_id"):
        litellm_manager.unregister_model(context["litellm_model_id"])

    if node and not node["is_local"] and remote_pid:
        try:
            logger.info(f"Unloading remote node {node['host']} process {remote_pid}")
            run_ssh_command(node, f"kill -TERM {remote_pid}", timeout=10)
            for _ in range(5):
                rc_alive, _, _ = run_ssh_command(node, f"ps -p {remote_pid}", timeout=10)
                if rc_alive != 0:
                    break
                time.sleep(0.5)
            else:
                logger.warning(f"Remote process {remote_pid} did not terminate after SIGTERM, sending SIGKILL.")
                run_ssh_command(node, f"kill -9 {remote_pid}", timeout=10)
        except Exception as e:
            logger.error(f"Failed to kill remote llama-server process {remote_pid}: {e}")

    if proc:
        is_ssh_proc = isinstance(proc.args, (list, tuple)) and len(proc.args) > 0 and "ssh" in str(proc.args[0])
        try:
            if proc.poll() is None:
                logger.info(f"Attempting to stop local subprocess/log stream {proc.pid} ({model_name})")
                if os.name == "posix":
                    try:
                        if is_ssh_proc:
                            os.kill(proc.pid, signal.SIGTERM)
                        else:
                            os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
                    except ProcessLookupError:
                        pass
                elif os.name == "nt":
                    os.kill(proc.pid, signal.CTRL_BREAK_EVENT)

                try:
                    proc.wait(timeout=5)
                    logger.info(f"Subprocess {proc.pid} terminated gracefully.")
                except subprocess.TimeoutExpired:
                    logger.warning(f"Subprocess {proc.pid} did not terminate, forcing SIGKILL")
                    if os.name == "posix":
                        try:
                            if is_ssh_proc:
                                os.kill(proc.pid, signal.SIGKILL)
                            else:
                                os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    elif os.name == "nt":
                        proc.kill()
                    try:
                        proc.wait(timeout=2)
                    except subprocess.TimeoutExpired:
                        pass
                    logger.info("Subprocess killed.")
        except Exception as e:
            logger.error(f"An error occurred while terminating process {proc.pid}: {e}")

    if stderr_thread and stderr_thread.is_alive():
        stderr_thread.join(timeout=2)
    if stdout_thread and stdout_thread.is_alive():
        stdout_thread.join(timeout=2)

    logger.info(f"Finished terminating context for {model_name}.")


def find_next_available_port(start_port: int, contexts: dict, node_id: int = 0) -> int:
    """Finds an unused local port, starting from start_port."""
    port = start_port
    while True:
        context_id = f"{node_id}-{port}"
        if context_id in contexts or any(
            ctx.get("node_id") == node_id and ctx.get("port") == port
            for ctx in contexts.values()
        ):
            port += 1
            continue

        try:
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.bind(("", port))
            return port
        except OSError:
            logger.info(f"Port {port} is in use by another process, trying next.")
            port += 1


def resolve_context_key(contexts: dict, context_id: str | None = None, port_str: str | None = None) -> str | None:
    """Resolves a context key in contexts by context_id or legacy port."""
    if context_id and context_id in contexts:
        return context_id
    if port_str is not None:
        try:
            port_int = int(port_str)
            for key, ctx in contexts.items():
                if ctx.get("port") == port_int:
                    return key
        except ValueError:
            return None
    return None


def get_context_by_model_name(contexts: dict, model_name: str) -> dict | None:
    for context in contexts.values():
        if context["name"] == model_name:
            return context
    return None


def get_context_by_model_alias(contexts: dict, model_alias: str) -> dict | None:
    for context in contexts.values():
        if context["alias"] == model_alias:
            return context
    return None
