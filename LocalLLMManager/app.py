import argparse
import atexit
import datetime
import logging
import os
import pathlib
import secrets
import shlex
import signal
import subprocess
import sys
import threading
import traceback
from collections import deque

from flask import Flask, flash, jsonify, redirect, render_template, request, url_for

APP_DIR = os.path.dirname(os.path.abspath(__file__))
if APP_DIR not in sys.path:
    sys.path.insert(0, APP_DIR)

from config import (
    DATABASE_FILE,
    DEFAULT_MODEL_DIR,
    FORBIDDEN_FLAGS,
    STARTING_PORT,
    init_env,
    load_nodes_config,
    update_nodes_env,
)
from db import (
    get_all_custom_args,
    init_db,
    save_custom_args,
    search_models_db,
    update_model_database,
)
from ggufvramestimator import run_estimator
from litellm_manager import LiteLLMManager
from llama_runner import (
    drain_server_stream,
    fetch_llama_server_metadata,
    find_next_available_port,
    resolve_context_key,
    terminate_server_context,
    wait_for_llama_server,
)
from model_store import (
    delete_local_file,
    delete_local_repo,
    download_model_from_hf,
    find_mmproj_file,
    find_mtp_file,
    get_disk_space_info,
    get_local_models,
    get_local_repos_and_files,
    is_path_in_model_dir,
    list_repo_quants,
    parse_repo_and_quant,
    search_huggingface,
)
from nodes import (
    find_remote_port,
    get_node_devices,
    run_remote_agent,
    run_ssh_command,
    validate_node,
)

# --- Configuration ---
logger = logging.getLogger(__name__)

MODEL_DIR = DEFAULT_MODEL_DIR

init_env(APP_DIR)

app = Flask(__name__)
app.secret_key = os.getenv("APP_SECRET_KEY") or secrets.token_hex(32)

LLAMA_BIN_PATH = os.getenv("LLAMA_BIN_PATH", "")
LLAMA_SERVER_CMD = str(pathlib.Path(LLAMA_BIN_PATH).joinpath("llama-server"))
try:
    LLAMA_LOAD_TIMEOUT = int(os.getenv("LLAMA_LOAD_TIMEOUT", "120"))
except ValueError:
    LLAMA_LOAD_TIMEOUT = 120

# --- Shared State & Thread Safety Locks ---
litellm_manager: LiteLLMManager | None = None
llm_server_contexts: dict[str, dict] = {}
background_downloads: dict[tuple, dict] = {}
NODES: list[dict] = []

contexts_lock = threading.RLock()
downloads_lock = threading.RLock()
nodes_lock = threading.RLock()
cache_refresh_lock = threading.Lock()
cache_refresh_state: dict[str, str | None] = {
    "status": "idle",
    "message": "",
    "updated_at": None,
}


def _get_nodes_snapshot() -> list[dict]:
    with nodes_lock:
        return list(NODES)


def _get_node_by_id(node_id: int) -> dict | None:
    with nodes_lock:
        return next((n for n in NODES if n["id"] == node_id), None)


def _get_contexts_snapshot() -> dict[str, dict]:
    with contexts_lock:
        return dict(llm_server_contexts)


# --- Background Download Worker ---
def download_worker(node: dict, repo_id: str, filename: str | None, quant_tag: str | None) -> None:
    key = (node["id"], repo_id, filename or quant_tag or "default")
    with downloads_lock:
        background_downloads[key] = {
            "status": "Downloading",
            "message": f"Downloading {repo_id} on {node['host']}...",
            "timestamp": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        }

    try:
        if node["is_local"]:
            success, result, companions = download_model_from_hf(
                repo_id=repo_id,
                model_dir=MODEL_DIR,
                filename=filename,
                quant_tag=quant_tag,
            )
            with downloads_lock:
                if success:
                    msg = f"Successfully downloaded {result}"
                    if companions:
                        comp_names = ", ".join(os.path.basename(c) for c in companions)
                        msg += f" + {comp_names}"
                    background_downloads[key]["status"] = "Completed"
                    background_downloads[key]["message"] = msg
                    logger.info(f"Local download worker success: {msg}")
                else:
                    background_downloads[key]["status"] = "Failed"
                    background_downloads[key]["message"] = result
                    logger.error(f"Local download worker failed: {result}")
        else:
            agent_args = ["--repo-id", repo_id]
            if filename:
                agent_args.extend(["--filename", filename])
            if quant_tag:
                agent_args.extend(["--quant-tag", quant_tag])

            logger.info(f"Triggering remote download on Node {node['id']} ({node['host']}): {repo_id}")
            ok, data = run_remote_agent(node, "download", *agent_args, timeout=900)
            with downloads_lock:
                if ok and isinstance(data, dict) and data.get("success"):
                    msg = data.get("message", "Download completed.")
                    background_downloads[key]["status"] = "Completed"
                    background_downloads[key]["message"] = msg
                    logger.info(f"Remote download success on Node {node['id']}: {msg}")
                else:
                    err_msg = data.get("message", str(data)) if isinstance(data, dict) else str(data)
                    background_downloads[key]["status"] = "Failed"
                    background_downloads[key]["message"] = err_msg
                    logger.error(f"Remote download failed on Node {node['id']}: {err_msg}")
    except Exception as e:
        with downloads_lock:
            background_downloads[key]["status"] = "Failed"
            background_downloads[key]["message"] = str(e)
        logger.error(f"Download worker exception for Node {node['id']}: {e}")


# --- Flask Routes ---
@app.route("/")
def index():
    """Main page - displays controls and output."""
    nodes_snapshot = _get_nodes_snapshot()
    local_models = []
    first_active_node = next((n for n in nodes_snapshot if n.get("is_active")), None)
    if first_active_node:
        if first_active_node["is_local"]:
            local_models = get_local_models(MODEL_DIR)
        else:
            ok, data = run_remote_agent(first_active_node, "list-models")
            if ok and isinstance(data, list):
                local_models = data
            else:
                logger.error(f"Error fetching remote models for index page: {data}")

    all_custom_args = get_all_custom_args(DATABASE_FILE)

    proxy_url = litellm_manager.proxy_url if litellm_manager else None
    admin_ui_url = None
    if proxy_url:
        # If proxy_url points to localhost/127.0.0.1, substitute the browser's host so the link works over LAN
        browser_host = request.host.split(":")[0]
        display_proxy_url = proxy_url
        if browser_host not in ("127.0.0.1", "localhost"):
            display_proxy_url = proxy_url.replace("://127.0.0.1", f"://{browser_host}").replace(
                "://localhost", f"://{browser_host}"
            )
        admin_ui_url = f"{display_proxy_url.rstrip('/')}/ui"
    proxy_master_key = litellm_manager.master_key if litellm_manager else ""
    proxy_managed = litellm_manager.managed if litellm_manager else True
    proxy_running = litellm_manager.is_running if litellm_manager else False

    with downloads_lock:
        downloads_list = [
            {
                "node_id": node_id,
                "repo_id": repo_id,
                "val": val,
                "status": data["status"],
                "message": data["message"],
                "timestamp": data["timestamp"],
            }
            for (node_id, repo_id, val), data in background_downloads.items()
        ]

    return render_template(
        "index.html",
        models=local_models,
        contexts=_get_contexts_snapshot(),
        all_custom_args=all_custom_args,
        proxy_url=proxy_url,
        proxy_master_key=proxy_master_key,
        proxy_managed=proxy_managed,
        proxy_running=proxy_running,
        nodes=nodes_snapshot,
        downloads_list=downloads_list,
        admin_ui_url=admin_ui_url,
    )


@app.route("/browse")
def browse_models():
    """Displays the model database search/browse page."""
    search_query = request.args.get("q", "")
    models = search_models_db(search_query, DATABASE_FILE)
    with cache_refresh_lock:
        refresh_state = dict(cache_refresh_state)

    return render_template(
        "browse.html",
        models=models,
        search_query=search_query,
        nodes=_get_nodes_snapshot(),
        cache_refresh_state=refresh_state,
    )


@app.route("/manage")
def manage_local_models():
    """Displays local models and files with disk usage and delete actions."""
    nodes_snapshot = _get_nodes_snapshot()
    node_id_str = request.args.get("node_id", "0")
    try:
        node_id = int(node_id_str)
    except ValueError:
        node_id = 0

    node = next((n for n in nodes_snapshot if n["id"] == node_id), None)
    if not node or not node.get("is_active"):
        node = next((n for n in nodes_snapshot if n["is_local"]), nodes_snapshot[0] if nodes_snapshot else None)
        node_id = node["id"] if node else 0

    if not node:
        return render_template(
            "manage.html",
            repos=[],
            disk_info={"total": "N/A", "used": "N/A", "free": "N/A", "used_pct": "0%"},
            nodes=nodes_snapshot,
            selected_node_id=0,
        )

    if node["is_local"]:
        repos = get_local_repos_and_files(MODEL_DIR)
        disk_info = get_disk_space_info(MODEL_DIR)
    else:
        ok_repos, repos_data = run_remote_agent(node, "list-repos")
        if ok_repos and isinstance(repos_data, list):
            repos = repos_data
        else:
            repos = []
            flash(f"Failed to load remote models list: {repos_data}", "error")

        ok_disk, disk_data = run_remote_agent(node, "disk-space")
        if ok_disk and isinstance(disk_data, dict):
            disk_info = disk_data
        else:
            disk_info = {"total": "N/A", "used": "N/A", "free": "N/A", "used_pct": "0%"}

    return render_template(
        "manage.html",
        repos=repos,
        disk_info=disk_info,
        nodes=nodes_snapshot,
        selected_node_id=node_id,
    )


@app.route("/delete_file", methods=["POST"])
def delete_file_route():
    """Endpoint to delete a specific model file."""
    file_path = request.form.get("file_path")
    node_id_str = request.form.get("node_id", "0")

    if not file_path:
        flash("File path is required.", "error")
        return redirect(url_for("manage_local_models", node_id=node_id_str))

    try:
        node_id = int(node_id_str)
        node = _get_node_by_id(node_id)
        if not node or not node.get("is_active"):
            flash("Selected node is inactive or invalid.", "error")
            return redirect(url_for("manage_local_models"))
    except ValueError:
        flash("Invalid node selection.", "error")
        return redirect(url_for("manage_local_models"))

    if node["is_local"]:
        if not is_path_in_model_dir(file_path, MODEL_DIR):
            flash("Invalid file path.", "error")
            return redirect(url_for("manage_local_models", node_id=node_id_str))

        success, message = delete_local_file(file_path)
        flash(message if success else f"Error deleting file: {message}", "success" if success else "error")
    else:
        if not is_path_in_model_dir(file_path, node["model_dir"]):
            flash("Invalid file path.", "error")
            return redirect(url_for("manage_local_models", node_id=node_id_str))

        ok, data = run_remote_agent(node, "delete-file", "--path", file_path)
        if ok and isinstance(data, dict):
            flash(data.get("message", "Done."), "success" if data.get("success") else "error")
        else:
            flash(f"Failed to delete file on remote node: {data}", "error")

    return redirect(url_for("manage_local_models", node_id=node_id_str))


@app.route("/delete_repo", methods=["POST"])
def delete_repo_route():
    """Endpoint to delete an entire repository directory."""
    repo_path = request.form.get("repo_path")
    node_id_str = request.form.get("node_id", "0")

    if not repo_path:
        flash("Repository path is required.", "error")
        return redirect(url_for("manage_local_models", node_id=node_id_str))

    try:
        node_id = int(node_id_str)
        node = _get_node_by_id(node_id)
        if not node or not node.get("is_active"):
            flash("Selected node is inactive or invalid.", "error")
            return redirect(url_for("manage_local_models"))
    except ValueError:
        flash("Invalid node selection.", "error")
        return redirect(url_for("manage_local_models"))

    if node["is_local"]:
        if not is_path_in_model_dir(repo_path, MODEL_DIR):
            flash("Invalid repository path.", "error")
            return redirect(url_for("manage_local_models", node_id=node_id_str))

        success, message = delete_local_repo(repo_path, MODEL_DIR)
        flash(message if success else f"Error deleting repository: {message}", "success" if success else "error")
    else:
        if not is_path_in_model_dir(repo_path, node["model_dir"]):
            flash("Invalid repository path.", "error")
            return redirect(url_for("manage_local_models", node_id=node_id_str))

        ok, data = run_remote_agent(node, "delete-repo", "--path", repo_path)
        if ok and isinstance(data, dict):
            flash(data.get("message", "Done."), "success" if data.get("success") else "error")
        else:
            flash(f"Failed to delete repository on remote node: {data}", "error")

    return redirect(url_for("manage_local_models", node_id=node_id_str))


@app.route("/search_hf")
def search_hf_models():
    """Displays the Hugging Face search page."""
    search_query = request.args.get("q", "")
    models = []
    if search_query:
        models, err = search_huggingface(search_query)
        if err:
            flash(f"Error searching Hugging Face: {err}", "error")

    return render_template(
        "search.html",
        models=models,
        search_query=search_query,
        nodes=_get_nodes_snapshot(),
    )


@app.route("/list_files", methods=["GET"])
def list_files_route():
    """Route to list grouped GGUF quants and supporting files for a given repo."""
    repo_id = request.args.get("repo_id")
    if not repo_id:
        flash("Repo ID is required to list quants.", "error")
        return redirect(url_for("search_hf_models"))

    grouped, err = list_repo_quants(repo_id)
    if err or not grouped:
        flash(f"Error listing quants: {err or 'Unknown error'}", "error")
        quants = []
        companions = {}
        clean_repo_id = repo_id
    else:
        clean_repo_id = grouped["repo_id"]
        quants = grouped["quants"]
        companions = {k: v for k, v in grouped["companions"].items() if v}

    return render_template(
        "list_files.html",
        repo_id=clean_repo_id,
        quants=quants,
        companions=companions,
        nodes=_get_nodes_snapshot(),
    )


@app.route("/api/repo_quants", methods=["GET"])
def api_repo_quants():
    """Returns grouped GGUF quants and detected supporting files for a Hugging Face repo."""
    raw_repo_id = request.args.get("repo_id", "").strip()
    if not raw_repo_id:
        return jsonify({"error": "repo_id is required"}), 400

    clean_repo, requested_quant = parse_repo_and_quant(raw_repo_id)
    grouped, err = list_repo_quants(clean_repo)
    if err or not grouped:
        return jsonify({"error": err or "Failed to fetch repo quants"}), 502

    return jsonify({
        "repo_id": grouped["repo_id"],
        "requested_quant": requested_quant,
        "quants": grouped["quants"],
        "companions": {k: v for k, v in grouped["companions"].items() if v},
    })


@app.route("/status")
def model_status():
    """Displays the status and inference page for currently loaded models."""
    contexts_snapshot = _get_contexts_snapshot()
    return render_template(
        "status.html",
        is_running=bool(contexts_snapshot),
        contexts=contexts_snapshot,
    )


def _refresh_cache_worker() -> None:
    """Runs the Hugging Face top-500 GGUF model scan in a background thread."""
    try:
        update_model_database(DATABASE_FILE)
        with cache_refresh_lock:
            cache_refresh_state["status"] = "completed"
            cache_refresh_state["message"] = "Model database refresh complete! Scanned top 500 GGUF repos."
            cache_refresh_state["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    except Exception as e:
        logger.error(f"Error refreshing cache: {e}")
        with cache_refresh_lock:
            cache_refresh_state["status"] = "failed"
            cache_refresh_state["message"] = f"Error refreshing cache: {e}"
            cache_refresh_state["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@app.route("/refresh_cache", methods=["POST"])
def refresh_cache():
    """Route to trigger the Hugging Face model cache refresh in the background."""
    with cache_refresh_lock:
        if cache_refresh_state["status"] == "running":
            flash("A model cache refresh is already in progress.", "success")
            return redirect(url_for("browse_models"))
        cache_refresh_state["status"] = "running"
        cache_refresh_state["message"] = "Refreshing model cache (top 500 GGUF repos) in the background..."
        cache_refresh_state["updated_at"] = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    thread = threading.Thread(target=_refresh_cache_worker, daemon=True)
    thread.start()
    flash("Model cache refresh started in the background.", "success")
    return redirect(url_for("browse_models"))


@app.route("/api/refresh_cache_status")
def api_refresh_cache_status():
    """Returns the current status of the background model cache refresh."""
    with cache_refresh_lock:
        return jsonify(dict(cache_refresh_state))


@app.route("/download", methods=["POST"])
def download_model():
    """Handles downloading a model from Hugging Face on one or more nodes."""
    raw_repo_id = request.form.get("repo_id", "")
    filename = request.form.get("filename") or None
    raw_quant_tag = request.form.get("quant_tag") or None
    repo_id, quant_tag = parse_repo_and_quant(raw_repo_id, raw_quant_tag)
    node_ids_str = request.form.getlist("node_ids")

    if not repo_id:
        flash("Repo ID is required.", "error")
        return redirect(url_for("index"))

    if not node_ids_str:
        flash("Please select at least one target node for the download.", "error")
        return redirect(url_for("index"))

    started_nodes = []
    for nid_str in node_ids_str:
        try:
            nid = int(nid_str)
            node = _get_node_by_id(nid)
            if node and node.get("is_active"):
                thread = threading.Thread(
                    target=download_worker,
                    args=(node, repo_id, filename, quant_tag),
                    daemon=True,
                )
                thread.start()
                started_nodes.append(node["host"])
        except ValueError:
            continue

    if started_nodes:
        flash(
            f"Download task(s) started in the background on: {', '.join(started_nodes)}. "
            "You can monitor the progress on the Model Manager page.",
            "success",
        )
    else:
        flash("Failed to start downloads. Ensure selected nodes are active.", "error")

    return redirect(url_for("index"))


@app.route("/clear_downloads", methods=["POST"])
def clear_downloads():
    """Clears completed and failed background download tasks from the list."""
    with downloads_lock:
        keys_to_remove = [
            k for k, v in background_downloads.items()
            if v["status"] in ("Completed", "Failed")
        ]
        for k in keys_to_remove:
            del background_downloads[k]
    flash("Cleared completed and failed download tasks.", "success")
    return redirect(url_for("index"))


@app.route("/load", methods=["POST"])
def load_model():
    """Handles loading a GGUF model by starting a llama-server subprocess."""
    model_file = request.form.get("model_file")
    model_alias = request.form.get("model_alias", "").strip()
    custom_args_str = request.form.get("custom_args", "")
    node_id_str = request.form.get("node_id", "0")
    enable_mtp = request.form.get("enable_mtp", "").lower() in ("1", "true", "on", "yes")

    if not model_file:
        flash("No model selected.", "error")
        return redirect(url_for("index"))

    try:
        node_id = int(node_id_str)
        node = _get_node_by_id(node_id)
        if not node or not node.get("is_active"):
            flash("Selected node is inactive or invalid.", "error")
            return redirect(url_for("index"))
    except ValueError:
        flash("Invalid node selection.", "error")
        return redirect(url_for("index"))

    # Check if model exists on the target node and stays within model_dir
    if node["is_local"]:
        model_path = os.path.join(MODEL_DIR, model_file)
        if not is_path_in_model_dir(model_path, MODEL_DIR):
            flash("Invalid model file path.", "error")
            return redirect(url_for("index"))
        if not os.path.exists(model_path):
            flash(f"Model file not found: {model_file}", "error")
            return redirect(url_for("index"))
    else:
        remote_model_path = os.path.join(node["model_dir"], model_file)
        if not is_path_in_model_dir(remote_model_path, node["model_dir"]):
            flash("Invalid model file path.", "error")
            return redirect(url_for("index"))
        check_file_cmd = f"[ -f {shlex.quote(remote_model_path)} ]"
        rc_f, _, _ = run_ssh_command(node, check_file_cmd)
        if rc_f != 0:
            flash(f"Model file not found on remote node {node['host']}: {model_file}", "error")
            return redirect(url_for("index"))

    custom_args = []
    if custom_args_str:
        try:
            custom_args = shlex.split(custom_args_str)
        except ValueError as e:
            logger.warning(f"Error parsing custom arguments: {e}")
            flash(f"Error parsing custom arguments: {e}", "error")
            return redirect(url_for("index"))

        for arg in custom_args:
            flag_part = arg.split("=", 1)[0] if "=" in arg else arg
            if flag_part in FORBIDDEN_FLAGS:
                flash(f"Forbidden argument: '{flag_part}'. This is managed by the app.", "error")
                return redirect(url_for("index"))

    # Determine mmproj companion path
    mmproj_path = None
    if node["is_local"]:
        mmproj_path = find_mmproj_file(os.path.dirname(model_path), stop_dir=MODEL_DIR)
    else:
        ok_mm, mm_data = run_remote_agent(node, "find-mmproj", "--model-path", remote_model_path)
        if ok_mm and isinstance(mm_data, dict):
            mmproj_path = mm_data.get("mmproj")

    if mmproj_path and "--mmproj" not in custom_args:
        custom_args.extend(["--mmproj", mmproj_path])

    # Enable MTP speculative decoding if requested and a companion MTP head is present
    mtp_attached = False
    if enable_mtp:
        mtp_path = None
        if node["is_local"]:
            mtp_path = find_mtp_file(os.path.dirname(model_path), stop_dir=MODEL_DIR)
        else:
            ok_mtp, mtp_data = run_remote_agent(node, "find-mtp", "--model-path", remote_model_path)
            if ok_mtp and isinstance(mtp_data, dict):
                mtp_path = mtp_data.get("mtp")

        if mtp_path:
            existing_flags = {arg.split("=", 1)[0] for arg in custom_args}
            if "--spec-type" not in existing_flags:
                custom_args.extend(["--spec-type", "draft-mtp"])
            if not (existing_flags & {"--spec-draft-model", "-md", "--model-draft"}):
                custom_args.extend(["--spec-draft-model", mtp_path])
            mtp_attached = True
        else:
            logger.warning(f"MTP was requested for '{model_file}', but no companion MTP file was found.")

    is_embedding_model = any(arg in ("--embeddings", "--embedding") for arg in custom_args)

    if "-c" not in custom_args and "--context-size" not in custom_args:
        custom_args.extend(["-c", "4096"])

    if "-ngl" not in custom_args and "--n-gpu-layers" not in custom_args:
        custom_args.extend(["-ngl", "-1"])

    alias = model_alias if model_alias else model_file
    custom_args.extend(["-a", alias])

    try:
        if node["is_local"]:
            with contexts_lock:
                remote_port = find_next_available_port(STARTING_PORT, llm_server_contexts, node_id=node["id"])
            host = "localhost"
            context_id = f"{node['id']}-{remote_port}"
            command = [
                LLAMA_SERVER_CMD,
                "-m", model_path,
                "--host", "0.0.0.0",
                "--port", str(remote_port),
            ]
            command.extend(custom_args)

            logger.info(f"Starting local server with command: {' '.join(command)}")

            create_new_group_flags = {}
            if os.name == "posix":
                create_new_group_flags["preexec_fn"] = os.setsid
            elif os.name == "nt":
                create_new_group_flags["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP

            proc = subprocess.Popen(
                command,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                **create_new_group_flags,
            )

            new_context = {
                "context_id": context_id,
                "process": proc,
                "node_id": node["id"],
                "remote_pid": None,
                "name": model_file,
                "alias": alias,
                "port": remote_port,
                "host": host,
                "metrics_thread_stderr": None,
                "metrics_thread_stdout": None,
                "metrics": {"total_requests": 0, "last_tps": 0.0, "average_tps": 0.0},
            }

            recent_stderr = deque(maxlen=40)
            stderr_thread = threading.Thread(
                target=drain_server_stream,
                args=(proc.stderr, "stderr", new_context["metrics"], recent_stderr),
                daemon=True,
            )
            stderr_thread.start()

            stdout_thread = threading.Thread(
                target=drain_server_stream,
                args=(proc.stdout, "stdout", None, None),
                daemon=True,
            )
            stdout_thread.start()

            new_context["metrics_thread_stderr"] = stderr_thread
            new_context["metrics_thread_stdout"] = stdout_thread

            is_ready, ready_msg = wait_for_llama_server(
                host=host,
                port=remote_port,
                proc=proc,
                timeout=LLAMA_LOAD_TIMEOUT,
            )
            if not is_ready:
                terminate_server_context(new_context, _get_nodes_snapshot(), litellm_manager, unregister_litellm=False)
                tail_err = "\n".join(recent_stderr)[-300:]
                logger.error(f"Failed to start local llama-server: {ready_msg}\nRecent stderr:\n{tail_err}")
                flash(f"Failed to start llama-server: {ready_msg} {tail_err[:200]}", "error")
                return redirect(url_for("index"))

            server_metadata = fetch_llama_server_metadata(host, remote_port)
            server_metadata["is_embedding"] = is_embedding_model
            server_metadata["mtp_enabled"] = mtp_attached
            if mmproj_path and "supports_vision" not in server_metadata:
                server_metadata["supports_vision"] = True
            new_context["metadata"] = server_metadata

            with contexts_lock:
                llm_server_contexts[context_id] = new_context

            if litellm_manager:
                reg_ok, reg_res = litellm_manager.register_model(
                    alias, host, remote_port, is_local=True, metadata=server_metadata
                )
                if reg_ok:
                    new_context["litellm_model_id"] = reg_res
                else:
                    flash(f"Model loaded, but failed to register with LiteLLM Proxy: {reg_res}", "error")

            logger.info(f"llama-server started successfully on port {remote_port}. PID: {proc.pid}")
            flash(f"Successfully loaded {model_file} on port {remote_port}!", "success")

        else:
            remote_port = find_remote_port(node)
            context_id = f"{node['id']}-{remote_port}"
            remote_bin = str(pathlib.Path(node["llama_bin_path"]).joinpath("llama-server"))
            log_file = f"~/LocalLLMManager/llama_server_{remote_port}.log"

            run_cmd_parts = [
                shlex.quote(remote_bin),
                "-m", shlex.quote(remote_model_path),
                "--host", "0.0.0.0",
                "--port", str(remote_port),
            ]
            run_cmd_parts.extend(shlex.quote(arg) for arg in custom_args)

            run_cmd = " ".join(run_cmd_parts) + f" > {log_file} 2>&1 & echo $!"
            logger.info(f"Launching remote llama-server on Node {node['id']} ({node['host']}): {run_cmd}")

            rc, stdout, stderr = run_ssh_command(node, run_cmd)
            if rc != 0:
                flash(f"Failed to start remote llama-server command: {stderr.strip()}", "error")
                return redirect(url_for("index"))

            try:
                remote_pid = int(stdout.strip())
            except ValueError:
                flash(f"Failed to parse remote process PID from output: {stdout}", "error")
                return redirect(url_for("index"))

            is_ready, ready_msg = wait_for_llama_server(
                host=node["host"],
                port=remote_port,
                node=node,
                remote_pid=remote_pid,
                timeout=LLAMA_LOAD_TIMEOUT,
            )
            if not is_ready:
                _, stdout_log, _ = run_ssh_command(node, f"tail -n 20 {log_file}", timeout=10)
                run_ssh_command(node, f"kill -TERM {remote_pid} 2>/dev/null || true", timeout=10)
                logger.error(f"Remote process {remote_pid} failed to start: {ready_msg}\nLogs:\n{stdout_log}")
                flash(f"Failed to start remote llama-server: {ready_msg} {stdout_log[:250]}", "error")
                return redirect(url_for("index"))

            log_stream_cmd = [
                "ssh",
                "-i", node["keyfile"],
                "-o", "StrictHostKeyChecking=accept-new",
                f"{node['username']}@{node['host']}",
                f"tail -f -n +1 {log_file}",
            ]

            proc = subprocess.Popen(
                log_stream_cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
            )

            new_context = {
                "context_id": context_id,
                "process": proc,
                "node_id": node["id"],
                "remote_pid": remote_pid,
                "name": model_file,
                "alias": alias,
                "port": remote_port,
                "host": node["host"],
                "metrics_thread_stderr": None,
                "metrics_thread_stdout": None,
                "metrics": {"total_requests": 0, "last_tps": 0.0, "average_tps": 0.0},
            }

            stdout_thread = threading.Thread(
                target=drain_server_stream,
                args=(proc.stdout, "remote-stdout", new_context["metrics"], None),
                daemon=True,
            )
            stdout_thread.start()

            stderr_thread = threading.Thread(
                target=drain_server_stream,
                args=(proc.stderr, "remote-ssh-stderr", None, None),
                daemon=True,
            )
            stderr_thread.start()

            new_context["metrics_thread_stderr"] = stderr_thread
            new_context["metrics_thread_stdout"] = stdout_thread

            server_metadata = fetch_llama_server_metadata(node["host"], remote_port)
            server_metadata["is_embedding"] = is_embedding_model
            server_metadata["mtp_enabled"] = mtp_attached
            if mmproj_path and "supports_vision" not in server_metadata:
                server_metadata["supports_vision"] = True
            new_context["metadata"] = server_metadata

            with contexts_lock:
                llm_server_contexts[context_id] = new_context

            if litellm_manager:
                reg_ok, reg_res = litellm_manager.register_model(
                    alias, node["host"], remote_port, is_local=False, metadata=server_metadata
                )
                if reg_ok:
                    new_context["litellm_model_id"] = reg_res
                else:
                    flash(f"Model loaded, but failed to register with LiteLLM Proxy: {reg_res}", "error")

            logger.info(
                f"Remote llama-server started successfully on Node {node['id']} ({node['host']}):{remote_port}. "
                f"Remote PID: {remote_pid}"
            )
            flash(
                f"Successfully loaded {model_file} on Node {node['id']} ({node['host']}) port {remote_port}!",
                "success",
            )

        save_custom_args(model_file, custom_args_str, DATABASE_FILE)

    except Exception as e:
        logger.error(f"Error starting llama-server: {e}")
        logger.error(traceback.format_exc())
        flash(f"Error starting llama-server: {e}", "error")

    return redirect(url_for("index"))


@app.route("/unload", methods=["POST"])
def unload_model():
    """Handles unloading an active model by terminating its server process."""
    context_id = request.form.get("context_id", "").strip()
    port_to_unload = request.form.get("port", "").strip()

    if not context_id and not port_to_unload:
        flash("Model context or port not specified for unloading.", "error")
        return redirect(url_for("index"))

    if not context_id and port_to_unload:
        try:
            int(port_to_unload)
        except ValueError:
            flash("Invalid port specified.", "error")
            return redirect(url_for("index"))

    with contexts_lock:
        resolved_key = resolve_context_key(
            llm_server_contexts,
            context_id=context_id or None,
            port_str=port_to_unload or None,
        )
        context = llm_server_contexts.pop(resolved_key, None) if resolved_key else None

    if not context:
        label = context_id or f"port {port_to_unload}"
        logger.warning(f"Attempted to unload {label}, but it was not found.")
        flash(f"Model ({label}) not found (already unloaded?).", "success")
        return redirect(url_for("index"))

    model_name = context["name"]
    terminate_server_context(context, _get_nodes_snapshot(), litellm_manager, unregister_litellm=True)
    flash(f"Successfully unloaded {model_name}.", "success")

    return redirect(url_for("index"))


@app.route("/api/metrics")
def api_metrics():
    """Provides the latest metrics for a specific model as JSON."""
    context_id = request.args.get("context_id", "").strip()
    port_str = request.args.get("port", "").strip()
    if not context_id and not port_str:
        return jsonify({"error": "context_id or port parameter is required"}), 400

    try:
        if not context_id and port_str:
            int(port_str)
        with contexts_lock:
            resolved_key = resolve_context_key(
                llm_server_contexts,
                context_id=context_id or None,
                port_str=port_str or None,
            )
            if resolved_key:
                return jsonify(dict(llm_server_contexts[resolved_key]["metrics"]))
        return jsonify({"error": "Model context not found or unloaded"}), 404
    except ValueError:
        return jsonify({"error": "Invalid port format"}), 400
    except Exception as e:
        logger.error(f"Error fetching metrics for context_id={context_id} port={port_str}: {e}")
        return jsonify({"error": "Internal server error"}), 500


@app.route("/api/node_models")
def api_node_models():
    """Returns a list of local models available on a specific node."""
    node_id_str = request.args.get("node_id")
    if not node_id_str:
        return jsonify({"error": "node_id is required"}), 400
    try:
        node_id = int(node_id_str)
        node = _get_node_by_id(node_id)
        if not node or not node.get("is_active"):
            return jsonify({"error": "Node not found or inactive"}), 404

        if node["is_local"]:
            return jsonify(get_local_models(MODEL_DIR))

        ok, data = run_remote_agent(node, "list-models")
        if not ok:
            logger.error(f"Failed to list remote models on Node {node_id} ({node['host']}): {data}")
            return jsonify({"error": f"Failed to list remote models: {data}"}), 500
        return jsonify(data)
    except ValueError:
        return jsonify({"error": "Invalid node_id"}), 400
    except Exception as e:
        logger.error(f"Error listing models for node {node_id_str}: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/api/llama_help")
def api_llama_help():
    """Runs 'llama-server --help' and returns the output."""
    try:
        result = subprocess.run(
            [LLAMA_SERVER_CMD, "--help"],
            capture_output=True,
            text=True,
            timeout=5,
        )
        if result.returncode == 0:
            return jsonify({"help_text": result.stdout})
        logger.error(f"llama-server --help failed: {result.stderr}")
        return jsonify({"help_text": f"Error running command:\n{result.stderr}"}), 500
    except FileNotFoundError:
        logger.error("'llama-server' command not found.")
        return jsonify({"help_text": "Error: 'llama-server' command not found. Is it installed and in your PATH?"}), 500
    except Exception as e:
        logger.error(f"Error getting llama-server help: {e}")
        return jsonify({"help_text": f"An unknown error occurred: {e}"}), 500


@app.route("/api/node_devices")
def api_node_devices():
    """Returns a list of devices visible to llama-server on a specific node."""
    node_id_str = request.args.get("node_id", "0")
    try:
        devices = get_node_devices(node_id_str, nodes_list=_get_nodes_snapshot())
        return jsonify({"node_id": node_id_str, "devices": devices})
    except ValueError as e:
        return jsonify({"error": str(e)}), 404
    except RuntimeError as e:
        return jsonify({"error": str(e)}), 500
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/nodes")
def manage_nodes():
    """Renders the node management page."""
    with nodes_lock:
        for node in NODES:
            if "is_active" not in node:
                is_valid, msg = validate_node(node, app_dir=APP_DIR)
                node["is_active"] = is_valid
                node["status_msg"] = msg
        nodes_snapshot = list(NODES)
    return render_template("nodes.html", nodes=nodes_snapshot)


@app.route("/nodes/add", methods=["POST"])
def add_node_route():
    global NODES
    host = request.form.get("host", "").strip()
    username = request.form.get("username", "").strip()
    keyfile = request.form.get("keyfile", "").strip()
    model_dir = request.form.get("model_dir", "").strip()
    llama_bin_path = request.form.get("llama_bin_path", "").strip()

    if not host or not username or not keyfile or not model_dir or not llama_bin_path:
        flash(
            "All 5 fields (Hostname, Username, SSH Key File, Model Directory, Llama Bin Path) are required.",
            "error",
        )
        return redirect(url_for("manage_nodes"))

    current_nodes = load_nodes_config(MODEL_DIR, LLAMA_BIN_PATH)
    remote_nodes = [n for n in current_nodes if not n["is_local"]]

    if any(n["host"] == host for n in remote_nodes):
        flash(f"Node with host '{host}' already exists.", "error")
        return redirect(url_for("manage_nodes"))

    new_node = {
        "id": len(current_nodes),
        "host": host,
        "username": username,
        "keyfile": keyfile,
        "model_dir": model_dir,
        "llama_bin_path": llama_bin_path,
        "is_local": False,
    }

    is_valid, status_msg = validate_node(new_node, app_dir=APP_DIR)
    if not is_valid:
        flash(f"Failed to add node '{host}': {status_msg}", "error")
        return redirect(url_for("manage_nodes"))

    remote_nodes.append(new_node)
    update_nodes_env(remote_nodes, app_dir=APP_DIR)

    refreshed_nodes = load_nodes_config(MODEL_DIR, LLAMA_BIN_PATH)
    for n in refreshed_nodes:
        is_v, m = validate_node(n, app_dir=APP_DIR)
        n["is_active"] = is_v
        n["status_msg"] = m

    with nodes_lock:
        NODES = refreshed_nodes

    flash(f"Successfully added node '{host}'! Status: {status_msg}", "success")
    return redirect(url_for("manage_nodes"))


@app.route("/nodes/remove", methods=["POST"])
def remove_node_route():
    global NODES
    node_id_str = request.form.get("node_id", "")
    try:
        node_id = int(node_id_str)
    except ValueError:
        flash("Invalid node ID.", "error")
        return redirect(url_for("manage_nodes"))

    current_nodes = load_nodes_config(MODEL_DIR, LLAMA_BIN_PATH)
    target_node = next((n for n in current_nodes if n["id"] == node_id), None)
    if not target_node:
        flash("Node not found.", "error")
        return redirect(url_for("manage_nodes"))

    if target_node["is_local"]:
        flash("Cannot remove the local node (Node 0).", "error")
        return redirect(url_for("manage_nodes"))

    remote_nodes = [n for n in current_nodes if not n["is_local"] and n["id"] != node_id]
    update_nodes_env(remote_nodes, app_dir=APP_DIR)

    refreshed_nodes = load_nodes_config(MODEL_DIR, LLAMA_BIN_PATH)
    for n in refreshed_nodes:
        is_v, m = validate_node(n, app_dir=APP_DIR)
        n["is_active"] = is_v
        n["status_msg"] = m

    with nodes_lock:
        NODES = refreshed_nodes

    flash(f"Successfully removed node {target_node['id']} ({target_node['host']}).", "success")
    return redirect(url_for("manage_nodes"))


@app.route("/api/nodes/test_connection", methods=["POST"])
def api_test_node_connection():
    data = request.get_json() or {}
    host = data.get("host", "").strip()
    username = data.get("username", "").strip()
    keyfile = data.get("keyfile", "").strip()

    if not host or not username or not keyfile:
        return jsonify({"success": False, "error": "Hostname, Username, and SSH Key File are required."}), 400

    temp_node = {
        "is_local": False,
        "host": host,
        "username": username,
        "keyfile": keyfile,
    }

    rc, stdout, stderr = run_ssh_command(temp_node, "echo 'ping'", timeout=10)
    if rc == 0:
        return jsonify({"success": True, "message": f"Successfully connected to {username}@{host} via SSH!"})
    return jsonify({"success": False, "error": f"SSH connection failed: {stderr.strip() or stdout.strip()}"})


@app.route("/api/nodes_devices")
def api_nodes_devices():
    """Returns a list of all configured nodes and their compute/acceleration devices."""
    nodes_info = []
    nodes_snapshot = _get_nodes_snapshot() or load_nodes_config(MODEL_DIR, LLAMA_BIN_PATH)
    for n in nodes_snapshot:
        node_entry = {
            "id": n["id"],
            "host": n["host"],
            "is_local": n["is_local"],
            "is_active": True,
            "status_msg": "Active",
            "devices": [],
        }
        try:
            node_entry["devices"] = get_node_devices(n)
        except Exception as e:
            node_entry["is_active"] = False
            node_entry["status_msg"] = str(e)
            node_entry["devices"] = []
        nodes_info.append(node_entry)

    return jsonify({"nodes": nodes_info})


@app.route("/api/model_capabilities")
def api_model_capabilities():
    """Returns detected companion capabilities (e.g. MTP support) for a model on a specific node."""
    filename = request.args.get("filename")
    node_id_str = request.args.get("node_id", "0")
    if not filename:
        return jsonify({"error": "No filename provided"}), 400

    try:
        node_id = int(node_id_str)
    except ValueError:
        return jsonify({"error": "Invalid node_id"}), 400

    node = _get_node_by_id(node_id)
    if node is None and node_id == 0:
        node = {"id": 0, "is_local": True, "is_active": True, "model_dir": MODEL_DIR}

    if not node or not node.get("is_active", True):
        return jsonify({"error": "Node not found or inactive"}), 404

    if node["is_local"]:
        model_path = os.path.join(MODEL_DIR, filename)
        if not is_path_in_model_dir(model_path, MODEL_DIR):
            return jsonify({"error": "Invalid model file path"}), 400
        mtp_path = find_mtp_file(os.path.dirname(model_path), stop_dir=MODEL_DIR)
        return jsonify({
            "mtp_supported": bool(mtp_path),
            "mtp_file": os.path.basename(mtp_path) if mtp_path else None,
        })

    remote_model_path = os.path.join(node["model_dir"], filename)
    if not is_path_in_model_dir(remote_model_path, node["model_dir"]):
        return jsonify({"error": "Invalid model file path"}), 400

    ok, data = run_remote_agent(node, "find-mtp", "--model-path", remote_model_path, timeout=15)
    if not ok or not isinstance(data, dict):
        return jsonify({"mtp_supported": False, "mtp_file": None})

    mtp_path = data.get("mtp")
    return jsonify({
        "mtp_supported": bool(mtp_path),
        "mtp_file": os.path.basename(mtp_path) if mtp_path else None,
    })


@app.route("/api/estimate_vram")
def estimate_vram_route():
    filename = request.args.get("filename")
    node_id_str = request.args.get("node_id", "0")
    if not filename:
        return jsonify({"error": "No filename provided"}), 400

    try:
        node_id = int(node_id_str)
    except ValueError:
        return jsonify({"error": "Invalid node_id"}), 400

    node = _get_node_by_id(node_id)
    if node is None and node_id == 0:
        node = {"id": 0, "is_local": True, "is_active": True, "model_dir": MODEL_DIR}

    if not node or not node.get("is_active", True):
        return jsonify({"error": "Node not found or inactive"}), 404

    if node["is_local"]:
        model_path = os.path.join(MODEL_DIR, filename)
        if not is_path_in_model_dir(model_path, MODEL_DIR):
            return jsonify({"error": "Invalid model file path"}), 400
        if not os.path.exists(model_path):
            return jsonify({"error": "Model file not found"}), 404

        try:
            data = run_estimator(model_path, [16384], 2)
            logger.debug(f"Estimated VRAM: {data}")
            return jsonify(data)
        except Exception as e:
            logger.error(f"Error estimating VRAM: {e}")
            return jsonify({"error": str(e)}), 500

    remote_model_path = os.path.join(node["model_dir"], filename)
    if not is_path_in_model_dir(remote_model_path, node["model_dir"]):
        return jsonify({"error": "Invalid model file path"}), 400

    ok, data = run_remote_agent(node, "estimate-vram", "--path", remote_model_path, timeout=30)
    if not ok:
        err_msg = str(data)
        logger.error(f"Remote VRAM estimation failed on Node {node_id} ({node['host']}): {err_msg}")
        status = 404 if "Model file not found" in err_msg else 500
        return jsonify({"error": err_msg}), status
    return jsonify(data)


if __name__ == "__main__":
    default_host = os.environ.get("APP_HOST", "0.0.0.0")
    default_port = int(os.environ.get("APP_PORT", 5001))
    default_debug = os.environ.get("APP_DEBUG", "false").lower() in ("true", "1", "yes")
    default_verbose = os.environ.get("APP_VERBOSE", "false").lower() in ("true", "1", "yes")
    default_proxy_host = os.environ.get("PROXY_HOST", "0.0.0.0")
    default_proxy_port = int(os.environ.get("PROXY_PORT", 4000))
    default_litellm_managed = os.environ.get("LITELLM_MANAGED", "true").lower() in ("true", "1", "yes")
    default_litellm_proxy_url = os.environ.get("LITELLM_PROXY_URL", "").strip()
    default_litellm_master_key = os.environ.get("LITELLM_MASTER_KEY", "").strip()
    default_litellm_salt_key = os.environ.get("LITELLM_SALT_KEY", "").strip()
    default_litellm_local_node_host = os.environ.get("LITELLM_LOCAL_NODE_HOST", "").strip()
    default_model_dir = os.environ.get("MODEL_DIR", DEFAULT_MODEL_DIR)

    parser = argparse.ArgumentParser(description="Run the LLM Manager Flask app.")
    parser.add_argument("--host", type=str, default=default_host, help="The host to bind the server to. (Default: 0.0.0.0)")
    parser.add_argument("--port", type=int, default=default_port, help="The port to run the server on. (Default: 5001)")
    parser.add_argument("--debug", action=argparse.BooleanOptionalAction, default=default_debug, help="Run in debug mode. (Default: False)")
    parser.add_argument("-v", "--verbose", action=argparse.BooleanOptionalAction, default=default_verbose, help="Enable verbose logging (DEBUG level). (Default: INFO level)")
    parser.add_argument("--print-model-dir-path", action="store_true", help="Print the absolute path to the model storage directory and exit.")
    parser.add_argument("--print-app-path", action="store_true", help="Print the absolute path to the app directory and exit.")
    parser.add_argument("--download-repo-id", "--repo-id", dest="download_repo_id", type=str, help="Hugging Face repository ID to download a GGUF model from, then exit.")
    parser.add_argument("--download-file", "--filename", dest="download_file", type=str, help="GGUF filename to download (used with --download-repo-id).")
    parser.add_argument("--download-quant-tag", "--quant-tag", dest="download_quant_tag", type=str, help="Quantization tag to filter and download (used with --download-repo-id if filename not specified).")
    parser.add_argument("--proxy-host", type=str, default=default_proxy_host, help=f"The host for the LiteLLM Proxy. (Env: PROXY_HOST, Default: {default_proxy_host})")
    parser.add_argument("--proxy-port", type=int, default=default_proxy_port, help=f"The port for the LiteLLM Proxy. (Env: PROXY_PORT, Default: {default_proxy_port})")
    parser.add_argument("--litellm-managed", action=argparse.BooleanOptionalAction, default=default_litellm_managed, help="Start and stop LiteLLM Proxy via Docker automatically. (Env: LITELLM_MANAGED, Default: True)")
    parser.add_argument("--litellm-proxy-url", type=str, default=default_litellm_proxy_url, help="URL of an external LiteLLM Proxy (used when --no-litellm-managed is set). (Env: LITELLM_PROXY_URL)")
    parser.add_argument("--litellm-master-key", type=str, default=default_litellm_master_key, help="Master key for LiteLLM Proxy authentication. (Env: LITELLM_MASTER_KEY)")
    parser.add_argument("--litellm-local-node-host", type=str, default=default_litellm_local_node_host, help="Hostname LiteLLM uses to reach local llama-server instances. (Env: LITELLM_LOCAL_NODE_HOST)")
    parser.add_argument("--model-dir", type=str, default=default_model_dir, help=f"Directory to store models. (Env: MODEL_DIR, Default: {default_model_dir})")
    parser.add_argument("--use-local-node", action=argparse.BooleanOptionalAction, default=None, help="Specify whether the app can use the local instance as a node. (Default: True, or USE_LOCAL_NODE env var)")
    args = parser.parse_args()

    MODEL_DIR = os.path.abspath(args.model_dir)
    os.makedirs(MODEL_DIR, exist_ok=True)

    with nodes_lock:
        NODES = load_nodes_config(MODEL_DIR, LLAMA_BIN_PATH, args.use_local_node)

    if args.print_model_dir_path:
        print(os.path.abspath(MODEL_DIR))
        sys.exit(0)

    if args.print_app_path:
        print(os.path.abspath(APP_DIR))
        sys.exit(0)

    log_level = logging.DEBUG if args.verbose else logging.INFO
    logging.basicConfig(
        level=log_level,
        format="%(asctime)s - %(levelname)s - %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    if not args.verbose:
        logging.getLogger("werkzeug").setLevel(logging.WARNING)

    if args.download_repo_id:
        success, result, companions = download_model_from_hf(
            repo_id=args.download_repo_id,
            model_dir=MODEL_DIR,
            filename=args.download_file,
            quant_tag=args.download_quant_tag,
        )
        if success:
            if companions:
                comp_names = ", ".join(os.path.basename(c) for c in companions)
                print(f"SUCCESS: Successfully downloaded {result} + {comp_names}!")
            else:
                print(f"SUCCESS: Successfully downloaded {result}!")
            sys.exit(0)
        else:
            print(f"ERROR: {result}", file=sys.stderr)
            sys.exit(1)

    with nodes_lock:
        logger.info(f"Loaded {len(NODES)} nodes configuration. Validating node connections...")
        for node in NODES:
            is_valid, msg = validate_node(node, app_dir=APP_DIR)
            node["is_active"] = is_valid
            node["status_msg"] = msg
            if is_valid:
                logger.info(f"  Node {node['id']} ({node['host']}): ACTIVE - {msg}")
            else:
                logger.error(f"  Node {node['id']} ({node['host']}): OFFLINE - {msg}")

    init_db(DATABASE_FILE)

    proxy_display_host = "127.0.0.1" if args.proxy_host == "0.0.0.0" else args.proxy_host
    resolved_proxy_url = args.litellm_proxy_url or f"http://{proxy_display_host}:{args.proxy_port}"

    litellm_manager = LiteLLMManager(
        proxy_url=resolved_proxy_url,
        master_key=args.litellm_master_key,
        salt_key=default_litellm_salt_key,
        managed=args.litellm_managed,
        proxy_host=args.proxy_host,
        proxy_port=args.proxy_port,
        local_node_host=args.litellm_local_node_host or None,
    )

    should_manage_lifecycle = (not args.debug) or (os.environ.get("WERKZEUG_RUN_MAIN") == "true")
    if should_manage_lifecycle:
        litellm_started = litellm_manager.start()
        if litellm_started:
            mode_label = "Managed (Docker)" if litellm_manager.managed else "External"
            print(f"LiteLLM Proxy [{mode_label}] ready at: {litellm_manager.proxy_url}/v1")
            print(f"LiteLLM Admin UI: {litellm_manager.proxy_url}/ui")
            if litellm_manager.master_key:
                print(f"LiteLLM Master Key: {litellm_manager.master_key}")
        else:
            logger.warning("LiteLLM Proxy failed to start or is unreachable. Model registration will fail until it is available.")

        _shutdown_state = {"done": False}

        def _shutdown_all(*_args):
            if _shutdown_state["done"]:
                return
            _shutdown_state["done"] = True

            with contexts_lock:
                snapshot = dict(llm_server_contexts)
            if litellm_manager:
                litellm_manager.stop(snapshot)

            with contexts_lock:
                keys = list(llm_server_contexts.keys())
            if keys:
                logger.info(f"Terminating {len(keys)} active llama-server context(s)...")
                nodes_snapshot = _get_nodes_snapshot()
                for ctx_key in keys:
                    with contexts_lock:
                        ctx = llm_server_contexts.pop(ctx_key, None)
                    if ctx:
                        terminate_server_context(ctx, nodes_snapshot, litellm_manager, unregister_litellm=False)

        atexit.register(_shutdown_all)

        def _handle_signal(signum, _frame):
            logger.info(f"Received signal {signum}, shutting down...")
            _shutdown_all()
            sys.exit(0)

        signal.signal(signal.SIGINT, _handle_signal)
        signal.signal(signal.SIGTERM, _handle_signal)

    print(f"Starting Flask app on http://{args.host}:{args.port}")
    if args.debug:
        print("Running in DEBUG mode. Do not use in production.")

    app.run(debug=args.debug, host=args.host, port=args.port)
