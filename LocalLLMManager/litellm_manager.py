import logging
import os
import shutil
import subprocess
import time

import requests

logger = logging.getLogger(__name__)

MANAGED_BY_TAG = "LocalLLMManager"


class LiteLLMManager:
    """
    Manages the lifecycle of a Docker-hosted LiteLLM Proxy (default) or connects
    to an external, unmanaged LiteLLM Proxy instance, and synchronizes loaded
    llama-server models via LiteLLM's Management API (/model/new, /model/delete).
    """

    def __init__(
        self,
        proxy_url: str,
        master_key: str,
        salt_key: str = "",
        managed: bool = True,
        proxy_host: str = "0.0.0.0",
        proxy_port: int = 4000,
        local_node_host: str | None = None,
        compose_dir: str | None = None,
        project_name: str = "localllmmanager",
    ):
        self.proxy_url = proxy_url.rstrip("/")
        self.master_key = master_key
        self.salt_key = salt_key
        self.managed = managed
        self.proxy_host = proxy_host
        self.proxy_port = proxy_port
        self.local_node_host = (
            local_node_host.strip()
            if local_node_host and local_node_host.strip()
            else ("host.docker.internal" if managed else "127.0.0.1")
        )
        self.compose_dir = compose_dir or os.path.join(os.path.dirname(__file__), "litellm")
        self.compose_file = os.path.join(self.compose_dir, "docker-compose.yml")
        self.project_name = project_name
        self.is_running = False
        self._stopped = False
        self._compose_cmd: list[str] | None = None

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.master_key:
            headers["Authorization"] = f"Bearer {self.master_key}"
        return headers

    def _get_compose_cmd(self) -> list[str]:
        if self._compose_cmd is not None:
            return self._compose_cmd

        if shutil.which("docker"):
            check = subprocess.run(
                ["docker", "compose", "version"],
                capture_output=True,
                text=True,
            )
            if check.returncode == 0:
                self._compose_cmd = ["docker", "compose"]
                return self._compose_cmd

        if shutil.which("docker-compose"):
            self._compose_cmd = ["docker-compose"]
            return self._compose_cmd

        raise RuntimeError(
            "Docker Compose is not available. Please install Docker with the Compose plugin, "
            "or run with LITELLM_MANAGED=false / --no-litellm-managed to connect to an external LiteLLM Proxy."
        )

    def _compose_env(self) -> dict[str, str]:
        env = os.environ.copy()
        env["PROXY_HOST"] = str(self.proxy_host)
        env["PROXY_PORT"] = str(self.proxy_port)
        env["LITELLM_MASTER_KEY"] = self.master_key
        env["LITELLM_SALT_KEY"] = self.salt_key or self.master_key
        return env

    def _wait_until_ready(self, timeout: int = 120) -> bool:
        deadline = time.time() + timeout
        liveliness_url = f"{self.proxy_url}/health/liveliness"
        model_info_url = f"{self.proxy_url}/model/info"

        while time.time() < deadline:
            try:
                resp = requests.get(liveliness_url, timeout=3)
                if resp.status_code == 200:
                    # Also verify DB/auth is ready via /model/info
                    info_resp = requests.get(model_info_url, headers=self._headers(), timeout=5)
                    if info_resp.status_code == 200:
                        return True
            except requests.RequestException:
                pass
            time.sleep(2)
        return False

    def start(self, timeout: int = 120) -> bool:
        """Starts the managed Docker LiteLLM stack (if enabled) and verifies connectivity."""
        self._stopped = False

        if self.managed:
            if not os.path.exists(self.compose_file):
                logger.error(f"LiteLLM docker-compose.yml not found at {self.compose_file}")
                return False

            try:
                base_cmd = self._get_compose_cmd()
            except RuntimeError as e:
                logger.error(str(e))
                return False

            cmd = base_cmd + [
                "-f",
                self.compose_file,
                "-p",
                self.project_name,
                "up",
                "-d",
            ]
            logger.info(f"Starting managed LiteLLM Proxy via Docker Compose ({self.proxy_url})...")
            res = subprocess.run(cmd, env=self._compose_env(), capture_output=True, text=True)
            if res.returncode != 0:
                logger.error(f"Failed to start LiteLLM Proxy via Docker Compose: {res.stderr.strip()}")
                return False

            logger.info("Waiting for LiteLLM Proxy to become ready...")
            if not self._wait_until_ready(timeout=timeout):
                logger.error(
                    f"LiteLLM Proxy did not become ready at {self.proxy_url} within {timeout}s. "
                    f"Check container logs with: docker compose -p {self.project_name} logs"
                )
                return False
        else:
            logger.info(f"Connecting to external LiteLLM Proxy at {self.proxy_url}...")
            try:
                resp = requests.get(
                    f"{self.proxy_url}/model/info",
                    headers=self._headers(),
                    timeout=10,
                )
                if resp.status_code != 200:
                    logger.warning(
                        f"External LiteLLM Proxy at {self.proxy_url} returned HTTP {resp.status_code}: {resp.text[:200]}"
                    )
                    return False
            except requests.RequestException as e:
                logger.warning(f"Could not reach external LiteLLM Proxy at {self.proxy_url}: {e}")
                return False

        self.is_running = True
        logger.info(f"LiteLLM Proxy is ready at {self.proxy_url}")
        self.cleanup_stale_models()
        return True

    def cleanup_stale_models(self) -> int:
        """Removes any models previously registered by LocalLLMManager."""
        removed = 0
        try:
            resp = requests.get(
                f"{self.proxy_url}/model/info",
                headers=self._headers(),
                timeout=10,
            )
            if resp.status_code != 200:
                logger.warning(f"Failed to fetch models from LiteLLM for cleanup: HTTP {resp.status_code}")
                return 0

            data = resp.json().get("data", [])
            for entry in data:
                model_info = entry.get("model_info") or {}
                if model_info.get("managed_by") == MANAGED_BY_TAG:
                    model_id = model_info.get("id")
                    if model_id:
                        ok, _ = self.unregister_model(model_id)
                        if ok:
                            removed += 1
            if removed > 0:
                logger.info(f"Cleaned up {removed} stale LocalLLMManager model(s) from LiteLLM Proxy.")
        except Exception as e:
            logger.warning(f"Error cleaning up stale LiteLLM models: {e}")
        return removed

    def register_model(
        self,
        alias: str,
        host: str,
        port: int,
        is_local: bool = True,
        metadata: dict | None = None,
    ) -> tuple[bool, str]:
        """Registers a running llama-server instance with LiteLLM Proxy via POST /model/new."""
        target_host = self.local_node_host if (is_local or host in ("localhost", "127.0.0.1")) else host
        api_base = f"http://{target_host}:{port}/v1"

        meta = metadata or {}
        model_info: dict = {
            "managed_by": MANAGED_BY_TAG,
            "node_host": host,
            "node_port": port,
            "mode": "embedding" if meta.get("is_embedding") else "chat",
            "input_cost_per_token": 0.0,
            "output_cost_per_token": 0.0,
        }

        n_ctx = meta.get("n_ctx")
        n_predict = meta.get("n_predict")
        if isinstance(n_ctx, int) and n_ctx > 0:
            model_info["max_input_tokens"] = n_ctx
            model_info["max_tokens"] = n_ctx

            if isinstance(n_predict, int) and n_predict > 0:
                model_info["max_output_tokens"] = n_predict
            else:
                env_cap_str = os.getenv("LITELLM_DEFAULT_MAX_OUTPUT_TOKENS", "").strip()
                env_cap = int(env_cap_str) if env_cap_str.isdigit() and int(env_cap_str) > 0 else None
                model_info["max_output_tokens"] = min(n_ctx, env_cap) if env_cap else n_ctx
        elif isinstance(n_predict, int) and n_predict > 0:
            model_info["max_output_tokens"] = n_predict

        for key in (
            "supports_vision",
            "supports_audio_input",
            "supports_function_calling",
            "supports_reasoning",
            "total_slots",
            "n_ctx_train",
            "n_params",
            "model_size_bytes",
            "mtp_enabled",
        ):
            if key in meta and meta[key] is not None:
                model_info[key] = meta[key]

        payload = {
            "model_name": alias,
            "litellm_params": {
                "model": f"openai/{alias}",
                "api_base": api_base,
                "api_key": "none",
            },
            "model_info": model_info,
        }

        try:
            resp = requests.post(
                f"{self.proxy_url}/model/new",
                headers=self._headers(),
                json=payload,
                timeout=15,
            )
            if resp.status_code != 200:
                err_msg = f"LiteLLM /model/new failed (HTTP {resp.status_code}): {resp.text[:300]}"
                logger.error(err_msg)
                return False, err_msg

            body = resp.json()
            model_id = body.get("model_id") or (body.get("model_info") or {}).get("id") or ""
            logger.info(f"Registered model '{alias}' ({api_base}) with LiteLLM Proxy (id={model_id}).")
            return True, model_id
        except requests.RequestException as e:
            err_msg = f"Failed to register model '{alias}' with LiteLLM Proxy: {e}"
            logger.error(err_msg)
            return False, err_msg

    def unregister_model(self, model_id: str) -> tuple[bool, str]:
        """Unregisters a model from LiteLLM Proxy via POST /model/delete."""
        if not model_id:
            return True, "No LiteLLM model ID to unregister."

        try:
            resp = requests.post(
                f"{self.proxy_url}/model/delete",
                headers=self._headers(),
                json={"id": model_id},
                timeout=15,
            )
            if resp.status_code != 200:
                err_msg = f"LiteLLM /model/delete failed (HTTP {resp.status_code}): {resp.text[:300]}"
                logger.warning(err_msg)
                return False, err_msg

            logger.info(f"Unregistered model id={model_id} from LiteLLM Proxy.")
            return True, "Unregistered"
        except requests.RequestException as e:
            err_msg = f"Failed to unregister model id={model_id} from LiteLLM Proxy: {e}"
            logger.warning(err_msg)
            return False, err_msg

    def stop(self, active_contexts: dict | None = None) -> None:
        """Unregisters active models and stops the managed Docker Compose stack (keeping containers/volumes)."""
        if self._stopped:
            return
        self._stopped = True

        if self.is_running:
            if active_contexts:
                for ctx in list(active_contexts.values()):
                    model_id = ctx.get("litellm_model_id")
                    if model_id:
                        self.unregister_model(model_id)
            else:
                self.cleanup_stale_models()

        if self.managed:
            try:
                base_cmd = self._get_compose_cmd()
                cmd = base_cmd + [
                    "-f",
                    self.compose_file,
                    "-p",
                    self.project_name,
                    "stop",
                ]
                logger.info("Stopping managed LiteLLM Proxy Docker containers...")
                res = subprocess.run(cmd, env=self._compose_env(), capture_output=True, text=True, timeout=60)
                if res.returncode != 0:
                    logger.warning(f"docker compose stop returned non-zero exit code: {res.stderr.strip()}")
                else:
                    logger.info("Managed LiteLLM Proxy containers stopped.")
            except Exception as e:
                logger.warning(f"Failed to stop managed LiteLLM Proxy containers: {e}")

        self.is_running = False
