# Codebase Review: `LocalLLMManager`

*Date: 2026-11-26*  
*Primary focus: `LocalLLMManager/app.py`*

## Summary

Overall, this is a practical, well-featured tool—especially the multi-node SSH orchestration, automatic `mmproj` discovery, per-model argument persistence, and the recent extraction of `LocalLLMManager/litellm_manager.py` (which has clean structure, type hints, and stale-model cleanup).

Below is prioritized, constructive feedback covering bugs, security/safety, and architecture/maintainability.

---

## 1. Bugs & Correctness Issues

1. **Port collisions across nodes in `llm_server_contexts`** (`LocalLLMManager/app.py:1669`, `LocalLLMManager/app.py:1769`)
   * `llm_server_contexts` is keyed solely by `port`. If a remote node picks a port already in use on another node (or if `find_remote_port` hits its `8100` fallback at line 619), the new entry silently overwrites the old one—orphaning the previous server process and breaking `/unload` and `/api/metrics`.
   * **Fix:** Key contexts by `(node_id, port)` or a generated UUID (`context_id`).

2. **Log reader threads spam INFO logs and miss remote metrics** (`LocalLLMManager/app.py:556-588`, `LocalLLMManager/app.py:1725-1767`)
   * In both `drain_server_stderr` and `drain_server_stdout`, `logger.info("Log reader thread (stderr) exiting.")` is indented **inside** the `for line in ...` loop, so it logs `"exiting"` for every single line printed by `llama-server`.
   * For remote nodes, `tail -f` writes the combined log file to **`stdout`**, not `stderr`, yet `drain_server_stderr` (which parses `eval time =` for TPS metrics) only reads `proc.stderr`. As a result, remote nodes never record `last_tps` or `total_requests`.

3. **Force-kill sends `SIGTERM` twice instead of `SIGKILL`** (`LocalLLMManager/app.py:1847-1855`)
   * After `proc.wait(timeout=5)` expires in `unload_model`, there is a duplicated `if os.name == 'posix':` check that sends `signal.SIGTERM` again instead of `signal.SIGKILL`.

4. **Hardcoded `sleep(10)` during model loading** (`LocalLLMManager/app.py:1630`, `LocalLLMManager/app.py:1712`)
   * Blocks the Flask request thread for 10 seconds regardless of model size. Small models wait unnecessarily, while large models (e.g., 30B+) may still be loading after 10s when registered with LiteLLM.
   * **Fix:** Poll `llama-server`'s `GET /health` endpoint in a short loop (checking `proc.poll()` / remote `ps` between attempts) until it returns `200 OK` or times out.

5. **Orphaned `llama-server` processes on shutdown** (`LocalLLMManager/app.py:2375-2388`)
   * `_shutdown_litellm` unregisters models from LiteLLM and stops Docker, but never terminates running local or remote `llama-server` processes tracked in `llm_server_contexts`, leaving GPU VRAM allocated after the app exits.

6. **Minor bugs worth cleaning up:**
   * **Remote VRAM estimator:** `estimate_vram_route` (`LocalLLMManager/app.py:2163-2181`) only checks the local `MODEL_DIR`, so selecting a remote node's model always fails with `404`.
   * **Fallback dict key mismatch:** In `manage_local_models` (`LocalLLMManager/app.py:1105-1107`), the error fallback sets `"percent": 0.0`, while `LocalLLMManager/templates/manage.html:208-211` expects `"used_pct"`.
   * **`average_tps` formula:** `parse_logs` (`LocalLLMManager/app.py:548`) computes `(average_tps + tokens_per_sec) / 2.0`, which weights the latest request at 50% instead of computing a cumulative average.

---

## 2. Security & Safety

Even for a self-hosted LAN app, there are a few risky patterns around SSH and file deletion:

1. **Unvalidated & unescaped paths in remote SSH commands** (`LocalLLMManager/app.py:1150-1157`, `LocalLLMManager/app.py:1202-1209`)
   * Local deletes check `is_path_in_model_dir(...)`, but remote deletes **skip that check** and interpolate `file_path` / `repo_path` directly into a `python3 -c "..."` string without quoting. A crafted form value (or even a filename containing a single quote `'`) can break the command or delete arbitrary files on the remote host.
   * Similarly, `load_model` (`LocalLLMManager/app.py:1690-1698`) quotes `remote_model_path`, but joins `custom_args` with `" ".join(...)` without `shlex.quote` per argument.

2. **Prefix-check edge case in `is_path_in_model_dir`** (`LocalLLMManager/app.py:920-923`)
   * `abs_path.startswith(abs_model_dir)` would match `/home/rye/models_other/file`. Use `os.path.commonpath([abs_path, abs_model_dir]) == abs_model_dir`.

3. **Hardcoded Flask `secret_key`** (`LocalLLMManager/app.py:38`)
   * Consider generating/persisting `APP_SECRET_KEY` in `.env` using `secrets.token_hex(32)`, matching what is already done for `LITELLM_MASTER_KEY`.

---

## 3. Architecture & Maintainability

1. **Break up the ~2,400-line `app.py` monolith**
   * `LocalLLMManager/litellm_manager.py` provides a clean template. Splitting `app.py` along natural boundaries would make it much easier to navigate and test:
     * `config.py` (`.env` loading, `NODES` config)
     * `db.py` (SQLite operations using `with sqlite3.connect(...) as conn:`)
     * `nodes.py` (SSH/SCP helpers, remote node setup & validation)
     * `model_store.py` (local file listing/deletion, Hugging Face search/downloads)
     * `llama_runner.py` (process lifecycle, health checks, metrics)
     * `app.py` (thin Flask routes + CLI)

2. **Replace `python3 -c "import app; ..."` over SSH with explicit CLI flags**
   * Importing `app` remotely triggers top-level side effects (`check_default_env()`, `ensure_litellm_env_keys()`, Flask app init)—which is why `stdout` pollution can break JSON parsing.
   * Following the existing `--download-repo-id` CLI pattern (`LocalLLMManager/app.py:2234-2251`), adding small CLI actions (e.g., `--list-models`, `--list-repos`, `--disk-space`, `--delete-file`) eliminates inline Python string-building and makes remote calls easy to quote with `shlex.quote`.

3. **Thread safety on shared state**
   * `llm_server_contexts`, `background_downloads`, and `NODES` are mutated across Flask request threads and background worker threads without a `threading.Lock`. Wrapping mutations/iterations with locks prevents `RuntimeError: dictionary changed size during iteration` under concurrent requests.

4. **Small code hygiene items**
   * Move mid-file/duplicate imports (`import shutil` at line 840, `import datetime` and duplicate `import shlex` at lines 1378–1379) to the top of `app.py`.
   * In `pyproject.toml:30-31`, add `"static/**/*"` to `package-data` so packaged installs include CSS/JS assets.
   * Add a lightweight `pytest` suite covering pure functions (`parse_device_line`, `parse_quantization`, `is_path_in_model_dir`) and `LiteLLMManager` (with mocked `requests`) to catch regressions early.
