# Local LLM Manager

Yet another Local LLM Manager. This searches HuggingFace for GGUF/llama.cpp compatible models.

It makes it easy to download models and load multiple models with `llama.cpp` across local and remote SSH nodes, exposing them through a unified OpenAI-compatible LiteLLM Proxy endpoint so tools like OpenWebUI can target a single endpoint and access multiple LLMs.

## Development

This project uses [`uv`](https://docs.astral.sh/uv/) for dependency management, `pytest` for unit tests, and `ruff` for linting.

```bash
# Install runtime + dev dependencies into .venv
uv sync --dev

# Run the application
uv run python LocalLLMManager/app.py

# Run unit tests
uv run pytest -v

# Run linter
uv run ruff check .
```

## Security Note

`LocalLLMManager` has **no built-in authentication** and binds to `0.0.0.0` by default (`APP_HOST=0.0.0.0`, `PROXY_HOST=0.0.0.0`). Anyone who can reach the web UI can download/delete models, start `llama-server` instances, and run configured SSH actions on remote worker nodes.

It is intended for use on a **trusted local network (LAN)** or behind an authenticated reverse proxy. If you only need access from the host machine itself, set `APP_HOST=127.0.0.1` (and `PROXY_HOST=127.0.0.1`) in `LocalLLMManager/.env`.
