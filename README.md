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
