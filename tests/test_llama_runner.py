import collections
import io
import logging
from unittest.mock import MagicMock, patch

import llama_runner


def test_parse_logs_cumulative_average():
    metrics = {"total_requests": 0, "last_tps": 0.0, "average_tps": 0.0}
    for tps in [10.0, 20.0, 60.0]:
        line = f"eval time = 100.0 ms / 10 runs ( 10.0 ms per token, {tps} tokens per second)"
        llama_runner.parse_logs(line, metrics)

    assert metrics["total_requests"] == 3
    assert metrics["last_tps"] == 60.0
    assert abs(metrics["average_tps"] - 30.0) < 1e-6


def test_drain_server_stream_logs_exit_once_and_parses_metrics(caplog):
    stream = io.StringIO(
        "startup line\n"
        "eval time = 100.0 ms / 5 runs ( 20.0 ms per token, 45.5 tokens per second)\n"
        "another line\n"
    )
    metrics = {"total_requests": 0, "last_tps": 0.0, "average_tps": 0.0}
    recent = collections.deque(maxlen=10)

    with caplog.at_level(logging.INFO, logger=llama_runner.logger.name):
        llama_runner.drain_server_stream(stream, "remote-stdout", metrics=metrics, recent_lines=recent)

    exit_records = [r for r in caplog.records if "exiting" in r.message]
    assert len(exit_records) == 1
    assert metrics["total_requests"] == 1
    assert metrics["last_tps"] == 45.5
    assert len(recent) == 3


def test_wait_for_llama_server_health_polling():
    resp_503 = MagicMock(status_code=503)
    resp_200 = MagicMock(status_code=200)
    with patch("llama_runner.requests.get", side_effect=[resp_503, resp_200]):
        ok, msg = llama_runner.wait_for_llama_server("localhost", 8100, timeout=10, poll_interval=0.01)
        assert ok is True
        assert msg == "Ready"

    dead_proc = MagicMock()
    dead_proc.poll.return_value = 1
    dead_proc.returncode = 1
    ok, msg = llama_runner.wait_for_llama_server("localhost", 8100, proc=dead_proc, timeout=5, poll_interval=0.01)
    assert ok is False
    assert "exited prematurely" in msg


def test_resolve_context_key():
    contexts = {
        "0-8100": {"node_id": 0, "port": 8100},
        "1-8100": {"node_id": 1, "port": 8100},
    }
    assert llama_runner.resolve_context_key(contexts, context_id="1-8100") == "1-8100"
    assert llama_runner.resolve_context_key(contexts, port_str="8100") == "0-8100"
    assert llama_runner.resolve_context_key(contexts, context_id="missing") is None
    assert llama_runner.resolve_context_key(contexts, port_str="not-an-int") is None


def test_fetch_llama_server_metadata_full_and_fallback():
    props_resp = MagicMock(status_code=200)
    props_resp.json.return_value = {
        "default_generation_settings": {
            "n_ctx": 32768,
            "params": {"n_predict": -1},
        },
        "total_slots": 2,
        "modalities": {"vision": True, "audio": False},
        "chat_template_caps": {"supports_tools": True, "supports_thinking": True},
    }
    models_resp = MagicMock(status_code=200)
    models_resp.json.return_value = {
        "data": [
            {
                "id": "gemma-4",
                "meta": {"n_ctx_train": 131072, "n_params": 4_000_000_000, "size": 3_184_496_736},
            }
        ]
    }

    with patch("llama_runner.requests.get", side_effect=[props_resp, models_resp]):
        meta = llama_runner.fetch_llama_server_metadata("localhost", 8100)

    assert meta == {
        "n_ctx": 32768,
        "total_slots": 2,
        "supports_vision": True,
        "supports_audio_input": False,
        "supports_function_calling": True,
        "supports_reasoning": True,
        "n_ctx_train": 131072,
        "n_params": 4_000_000_000,
        "model_size_bytes": 3_184_496_736,
    }

    # Unreachable server returns empty dict without raising
    with patch("llama_runner.requests.get", side_effect=OSError("connection refused")):
        assert llama_runner.fetch_llama_server_metadata("localhost", 8100) == {}
