from unittest.mock import MagicMock, patch

from litellm_manager import MANAGED_BY_TAG, LiteLLMManager


def test_register_and_unregister_model():
    mgr = LiteLLMManager(proxy_url="http://127.0.0.1:4000", master_key="sk-test", managed=False)

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"model_id": "mdl-123"}
    with patch("litellm_manager.requests.post", return_value=mock_resp) as mock_post:
        ok, model_id = mgr.register_model("gemma-4", "localhost", 8100, is_local=True)
        assert ok is True
        assert model_id == "mdl-123"
        payload = mock_post.call_args.kwargs["json"]
        assert payload["model_name"] == "gemma-4"
        assert payload["litellm_params"]["api_base"] == "http://127.0.0.1:8100/v1"
        assert payload["model_info"]["managed_by"] == MANAGED_BY_TAG
        assert payload["model_info"]["mode"] == "chat"
        assert payload["model_info"]["input_cost_per_token"] == 0.0

    del_resp = MagicMock(status_code=200)
    with patch("litellm_manager.requests.post", return_value=del_resp) as mock_post:
        ok, _ = mgr.unregister_model("mdl-123")
        assert ok is True
        assert mock_post.call_args.kwargs["json"] == {"id": "mdl-123"}


def test_register_model_with_llama_server_metadata(monkeypatch):
    monkeypatch.delenv("LITELLM_DEFAULT_MAX_OUTPUT_TOKENS", raising=False)
    mgr = LiteLLMManager(proxy_url="http://127.0.0.1:4000", master_key="sk-test", managed=False)

    mock_resp = MagicMock(status_code=200)
    mock_resp.json.return_value = {"model_id": "mdl-456"}
    metadata = {
        "n_ctx": 32768,
        "total_slots": 2,
        "supports_vision": True,
        "supports_function_calling": True,
        "supports_reasoning": True,
        "n_ctx_train": 131072,
        "mtp_enabled": True,
    }
    with patch("litellm_manager.requests.post", return_value=mock_resp) as mock_post:
        ok, model_id = mgr.register_model("gemma-4", "192.168.1.7", 8100, is_local=False, metadata=metadata)
        assert ok is True
        assert model_id == "mdl-456"
        mi = mock_post.call_args.kwargs["json"]["model_info"]
        assert mi["max_input_tokens"] == 32768
        assert mi["max_tokens"] == 32768
        assert mi["max_output_tokens"] == 32768
        assert mi["supports_vision"] is True
        assert mi["supports_function_calling"] is True
        assert mi["supports_reasoning"] is True
        assert mi["total_slots"] == 2
        assert mi["n_ctx_train"] == 131072
        assert mi["mtp_enabled"] is True
        assert mi["input_cost_per_token"] == 0.0
        assert mi["output_cost_per_token"] == 0.0


def test_cleanup_stale_models_only_removes_managed_entries():
    mgr = LiteLLMManager(proxy_url="http://127.0.0.1:4000", master_key="sk-test", managed=False)

    info_resp = MagicMock(status_code=200)
    info_resp.json.return_value = {
        "data": [
            {"model_info": {"id": "stale-1", "managed_by": MANAGED_BY_TAG}},
            {"model_info": {"id": "user-manual", "managed_by": "OtherTool"}},
        ]
    }
    del_resp = MagicMock(status_code=200)

    with (
        patch("litellm_manager.requests.get", return_value=info_resp),
        patch("litellm_manager.requests.post", return_value=del_resp) as mock_post,
    ):
        removed = mgr.cleanup_stale_models()
        assert removed == 1
        assert mock_post.call_count == 1
        assert mock_post.call_args.kwargs["json"] == {"id": "stale-1"}


def test_external_start_and_stop():
    mgr = LiteLLMManager(proxy_url="http://127.0.0.1:4000", master_key="sk-test", managed=False)

    info_resp = MagicMock(status_code=200)
    info_resp.json.return_value = {"data": []}
    with patch("litellm_manager.requests.get", return_value=info_resp):
        assert mgr.start() is True
        assert mgr.is_running is True

    del_resp = MagicMock(status_code=200)
    with patch("litellm_manager.requests.post", return_value=del_resp) as mock_post:
        mgr.stop({"0-8100": {"litellm_model_id": "mdl-999"}})
        assert mgr.is_running is False
        assert mock_post.call_args.kwargs["json"] == {"id": "mdl-999"}
