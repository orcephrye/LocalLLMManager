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

    del_resp = MagicMock(status_code=200)
    with patch("litellm_manager.requests.post", return_value=del_resp) as mock_post:
        ok, _ = mgr.unregister_model("mdl-123")
        assert ok is True
        assert mock_post.call_args.kwargs["json"] == {"id": "mdl-123"}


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
