import threading
from unittest.mock import patch

import pytest

import app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(app, "MODEL_DIR", str(tmp_path))
    monkeypatch.setattr(
        app,
        "NODES",
        [
            {"id": 0, "host": "localhost", "is_local": True, "is_active": True, "model_dir": str(tmp_path), "llama_bin_path": ""},
            {"id": 1, "host": "192.168.1.7", "is_local": False, "is_active": True, "model_dir": "/home/rye/models", "llama_bin_path": "/bin"},
        ],
    )
    app.llm_server_contexts.clear()
    app.background_downloads.clear()
    app.app.config["TESTING"] = True
    return app.app.test_client()


def test_pages_render(client):
    for route in ["/", "/browse", "/manage", "/nodes", "/status"]:
        resp = client.get(route)
        assert resp.status_code == 200, f"{route} returned {resp.status_code}"


def test_metrics_and_unload_multi_node_same_port(client):
    app.llm_server_contexts["0-8100"] = {
        "context_id": "0-8100",
        "process": None,
        "node_id": 0,
        "remote_pid": None,
        "name": "local.gguf",
        "alias": "local-model",
        "port": 8100,
        "host": "localhost",
        "metrics_thread_stderr": None,
        "metrics_thread_stdout": None,
        "metrics": {"total_requests": 2, "last_tps": 25.0, "average_tps": 25.0},
    }
    app.llm_server_contexts["1-8100"] = {
        "context_id": "1-8100",
        "process": None,
        "node_id": 1,
        "remote_pid": None,
        "name": "remote.gguf",
        "alias": "remote-model",
        "port": 8100,
        "host": "192.168.1.7",
        "metrics_thread_stderr": None,
        "metrics_thread_stdout": None,
        "metrics": {"total_requests": 4, "last_tps": 60.0, "average_tps": 55.0},
    }

    r0 = client.get("/api/metrics?context_id=0-8100")
    r1 = client.get("/api/metrics?context_id=1-8100")
    assert r0.status_code == 200 and r0.get_json()["last_tps"] == 25.0
    assert r1.status_code == 200 and r1.get_json()["last_tps"] == 60.0

    # Legacy port parameter still resolves
    r_legacy = client.get("/api/metrics?port=8100")
    assert r_legacy.status_code == 200

    # Unload only node 1's context
    ru = client.post("/unload", data={"context_id": "1-8100"})
    assert ru.status_code == 302
    assert "1-8100" not in app.llm_server_contexts
    assert "0-8100" in app.llm_server_contexts


def test_remote_api_and_security_guards(client):
    with patch("app.run_remote_agent", return_value=(True, ["org/remote.gguf"])):
        r = client.get("/api/node_models?node_id=1")
        assert r.status_code == 200
        assert r.get_json() == ["org/remote.gguf"]

    with patch("app.run_remote_agent", return_value=(True, {"training_context": 32768, "16384": "11 GB"})):
        r = client.get("/api/estimate_vram?filename=org/remote.gguf&node_id=1")
        assert r.status_code == 200
        assert r.get_json()["training_context"] == 32768

    with patch("app.run_remote_agent") as mock_agent, patch("app.run_ssh_command") as mock_ssh:
        # Path traversal blocked before SSH/agent calls
        assert client.post("/delete_file", data={"node_id": "1", "file_path": "/etc/passwd"}).status_code == 302
        assert client.post("/delete_repo", data={"node_id": "1", "repo_path": "/home/rye/models_evil/x"}).status_code == 302
        assert client.post("/load", data={"node_id": "1", "model_file": "../../etc/passwd"}).status_code == 302
        assert client.get("/api/estimate_vram?filename=../../etc/passwd&node_id=1").status_code == 400
        assert not mock_agent.called
        assert not mock_ssh.called


def test_index_escapes_script_tag_in_custom_args(client):
    with patch("app.get_all_custom_args", return_value={"evil.gguf": "</script><script>alert(1)</script>"}):
        resp = client.get("/")
        assert resp.status_code == 200
        html = resp.get_data(as_text=True)
        assert "</script><script>alert(1)</script>" not in html
        assert "\\u003c/script\\u003e" in html


def test_refresh_cache_runs_in_background_and_reports_status(client):
    started = threading.Event()
    release = threading.Event()

    def slow_scan(_db_file):
        started.set()
        release.wait(timeout=5)

    with app.cache_refresh_lock:
        app.cache_refresh_state.update({"status": "idle", "message": "", "updated_at": None})

    with patch("app.update_model_database", side_effect=slow_scan) as mock_scan:
        resp = client.post("/refresh_cache")
        assert resp.status_code == 302
        assert started.wait(timeout=2)

        # Status should report running, and duplicate POST should not spawn a second scan
        st = client.get("/api/refresh_cache_status").get_json()
        assert st["status"] == "running"

        resp_dup = client.post("/refresh_cache")
        assert resp_dup.status_code == 302
        assert mock_scan.call_count == 1

        release.set()

    # Wait briefly for daemon thread to finish
    for _ in range(50):
        st = client.get("/api/refresh_cache_status").get_json()
        if st["status"] == "completed":
            break
        threading.Event().wait(0.02)

    assert st["status"] == "completed"


def test_api_repo_quants_and_list_files_route(client):
    fake_grouped = {
        "repo_id": "unsloth/gemma-4-E2B-it-GGUF",
        "quants": [
            {
                "quant": "UD-Q4_K_XL",
                "files": ["gemma-4-E2B-it-UD-Q4_K_XL.gguf"],
                "num_parts": 1,
                "total_size_bytes": 3_184_496_736,
                "total_size_str": "2.97 GB",
            }
        ],
        "companions": {
            "mmproj": "mmproj-BF16.gguf",
            "mtp": "mtp-gemma-4-E2B-it.gguf",
            "dflash": None,
            "eagle3": None,
        },
    }

    with patch("app.list_repo_quants", return_value=(fake_grouped, None)):
        r_api = client.get("/api/repo_quants?repo_id=unsloth/gemma-4-E2B-it-GGUF:UD-Q4_K_XL")
        assert r_api.status_code == 200
        payload = r_api.get_json()
        assert payload["repo_id"] == "unsloth/gemma-4-E2B-it-GGUF"
        assert payload["requested_quant"] == "UD-Q4_K_XL"
        assert payload["quants"][0]["quant"] == "UD-Q4_K_XL"
        assert payload["companions"] == {"mmproj": "mmproj-BF16.gguf", "mtp": "mtp-gemma-4-E2B-it.gguf"}

        r_page = client.get("/list_files?repo_id=unsloth/gemma-4-E2B-it-GGUF")
        assert r_page.status_code == 200
        html = r_page.get_data(as_text=True)
        assert "UD-Q4_K_XL" in html
        assert "mmproj-BF16.gguf" in html
        assert "mtp-gemma-4-E2B-it.gguf" in html


def test_api_model_capabilities_and_load_with_mtp(client, tmp_path):
    repo_dir = tmp_path / "unsloth" / "gemma"
    repo_dir.mkdir(parents=True)
    model_file = repo_dir / "gemma-UD-Q4_K_XL.gguf"
    model_file.write_bytes(b"GGUF")
    rel_model = "unsloth/gemma/gemma-UD-Q4_K_XL.gguf"

    # Without MTP file
    r_no = client.get(f"/api/model_capabilities?filename={rel_model}&node_id=0")
    assert r_no.status_code == 200
    assert r_no.get_json() == {"mtp_supported": False, "mtp_file": None}

    # Add MTP file
    mtp_file = repo_dir / "mtp-gemma.gguf"
    mtp_file.write_bytes(b"MTP")
    r_yes = client.get(f"/api/model_capabilities?filename={rel_model}&node_id=0")
    assert r_yes.status_code == 200
    assert r_yes.get_json() == {"mtp_supported": True, "mtp_file": "mtp-gemma.gguf"}

    # Traversal rejected
    r_bad = client.get("/api/model_capabilities?filename=../../etc/passwd&node_id=0")
    assert r_bad.status_code == 400

    # Remote capabilities
    with patch("app.run_remote_agent", return_value=(True, {"mtp": "/home/rye/models/org/mtp-gemma.gguf"})):
        r_rem = client.get("/api/model_capabilities?filename=org/gemma.gguf&node_id=1")
        assert r_rem.status_code == 200
        assert r_rem.get_json() == {"mtp_supported": True, "mtp_file": "mtp-gemma.gguf"}

    # Verify POST /load with enable_mtp=1 passes --spec-type draft-mtp and --spec-draft-model
    import io
    from unittest.mock import MagicMock

    fake_proc = MagicMock()
    fake_proc.pid = 12345
    fake_proc.poll.return_value = None
    fake_proc.stdout = io.StringIO("")
    fake_proc.stderr = io.StringIO("")

    with (
        patch("app.subprocess.Popen", return_value=fake_proc) as mock_popen,
        patch("app.wait_for_llama_server", return_value=(True, "Ready")),
        patch("app.save_custom_args"),
    ):
        resp = client.post(
            "/load",
            data={"node_id": "0", "model_file": rel_model, "enable_mtp": "1"},
        )
        assert resp.status_code == 302
        cmd = mock_popen.call_args[0][0]
        assert "--spec-type" in cmd
        assert cmd[cmd.index("--spec-type") + 1] == "draft-mtp"
        assert "--spec-draft-model" in cmd
        assert cmd[cmd.index("--spec-draft-model") + 1] == str(mtp_file)

    # Verify POST /load without enable_mtp does NOT pass MTP flags
    app.llm_server_contexts.clear()
    fake_proc.stdout = io.StringIO("")
    fake_proc.stderr = io.StringIO("")
    with (
        patch("app.subprocess.Popen", return_value=fake_proc) as mock_popen,
        patch("app.wait_for_llama_server", return_value=(True, "Ready")),
        patch("app.save_custom_args"),
    ):
        resp = client.post(
            "/load",
            data={"node_id": "0", "model_file": rel_model},
        )
        assert resp.status_code == 302
        cmd = mock_popen.call_args[0][0]
        assert "--spec-type" not in cmd
        assert "--spec-draft-model" not in cmd
