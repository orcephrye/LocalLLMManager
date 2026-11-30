import os
import stat

import config


def test_parse_space_separated_env(monkeypatch):
    monkeypatch.setenv("TEST_LIST", 'host1 "path with spaces" host2')
    assert config.parse_space_separated_env("TEST_LIST") == ["host1", "path with spaces", "host2"]

    monkeypatch.delenv("TEST_LIST", raising=False)
    assert config.parse_space_separated_env("TEST_LIST") == []


def test_check_default_env_and_ensure_secrets(tmp_path):
    config.check_default_env(str(tmp_path))
    env_file = tmp_path / ".env"
    assert env_file.exists()
    content = env_file.read_text()
    assert "APP_SECRET_KEY=" in content
    assert "LITELLM_MASTER_KEY=" in content
    assert "LITELLM_SALT_KEY=" in content

    if os.name == "posix":
        assert stat.S_IMODE(os.stat(env_file).st_mode) == 0o600

    # Strip APP_SECRET_KEY and confirm ensure_env_secrets restores it
    env_file.write_text("APP_PORT=5001\n")
    config.ensure_env_secrets(str(tmp_path))
    updated = env_file.read_text()
    assert "APP_SECRET_KEY=" in updated
    assert "LITELLM_MASTER_KEY=" in updated
    assert "LITELLM_SALT_KEY=" in updated


def test_load_nodes_config_and_update_env(tmp_path, monkeypatch):
    monkeypatch.setenv("USE_LOCAL_NODE", "true")
    monkeypatch.setenv("NODE_HOSTNAMES", "10.0.0.2")
    monkeypatch.setenv("NODE_USERNAMES", "alice")
    monkeypatch.setenv("NODE_KEYFILES", "/home/alice/.ssh/id_ed25519")
    monkeypatch.setenv("REMOTE_MODEL_DIRS", "/srv/models")
    monkeypatch.setenv("REMOTE_LLAMA_BIN_PATHS", "/usr/local/bin")

    nodes = config.load_nodes_config(model_dir="/local/models", llama_bin_path="/local/bin")
    assert len(nodes) == 2
    assert nodes[0]["is_local"] is True
    assert nodes[0]["id"] == 0
    assert nodes[1]["host"] == "10.0.0.2"
    assert nodes[1]["is_local"] is False

    # Test rewriting remote nodes into .env
    env_file = tmp_path / ".env"
    env_file.write_text("# NODE_HOSTNAMES=\n")
    config.update_nodes_env([nodes[1]], app_dir=str(tmp_path))
    written = env_file.read_text()
    assert "NODE_HOSTNAMES=10.0.0.2" in written
    assert "REMOTE_MODEL_DIRS=/srv/models" in written
