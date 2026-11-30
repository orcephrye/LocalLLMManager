import os
from unittest.mock import MagicMock, patch

import nodes


def test_parse_device_line():
    vulkan = nodes.parse_device_line(
        "Vulkan0: AMD Radeon 890M Graphics (RADV STRIX1) (24266 MiB, 21575 MiB free)"
    )
    assert vulkan == {
        "device_id": "Vulkan0",
        "device_name": "AMD Radeon 890M Graphics (RADV STRIX1)",
        "memory_info": "24266 MiB, 21575 MiB free",
        "raw": "Vulkan0: AMD Radeon 890M Graphics (RADV STRIX1) (24266 MiB, 21575 MiB free)",
    }

    no_mem = nodes.parse_device_line("CPU0: AMD Ryzen AI 9")
    assert no_mem["device_id"] == "CPU0"
    assert no_mem["device_name"] == "AMD Ryzen AI 9"
    assert no_mem["memory_info"] == "N/A"

    assert nodes.parse_device_line("Available devices") is None


def test_run_remote_agent_parses_json_and_handles_errors():
    node = {"id": 1, "host": "192.168.1.7", "model_dir": "/home/rye/models", "is_local": False}

    with patch("nodes.run_ssh_command", return_value=(0, 'noise\n["org/model.gguf"]\n', "")) as mock_ssh:
        ok, data = nodes.run_remote_agent(node, "list-models")
        assert ok is True
        assert data == ["org/model.gguf"]
        called_cmd = mock_ssh.call_args[0][1]
        assert "node_agent.py" in called_cmd
        assert "--model-dir /home/rye/models" in called_cmd

    with patch("nodes.run_ssh_command", return_value=(1, '{"success": false, "message": "Boom"}', "")):
        ok, err = nodes.run_remote_agent(node, "download", "--repo-id", "x/y")
        assert ok is False
        assert err == "Boom"


def test_sync_code_to_node_includes_all_python_modules():
    mock_res = MagicMock(returncode=0, stdout="", stderr="")
    node = {"is_local": False, "username": "rye", "host": "192.168.1.7", "keyfile": "/tmp/k"}

    with patch("nodes.subprocess.run", return_value=mock_res) as mock_run:
        ok, msg = nodes.sync_code_to_node(node)
        assert ok is True, msg
        scp_args = mock_run.call_args_list[0][0][0]
        synced = {os.path.basename(arg) for arg in scp_args if arg.endswith(".py")}
        expected = {
            "app.py",
            "config.py",
            "db.py",
            "model_store.py",
            "nodes.py",
            "node_agent.py",
            "llama_runner.py",
            "litellm_manager.py",
            "ggufvramestimator.py",
        }
        assert expected.issubset(synced)
