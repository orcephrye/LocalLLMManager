import json
import subprocess
import sys


def _run_agent(model_dir, *args):
    return subprocess.run(
        [sys.executable, "LocalLLMManager/node_agent.py", "--model-dir", str(model_dir), *args],
        capture_output=True,
        text=True,
    )


def test_node_agent_list_and_disk_space(tmp_path):
    repo_dir = tmp_path / "org" / "repo"
    repo_dir.mkdir(parents=True)
    model_file = repo_dir / "demo-Q4_K_M.gguf"
    model_file.write_bytes(b"GGUF")
    mmproj = repo_dir / "mmproj-BF16.gguf"
    mmproj.write_bytes(b"MM")

    r_models = _run_agent(tmp_path, "list-models")
    assert r_models.returncode == 0, r_models.stderr
    assert json.loads(r_models.stdout) == ["org/repo/demo-Q4_K_M.gguf"]

    r_repos = _run_agent(tmp_path, "list-repos")
    assert r_repos.returncode == 0
    assert len(json.loads(r_repos.stdout)) == 1

    r_disk = _run_agent(tmp_path, "disk-space")
    assert r_disk.returncode == 0
    assert "used_pct" in json.loads(r_disk.stdout)

    r_mm = _run_agent(tmp_path, "find-mmproj", "--model-path", str(model_file))
    assert r_mm.returncode == 0
    assert json.loads(r_mm.stdout) == {"mmproj": str(mmproj)}

    r_no_mtp = _run_agent(tmp_path, "find-mtp", "--model-path", str(model_file))
    assert r_no_mtp.returncode == 0
    assert json.loads(r_no_mtp.stdout) == {"mtp": None}

    mtp_file = repo_dir / "mtp-demo.gguf"
    mtp_file.write_bytes(b"MTP")
    r_mtp = _run_agent(tmp_path, "find-mtp", "--model-path", str(model_file))
    assert r_mtp.returncode == 0
    assert json.loads(r_mtp.stdout) == {"mtp": str(mtp_file)}

    r_bad_mtp = _run_agent(tmp_path, "find-mtp", "--model-path", "/etc/passwd")
    assert r_bad_mtp.returncode == 0
    assert json.loads(r_bad_mtp.stdout) == {"mtp": None}


def test_node_agent_delete_and_traversal_guards(tmp_path):
    repo_dir = tmp_path / "org" / "repo"
    repo_dir.mkdir(parents=True)
    target = repo_dir / "demo.gguf"
    target.write_bytes(b"data")

    # Traversal attempts must be rejected
    r_bad_del = _run_agent(tmp_path, "delete-file", "--path", "/etc/passwd")
    assert r_bad_del.returncode == 0
    assert json.loads(r_bad_del.stdout)["success"] is False

    r_bad_vram = _run_agent(tmp_path, "estimate-vram", "--path", "/etc/passwd")
    assert r_bad_vram.returncode == 2

    # Valid delete succeeds
    r_ok_del = _run_agent(tmp_path, "delete-file", "--path", str(target))
    assert r_ok_del.returncode == 0
    assert json.loads(r_ok_del.stdout)["success"] is True
    assert not target.exists()

    # Valid repo delete succeeds
    r_ok_repo = _run_agent(tmp_path, "delete-repo", "--path", str(repo_dir))
    assert r_ok_repo.returncode == 0
    assert json.loads(r_ok_repo.stdout)["success"] is True
    assert not repo_dir.exists()
