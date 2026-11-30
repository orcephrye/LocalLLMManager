import model_store


def test_format_size():
    assert model_store.format_size(None) == "Unknown"
    assert model_store.format_size(512) == "512.00 B"
    assert model_store.format_size(1024) == "1.00 KB"
    assert model_store.format_size(1024**3) == "1.00 GB"


def test_is_path_in_model_dir():
    base = "/home/rye/models"
    assert model_store.is_path_in_model_dir("/home/rye/models/org/model.gguf", base) is True
    assert model_store.is_path_in_model_dir("/home/rye/models", base) is False
    assert model_store.is_path_in_model_dir("/home/rye/models_evil/model.gguf", base) is False
    assert model_store.is_path_in_model_dir("/home/rye/models/../etc/passwd", base) is False
    assert model_store.is_path_in_model_dir("", base) is False


def test_get_local_models_and_repos(tmp_path):
    org_dir = tmp_path / "unsloth" / "gemma"
    org_dir.mkdir(parents=True)
    (org_dir / "gemma-Q4_K_M.gguf").write_bytes(b"1234")
    (org_dir / "mmproj-BF16.gguf").write_bytes(b"56")
    (org_dir / "split-00001-of-00002.gguf").write_bytes(b"ab")
    (org_dir / "split-00002-of-00002.gguf").write_bytes(b"cd")

    hidden = tmp_path / ".hidden"
    hidden.mkdir()
    (hidden / "ignored.gguf").write_bytes(b"xx")

    models = sorted(model_store.get_local_models(str(tmp_path)))
    assert models == [
        "unsloth/gemma/gemma-Q4_K_M.gguf",
        "unsloth/gemma/split-00001-of-00002.gguf",
    ]

    assert model_store.find_mmproj_file(str(org_dir)) == str(org_dir / "mmproj-BF16.gguf")

    repos = model_store.get_local_repos_and_files(str(tmp_path))
    assert len(repos) == 1
    assert repos[0]["repo_name"] == "unsloth/gemma"
    assert repos[0]["total_size_bytes"] == 10


def test_delete_local_file_and_repo(tmp_path):
    repo_dir = tmp_path / "org" / "repo"
    repo_dir.mkdir(parents=True)
    f1 = repo_dir / "a.gguf"
    f1.write_bytes(b"hello")

    ok, _ = model_store.delete_local_file(str(f1))
    assert ok is True
    assert not f1.exists()

    (repo_dir / "b.gguf").write_bytes(b"world")
    ok_repo, _ = model_store.delete_local_repo(str(repo_dir), str(tmp_path))
    assert ok_repo is True
    assert not repo_dir.exists()
    # Empty parent "org" should also be cleaned up
    assert not (tmp_path / "org").exists()
