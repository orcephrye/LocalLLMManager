from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest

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


@pytest.mark.parametrize(
    ("rfilename", "expected"),
    [
        ("gemma-4-E2B-it-UD-Q4_K_XL.gguf", "UD-Q4_K_XL"),
        ("gemma-4-E2B-it-UD-IQ2_M.gguf", "UD-IQ2_M"),
        ("gemma-4-E2B-it-Q4_K_M.gguf", "Q4_K_M"),
        ("gemma-4-E2B-it-BF16.gguf", "BF16"),
        ("Q4_K_M/DeepSeek-Q4_K_M-00001-of-00003.gguf", "Q4_K_M"),
        ("UD-Q3_K_XL/model-00002-of-00004.gguf", "UD-Q3_K_XL"),
    ],
)
def test_extract_quant_label(rfilename, expected):
    assert model_store.extract_quant_label(rfilename) == expected


def test_select_companion_files_and_group_quants():
    siblings = [
        SimpleNamespace(rfilename="gemma-4-E2B-it-UD-Q4_K_XL.gguf", size=3_000_000_000),
        SimpleNamespace(rfilename="Q6_K/gemma-4-Q6_K-00001-of-00002.gguf", size=2_000_000_000),
        SimpleNamespace(rfilename="Q6_K/gemma-4-Q6_K-00002-of-00002.gguf", size=2_500_000_000),
        SimpleNamespace(rfilename="mmproj-F16.gguf", size=900_000_000),
        SimpleNamespace(rfilename="mmproj-BF16.gguf", size=950_000_000),
        SimpleNamespace(rfilename="MTP/mtp-gemma-4-E2B-it-BF16.gguf", size=170_000_000),
        SimpleNamespace(rfilename="mtp-gemma-4-E2B-it.gguf", size=97_000_000),
        SimpleNamespace(rfilename="dflash-gemma-4.gguf", size=50_000_000),
    ]

    grouped = model_store.group_repo_quants("unsloth/gemma-4-E2B-it-GGUF", siblings)
    assert grouped["companions"] == {
        "mmproj": "mmproj-BF16.gguf",
        "mtp": "mtp-gemma-4-E2B-it.gguf",
        "dflash": "dflash-gemma-4.gguf",
        "eagle3": None,
    }
    quants_by_name = {q["quant"]: q for q in grouped["quants"]}
    assert set(quants_by_name.keys()) == {"UD-Q4_K_XL", "Q6_K"}
    assert quants_by_name["Q6_K"]["num_parts"] == 2
    assert quants_by_name["Q6_K"]["total_size_bytes"] == 4_500_000_000


def test_download_model_from_hf_multi_part_and_companions(tmp_path):
    cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    models_dir = tmp_path / "models"
    models_dir.mkdir()

    siblings = [
        SimpleNamespace(rfilename="Q4_K_M/model-Q4_K_M-00001-of-00002.gguf", size=100),
        SimpleNamespace(rfilename="Q4_K_M/model-Q4_K_M-00002-of-00002.gguf", size=100),
        SimpleNamespace(rfilename="mmproj-BF16.gguf", size=50),
        SimpleNamespace(rfilename="mtp-model.gguf", size=25),
    ]
    mock_api = MagicMock()
    mock_api.repo_info.return_value = SimpleNamespace(siblings=siblings)

    def fake_download(repo_id, filename):
        cached = cache_dir / filename.replace("/", "_")
        cached.write_bytes(b"gguf-data")
        return str(cached)

    with (
        patch("model_store.HfApi", return_value=mock_api),
        patch("model_store.hf_hub_download", side_effect=fake_download),
    ):
        ok, label, companions = model_store.download_model_from_hf(
            repo_id="unsloth/demo-GGUF:Q4_K_M",
            model_dir=str(models_dir),
        )

    assert ok is True
    assert "Q4_K_M" in label
    assert companions == ["mmproj-BF16.gguf", "mtp-model.gguf"]
    repo_root = models_dir / "unsloth" / "demo-GGUF"
    assert (repo_root / "Q4_K_M" / "model-Q4_K_M-00001-of-00002.gguf").is_symlink()
    assert (repo_root / "Q4_K_M" / "model-Q4_K_M-00002-of-00002.gguf").is_symlink()
    assert (repo_root / "mmproj-BF16.gguf").is_symlink()
    assert (repo_root / "mtp-model.gguf").is_symlink()

    # Primary model list should only show shard 1 (excluding shard 2, mmproj, and mtp)
    local_models = model_store.get_local_models(str(models_dir))
    assert local_models == ["unsloth/demo-GGUF/Q4_K_M/model-Q4_K_M-00001-of-00002.gguf"]

    # find_mmproj_file should locate repo-root mmproj from inside the Q4_K_M subfolder
    found_mmproj = model_store.find_mmproj_file(str(repo_root / "Q4_K_M"), stop_dir=str(models_dir))
    assert found_mmproj == str(repo_root / "mmproj-BF16.gguf")

    # find_mtp_file should locate repo-root mtp from inside the Q4_K_M subfolder
    found_mtp = model_store.find_mtp_file(str(repo_root / "Q4_K_M"), stop_dir=str(models_dir))
    assert found_mtp == str(repo_root / "mtp-model.gguf")


def test_find_mtp_file_subfolder_priority_and_absent(tmp_path):
    repo_dir = tmp_path / "org" / "repo"
    mtp_sub = repo_dir / "MTP"
    mtp_sub.mkdir(parents=True)
    (mtp_sub / "mtp-demo-BF16.gguf").write_bytes(b"bf16")
    (mtp_sub / "mtp-demo-Q8_0.gguf").write_bytes(b"q8")

    # Prefers Q8_0 in MTP/ subfolder when no root mtp*.gguf exists
    assert model_store.find_mtp_file(str(repo_dir), stop_dir=str(tmp_path)) == str(mtp_sub / "mtp-demo-Q8_0.gguf")

    # Root mtp*.gguf takes precedence over MTP/ subfolder
    root_mtp = repo_dir / "mtp-demo.gguf"
    root_mtp.write_bytes(b"root")
    assert model_store.find_mtp_file(str(repo_dir), stop_dir=str(tmp_path)) == str(root_mtp)

    # Returns None when no MTP file exists
    empty_repo = tmp_path / "org" / "no_mtp"
    empty_repo.mkdir(parents=True)
    assert model_store.find_mtp_file(str(empty_repo), stop_dir=str(tmp_path)) is None
