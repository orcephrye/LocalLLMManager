import sqlite3

import pytest

import db


@pytest.mark.parametrize(
    ("filename", "expected"),
    [
        ("gemma-4-31B-it-Q4_K_M.gguf", "Q4_K_M"),
        ("llama-3.1-8B-IQ4_XS.gguf", "IQ4"),
        ("qwen2.5-7b-BF16.gguf", "BF16"),
        ("mistral-7b-F16.gguf", "F16"),
        ("random_model.gguf", "unknown"),
    ],
)
def test_parse_quantization(filename, expected):
    assert db.parse_quantization(filename) == expected


def test_db_init_custom_args_and_search(tmp_path):
    db_path = str(tmp_path / "test_models.db")
    db.init_db(db_path)

    db.save_custom_args("org/model-Q4_K_M.gguf", "-c 16384 --temp 0.7", db_path)
    args = db.get_all_custom_args(db_path)
    assert args == {"org/model-Q4_K_M.gguf": "-c 16384 --temp 0.7"}

    # Insert sample model rows and verify search
    with sqlite3.connect(db_path) as conn:
        conn.execute(
            "INSERT INTO gguf_models (repo_id, filename, quantization) VALUES (?, ?, ?)",
            ("unsloth/gemma-4-GGUF", "gemma-4-Q4_K_M.gguf", "Q4_K_M"),
        )
        conn.execute(
            "INSERT INTO gguf_models (repo_id, filename, quantization) VALUES (?, ?, ?)",
            ("bartowski/llama-3-GGUF", "llama-3-Q8_0.gguf", "Q8_0"),
        )

    all_rows = db.search_models_db("", db_path)
    assert len(all_rows) == 2

    gemma_rows = db.search_models_db("gemma", db_path)
    assert len(gemma_rows) == 1
    assert gemma_rows[0]["repo_id"] == "unsloth/gemma-4-GGUF"
