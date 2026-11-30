import contextlib
import logging
import re
import sqlite3
from time import sleep

from huggingface_hub import HfApi

from config import DATABASE_FILE

logger = logging.getLogger(__name__)


def init_db(db_file: str = DATABASE_FILE) -> None:
    """Initializes the SQLite database and tables."""
    try:
        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            with conn:
                c = conn.cursor()
                c.execute("""
                CREATE TABLE IF NOT EXISTS gguf_models (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    repo_id TEXT NOT NULL,
                    filename TEXT NOT NULL,
                    quantization TEXT,
                    last_scanned TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
                    UNIQUE(repo_id, filename)
                )
                """)
                c.execute("CREATE INDEX IF NOT EXISTS idx_repo_id ON gguf_models (repo_id)")
                c.execute("CREATE INDEX IF NOT EXISTS idx_quantization ON gguf_models (quantization)")

                c.execute("""
                CREATE TABLE IF NOT EXISTS model_args (
                    model_filename TEXT PRIMARY KEY,
                    custom_args TEXT
                )
                """)
        logger.info("Database initialized successfully.")
    except Exception as e:
        logger.error(f"Error initializing database: {e}")


def parse_quantization(filename: str) -> str:
    """Parses the quantization type from a GGUF filename using regex."""
    match = re.search(
        r"^.*-(?P<Quant>TQ[0-8]_[0-8]|BF16|Q[0-8]_([0-8]|K_?\S{0,2})|IQ[0-8]|F16|F32).*\.gguf$",
        filename,
        re.IGNORECASE,
    )
    if match:
        return match.group(1).upper()
    return "unknown"


def update_model_database(db_file: str = DATABASE_FILE) -> None:
    """Scans Hugging Face for GGUF models and updates the local database."""
    logger.info("Starting Hugging Face model scan...")
    api = HfApi()

    try:
        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            with conn:
                c = conn.cursor()
                fetch_failure_count = 0
                models = api.list_models(filter="gguf", apps="llama.cpp", sort="downloads", limit=500)

                for model in models:
                    repo_id = getattr(model, "modelId", "")
                    logger.debug(f"Scanning repo: {repo_id}")
                    try:
                        repo_info = api.repo_info(repo_id, files_metadata=True)
                        if repo_info.siblings:
                            for sibling in repo_info.siblings:
                                filename = sibling.rfilename
                                if filename.endswith(".gguf"):
                                    quant = parse_quantization(filename)
                                    c.execute(
                                        """
                                        INSERT OR IGNORE INTO gguf_models (repo_id, filename, quantization)
                                        VALUES (?, ?, ?)
                                        """,
                                        (repo_id, filename, quant),
                                    )
                        fetch_failure_count = 0
                    except Exception as e:
                        logger.warning(f"Could not scan repo {repo_id}: {e}")
                        fetch_failure_count += 1
                        if fetch_failure_count > 3:
                            logger.error("Too many failures, stopping scan...")
                            break
                    finally:
                        sleep(0.01)
        logger.info("Database update complete.")
    except Exception as e:
        logger.error(f"Failed to fetch models from Hugging Face: {e}")
        raise


def search_models_db(query: str, db_file: str = DATABASE_FILE) -> list[sqlite3.Row]:
    """Searches the local SQLite database for models."""
    try:
        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            conn.row_factory = sqlite3.Row
            c = conn.cursor()

            if not query:
                c.execute("SELECT * FROM gguf_models ORDER BY id DESC LIMIT 100")
            else:
                search_term = f"%{query}%"
                c.execute(
                    """
                    SELECT * FROM gguf_models
                    WHERE repo_id LIKE ? OR filename LIKE ? OR quantization LIKE ?
                    ORDER BY repo_id
                    LIMIT 200
                    """,
                    (search_term, search_term, search_term),
                )

            return c.fetchall()
    except Exception as e:
        logger.error(f"Error searching database: {e}")
        return []


def get_all_custom_args(db_file: str = DATABASE_FILE) -> dict[str, str]:
    """Fetches all saved custom arguments from the database."""
    args_dict = {}
    try:
        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            conn.row_factory = sqlite3.Row
            with conn:
                c = conn.cursor()
                c.execute("""
                CREATE TABLE IF NOT EXISTS model_args (
                    model_filename TEXT PRIMARY KEY,
                    custom_args TEXT
                )
                """)
                c.execute("SELECT model_filename, custom_args FROM model_args")
                results = c.fetchall()
            for row in results:
                args_dict[row["model_filename"]] = row["custom_args"]
        return args_dict
    except Exception as e:
        logger.error(f"Error fetching custom args: {e}")
        return {}


def save_custom_args(model_file: str, custom_args_str: str, db_file: str = DATABASE_FILE) -> None:
    """Persists custom llama-server arguments for a model filename."""
    try:
        with contextlib.closing(sqlite3.connect(db_file)) as conn:
            with conn:
                c = conn.cursor()
                c.execute(
                    """
                    INSERT OR REPLACE INTO model_args (model_filename, custom_args)
                    VALUES (?, ?)
                    """,
                    (model_file, custom_args_str),
                )
        logger.info(f"Saved custom args for {model_file}")
    except Exception as e:
        logger.error(f"Failed to save custom args for {model_file}: {e}")
