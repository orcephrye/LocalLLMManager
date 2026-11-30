import logging
import os
import shutil

from huggingface_hub import HfApi, hf_hub_download

from config import MULTI_PART_REGEX

logger = logging.getLogger(__name__)


def format_size(size_bytes: float | int | None) -> str:
    if size_bytes is None:
        return "Unknown"
    size = float(size_bytes)
    for unit in ["B", "KB", "MB", "GB", "TB"]:
        if size < 1024.0:
            return f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{size:.2f} PB"


def is_path_in_model_dir(path: str | None, base_dir: str) -> bool:
    """Returns True if `path` resolves strictly inside `base_dir` (not equal to `base_dir`)."""
    if not path or not base_dir:
        return False
    abs_path = os.path.abspath(path)
    abs_base = os.path.abspath(base_dir)
    try:
        return os.path.commonpath([abs_path, abs_base]) == abs_base and abs_path != abs_base
    except ValueError:
        return False


def get_local_models(model_dir: str) -> list[str]:
    """Finds all .gguf files in model_dir recursively (skipping mmproj and secondary split shards)."""
    models = []
    if not os.path.exists(model_dir):
        return models
    for root, dirs, files in os.walk(model_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for filename in files:
            if filename.endswith(".gguf"):
                if "mmproj" in filename.lower():
                    continue
                rel_path = os.path.relpath(os.path.join(root, filename), model_dir)
                rel_path = rel_path.replace(os.path.sep, "/")
                if MULTI_PART_REGEX.findall(filename):
                    if "00001-of-" in filename:
                        models.append(rel_path)
                    continue
                models.append(rel_path)
    return models


def get_local_repos_and_files(model_dir: str) -> list[dict]:
    """Lists all repositories and files stored under model_dir with sizes and symlink status."""
    repos = {}
    if not os.path.exists(model_dir):
        return []

    for root, dirs, files in os.walk(model_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]

        rel_dir = os.path.relpath(root, model_dir)
        repo_name = "Root" if rel_dir == "." else rel_dir.replace(os.path.sep, "/")

        for file in files:
            file_path = os.path.join(root, file)
            real_path = os.path.realpath(file_path) if os.path.islink(file_path) else file_path

            size_bytes = os.path.getsize(real_path) if os.path.exists(real_path) else 0

            file_entry = {
                "name": file,
                "rel_path": os.path.relpath(file_path, model_dir).replace(os.path.sep, "/"),
                "abs_path": file_path,
                "size_bytes": size_bytes,
                "size_str": format_size(size_bytes),
                "is_symlink": os.path.islink(file_path),
            }

            if repo_name not in repos:
                repos[repo_name] = {
                    "repo_name": repo_name,
                    "repo_path": root,
                    "files": [],
                    "total_size_bytes": 0,
                }
            repos[repo_name]["files"].append(file_entry)
            repos[repo_name]["total_size_bytes"] += size_bytes

    repo_list = list(repos.values())
    for r in repo_list:
        r["total_size_str"] = format_size(r["total_size_bytes"])

    repo_list.sort(key=lambda x: (x["repo_name"] == "Root", x["repo_name"]))
    return repo_list


def get_disk_space_info(model_dir: str) -> dict[str, str]:
    try:
        total, used, free = shutil.disk_usage(model_dir)
        return {
            "total": format_size(total),
            "used": format_size(used),
            "free": format_size(free),
            "used_pct": f"{(used / total) * 100:.1f}%" if total > 0 else "0%",
        }
    except Exception as e:
        logger.error(f"Error getting disk usage: {e}")
        return {
            "total": "Unknown",
            "used": "Unknown",
            "free": "Unknown",
            "used_pct": "0%",
        }


def delete_local_file(file_path: str) -> tuple[bool, str]:
    try:
        if os.path.islink(file_path):
            real_path = os.path.realpath(file_path)
            if os.path.exists(real_path):
                os.remove(real_path)
            os.remove(file_path)
        else:
            if os.path.exists(file_path):
                os.remove(file_path)
        return True, "File deleted successfully."
    except Exception as e:
        return False, str(e)


def delete_local_repo(repo_dir: str, model_dir: str) -> tuple[bool, str]:
    try:
        if not os.path.exists(repo_dir):
            return False, "Repository directory does not exist."

        for root, dirs, files in os.walk(repo_dir, topdown=False):
            for file in files:
                file_path = os.path.join(root, file)
                if os.path.islink(file_path):
                    real_path = os.path.realpath(file_path)
                    if os.path.exists(real_path):
                        os.remove(real_path)
                    os.remove(file_path)
                else:
                    os.remove(file_path)
            for d in dirs:
                os.rmdir(os.path.join(root, d))
        os.rmdir(repo_dir)

        # Clean up any empty parent directories up to model_dir
        abs_model_dir = os.path.abspath(model_dir)
        parent = os.path.dirname(repo_dir)
        while parent and os.path.abspath(parent) != abs_model_dir and len(os.path.abspath(parent)) > len(abs_model_dir):
            try:
                if not os.listdir(parent):
                    os.rmdir(parent)
                    parent = os.path.dirname(parent)
                else:
                    break
            except Exception:
                break

        return True, "Repository deleted successfully."
    except Exception as e:
        return False, str(e)


def find_mmproj_file(model_dir_path: str) -> str | None:
    """Finds a companion mmproj*.gguf file in model_dir_path, preferring mmproj-BF16.gguf."""
    if not os.path.exists(model_dir_path):
        return None
    bf16_path = os.path.join(model_dir_path, "mmproj-BF16.gguf")
    if os.path.exists(bf16_path):
        return bf16_path
    for f in os.listdir(model_dir_path):
        if f.startswith("mmproj") and f.endswith(".gguf"):
            return os.path.join(model_dir_path, f)
    return None


def search_huggingface(query: str) -> tuple[list, str | None]:
    """Searches Hugging Face for GGUF models supporting llama.cpp. Returns (models, error_or_None)."""
    api = HfApi()
    try:
        logger.info(f"Searching Hugging Face for '{query}'...")
        models = list(
            api.list_models(
                search=query,
                filter="gguf",
                apps="llama.cpp",
                sort="downloads",
                limit=200,
            )
        )
        return models, None
    except Exception as e:
        logger.error(f"Error searching Hugging Face: {e}")
        return [], str(e)


def list_gguf_files(repo_id: str) -> tuple[list[str], str | None]:
    """Lists GGUF files for a given Hugging Face repository. Returns (files, error_or_None)."""
    api = HfApi()
    try:
        logger.info(f"Listing GGUF files for repo: {repo_id}")
        repo_info = api.repo_info(repo_id, files_metadata=True)
        gguf_files = [sibling.rfilename for sibling in repo_info.siblings if sibling.rfilename.endswith(".gguf")]
        return gguf_files, None
    except Exception as e:
        logger.error(f"Error listing files for repo {repo_id}: {e}")
        return [], str(e)


def download_model_from_hf(
    repo_id: str,
    model_dir: str,
    filename: str | None = None,
    quant_tag: str | None = None,
) -> tuple[bool, str, str | None]:
    """
    Downloads a GGUF model and its companion mmproj files from Hugging Face.
    Returns (success, filename_or_error, mmproj_filename_or_None).
    """
    if not repo_id:
        return False, "Repo ID is required.", None

    try:
        api = HfApi()

        if not filename and quant_tag:
            repo_info = api.repo_info(repo_id)
            matching_files = [
                sibling.rfilename
                for sibling in repo_info.siblings
                if sibling.rfilename.endswith(".gguf")
                and "mmproj" not in sibling.rfilename.lower()
                and quant_tag.lower() in sibling.rfilename.lower()
            ]
            if not matching_files:
                return False, f"No GGUF file matching quantization tag '{quant_tag}' found in repo '{repo_id}'.", None

            filename = matching_files[0]
            for mf in matching_files:
                if quant_tag in mf:
                    filename = mf
                    break

        if not filename:
            return False, "Filename or Quant Tag is required.", None

        target_dir = os.path.join(model_dir, repo_id)
        os.makedirs(target_dir, exist_ok=True)
        dest_model_path = os.path.join(target_dir, filename)

        if os.path.exists(dest_model_path) or os.path.islink(dest_model_path):
            logger.info(f"Model file {filename} already exists at {dest_model_path}. Skipping download.")
        else:
            logger.info(f"Downloading {filename} from {repo_id} to standard cache...")
            cached_model_path = hf_hub_download(repo_id=repo_id, filename=filename)
            if os.path.exists(dest_model_path) or os.path.islink(dest_model_path):
                os.remove(dest_model_path)
            os.symlink(cached_model_path, dest_model_path)

        mmproj_filename = None
        try:
            repo_info = api.repo_info(repo_id)
            sibling_names = [sibling.rfilename for sibling in repo_info.siblings]

            def find_sibling(target: str) -> str | None:
                for name in sibling_names:
                    if name == target or name.endswith("/" + target):
                        return name
                return None

            for target_opts in [
                ("mmproj-BF16.gguf", "mmproj-bf16.gguf"),
                ("mmproj-F16.gguf", "mmproj-f16.gguf"),
                ("mmproj-F32.gguf", "mmproj-f32.gguf"),
            ]:
                for opt in target_opts:
                    found = find_sibling(opt)
                    if found:
                        mmproj_filename = found
                        break
                if mmproj_filename:
                    break

            if mmproj_filename:
                local_mmproj_path = os.path.join(target_dir, mmproj_filename)
                if os.path.exists(local_mmproj_path) or os.path.islink(local_mmproj_path):
                    logger.info(f"mmproj file {mmproj_filename} already exists at {local_mmproj_path}. Skipping download.")
                else:
                    logger.info(f"Downloading mmproj file {mmproj_filename} from {repo_id} to standard cache...")
                    cached_mmproj_path = hf_hub_download(repo_id=repo_id, filename=mmproj_filename)
                    if os.path.exists(local_mmproj_path) or os.path.islink(local_mmproj_path):
                        os.remove(local_mmproj_path)
                    os.symlink(cached_mmproj_path, local_mmproj_path)
                    logger.info(f"Downloaded and symlinked mmproj file {mmproj_filename} successfully.")
        except Exception as mm_err:
            logger.warning(f"Could not check or download mmproj file: {mm_err}")

        logger.info("Download complete.")
        return True, filename, mmproj_filename

    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        return False, str(e), None
