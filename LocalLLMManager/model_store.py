import logging
import os
import re
import shutil

from huggingface_hub import HfApi, hf_hub_download

from config import MULTI_PART_REGEX

logger = logging.getLogger(__name__)

SHARD_SUFFIX_REGEX = re.compile(r"-\d{5}-of-\d{5}$", re.IGNORECASE)
QUANT_LABEL_REGEX = re.compile(
    r"(?:^|[-_.])("
    r"(?:UD-)?"
    r"(?:TQ[0-8]_[0-8]"
    r"|IQ[0-8]_(?:XXS|XS|S|M|L|NL)"
    r"|Q[0-8]_(?:K_(?:XXS|XS|S|M|L|XL)|K|[0-8])"
    r"|MXFP4(?:_MOE)?"
    r"|BF16|F16|F32)"
    r")(?=$|[-_.])",
    re.IGNORECASE,
)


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


def parse_repo_and_quant(repo_id: str, quant_tag: str | None = None) -> tuple[str, str | None]:
    """Splits llama.cpp-style 'org/repo:QUANT' syntax into (repo_id, quant_tag)."""
    cleaned_repo = (repo_id or "").strip()
    cleaned_quant = (quant_tag or "").strip() or None
    if ":" in cleaned_repo:
        repo_part, quant_part = cleaned_repo.split(":", 1)
        cleaned_repo = repo_part.strip()
        if not cleaned_quant and quant_part.strip():
            cleaned_quant = quant_part.strip()
    return cleaned_repo, cleaned_quant


def is_companion_gguf(rfilename: str) -> bool:
    """Returns True if a GGUF path is a supporting sidecar (mmproj, mtp, dflash, eagle3)."""
    norm = rfilename.replace("\\", "/").lower()
    parts = norm.split("/")
    base = parts[-1]
    dirs = set(parts[:-1])

    if "mmproj" in base or "mmproj" in dirs:
        return True
    if base.startswith(("mtp-", "mtp_", "mtp.")) or "mtp" in dirs or "-mtp-" in base or "-mtp." in base:
        return True
    if "dflash" in base or "dflash" in dirs:
        return True
    if "eagle3" in base or "eagle3" in dirs:
        return True
    return False


def select_companion_files(sibling_names: list[str]) -> dict[str, str | None]:
    """
    Selects the best supporting companion GGUF file for each category
    (mmproj, mtp, dflash, eagle3), matching llama.cpp's download behavior.
    """
    ggufs = [name for name in sibling_names if name.lower().endswith(".gguf")]
    selected: dict[str, str | None] = {
        "mmproj": None,
        "mtp": None,
        "dflash": None,
        "eagle3": None,
    }

    # 1. mmproj: BF16 -> F16 -> F32 -> root mmproj -> any mmproj
    mmproj_candidates = [n for n in ggufs if "mmproj" in os.path.basename(n).lower()]
    if mmproj_candidates:
        for preferred in ("mmproj-bf16.gguf", "mmproj-f16.gguf", "mmproj-f32.gguf"):
            match = next((n for n in mmproj_candidates if os.path.basename(n).lower() == preferred), None)
            if match:
                selected["mmproj"] = match
                break
        if not selected["mmproj"]:
            root_mm = [n for n in mmproj_candidates if "/" not in n]
            selected["mmproj"] = sorted(root_mm or mmproj_candidates)[0]

    # 2. mtp: root mtp*.gguf -> MTP/*Q8_0* -> MTP/*BF16* -> MTP/*F16* -> any mtp
    mtp_candidates = [
        n for n in ggufs
        if (
            os.path.basename(n).lower().startswith(("mtp-", "mtp_", "mtp."))
            or "mtp" in n.lower().split("/")[:-1]
            or "-mtp-" in os.path.basename(n).lower()
            or "-mtp." in os.path.basename(n).lower()
        )
    ]
    if mtp_candidates:
        root_mtp = sorted(n for n in mtp_candidates if "/" not in n)
        if root_mtp:
            selected["mtp"] = root_mtp[0]
        else:
            for tag in ("q8_0", "bf16", "f16", "f32"):
                match = next((n for n in sorted(mtp_candidates) if tag in os.path.basename(n).lower()), None)
                if match:
                    selected["mtp"] = match
                    break
            if not selected["mtp"]:
                selected["mtp"] = sorted(mtp_candidates)[0]

    # 3. dflash & eagle3 sidecars
    for key in ("dflash", "eagle3"):
        cands = [
            n for n in ggufs
            if key in os.path.basename(n).lower() or key in n.lower().split("/")[:-1]
        ]
        if cands:
            root_cands = sorted(n for n in cands if "/" not in n)
            selected[key] = (root_cands or sorted(cands))[0]

    return selected


def extract_quant_label(rfilename: str) -> str:
    """Extracts a normalized GGUF quant label (e.g., UD-Q4_K_XL, Q4_K_M, Q8_0) from a repo file path."""
    norm = rfilename.replace("\\", "/")
    parts = norm.split("/")
    base = parts[-1]
    if base.lower().endswith(".gguf"):
        base = base[:-5]
    base_no_shard = SHARD_SUFFIX_REGEX.sub("", base)

    matches = list(QUANT_LABEL_REGEX.finditer(base_no_shard))
    if matches:
        return matches[-1].group(1).upper()

    # Check parent subfolder name (e.g., Q4_K_M/model-00001-of-00003.gguf)
    for folder in reversed(parts[:-1]):
        folder_matches = list(QUANT_LABEL_REGEX.finditer(folder))
        if folder_matches:
            return folder_matches[-1].group(1).upper()

    return base_no_shard


def group_repo_quants(repo_id: str, siblings: list) -> dict:
    """
    Groups Hugging Face repo_info siblings into quant buckets and detects companion files.
    Each sibling is expected to have `.rfilename` and optional `.size`.
    """
    sibling_names = [getattr(s, "rfilename", "") for s in siblings if getattr(s, "rfilename", "")]
    companions = select_companion_files(sibling_names)

    quant_map: dict[str, dict] = {}
    for sibling in siblings:
        rfile = getattr(sibling, "rfilename", "")
        if not rfile.lower().endswith(".gguf") or is_companion_gguf(rfile):
            continue

        quant = extract_quant_label(rfile)
        size = getattr(sibling, "size", None) or 0
        if quant not in quant_map:
            quant_map[quant] = {
                "quant": quant,
                "files": [],
                "num_parts": 0,
                "total_size_bytes": 0,
            }
        quant_map[quant]["files"].append(rfile)
        quant_map[quant]["total_size_bytes"] += size

    quants = []
    for entry in quant_map.values():
        entry["files"].sort()
        entry["num_parts"] = len(entry["files"])
        entry["total_size_str"] = format_size(entry["total_size_bytes"]) if entry["total_size_bytes"] > 0 else "Unknown"
        quants.append(entry)

    quants.sort(key=lambda x: (x["total_size_bytes"] == 0, x["total_size_bytes"], x["quant"]))
    return {
        "repo_id": repo_id,
        "quants": quants,
        "companions": companions,
    }


def list_repo_quants(repo_id: str) -> tuple[dict | None, str | None]:
    """Fetches a Hugging Face repo and returns grouped GGUF quants and companion files."""
    clean_repo, _ = parse_repo_and_quant(repo_id)
    if not clean_repo:
        return None, "Repo ID is required."

    api = HfApi()
    try:
        logger.info(f"Listing GGUF quants for repo: {clean_repo}")
        repo_info = api.repo_info(clean_repo, files_metadata=True)
        grouped = group_repo_quants(clean_repo, repo_info.siblings or [])
        return grouped, None
    except Exception as e:
        logger.error(f"Error listing quants for repo {clean_repo}: {e}")
        return None, str(e)


def get_local_models(model_dir: str) -> list[str]:
    """Finds all primary .gguf files in model_dir recursively (skipping companion sidecars and secondary split shards)."""
    models = []
    if not os.path.exists(model_dir):
        return models
    for root, dirs, files in os.walk(model_dir):
        dirs[:] = [d for d in dirs if not d.startswith(".")]
        for filename in files:
            if filename.endswith(".gguf"):
                rel_path = os.path.relpath(os.path.join(root, filename), model_dir)
                rel_path = rel_path.replace(os.path.sep, "/")
                if is_companion_gguf(rel_path):
                    continue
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


def find_mmproj_file(model_dir_path: str, stop_dir: str | None = None) -> str | None:
    """
    Finds a companion mmproj*.gguf file in model_dir_path, preferring mmproj-BF16.gguf.
    If not found and stop_dir is provided, also checks the parent directory (for quant subfolders).
    """
    dirs_to_check = [model_dir_path]
    if stop_dir:
        parent = os.path.dirname(os.path.abspath(model_dir_path))
        if is_path_in_model_dir(parent, stop_dir):
            dirs_to_check.append(parent)

    for search_dir in dirs_to_check:
        if not os.path.exists(search_dir):
            continue
        bf16_path = os.path.join(search_dir, "mmproj-BF16.gguf")
        if os.path.exists(bf16_path):
            return bf16_path
        for f in sorted(os.listdir(search_dir)):
            if f.lower().startswith("mmproj") and f.lower().endswith(".gguf"):
                return os.path.join(search_dir, f)
    return None


def find_mtp_file(model_dir_path: str, stop_dir: str | None = None) -> str | None:
    """
    Finds a companion MTP (Multi-Token Prediction) GGUF file in model_dir_path
    (and its parent directory if inside stop_dir, for quant subfolders).
    Priority: root mtp*.gguf -> MTP/ subfolder (Q8_0 -> BF16 -> F16 -> F32 -> first) -> any *-mtp*.gguf.
    """
    dirs_to_check = [model_dir_path]
    if stop_dir:
        parent = os.path.dirname(os.path.abspath(model_dir_path))
        if is_path_in_model_dir(parent, stop_dir):
            dirs_to_check.append(parent)

    for search_dir in dirs_to_check:
        if not os.path.exists(search_dir):
            continue

        entries = sorted(os.listdir(search_dir))
        # 1. Root-level mtp*.gguf
        for f in entries:
            fl = f.lower()
            if fl.startswith(("mtp-", "mtp_", "mtp.")) and fl.endswith(".gguf"):
                return os.path.join(search_dir, f)

        # 2. MTP/ subfolder
        for d in entries:
            if d.lower() == "mtp":
                mtp_subdir = os.path.join(search_dir, d)
                if os.path.isdir(mtp_subdir):
                    sub_ggufs = sorted(f for f in os.listdir(mtp_subdir) if f.lower().endswith(".gguf"))
                    for tag in ("q8_0", "bf16", "f16", "f32"):
                        match = next((f for f in sub_ggufs if tag in f.lower()), None)
                        if match:
                            return os.path.join(mtp_subdir, match)
                    if sub_ggufs:
                        return os.path.join(mtp_subdir, sub_ggufs[0])

        # 3. Any *-mtp*.gguf in directory
        for f in entries:
            fl = f.lower()
            if ("-mtp-" in fl or "-mtp." in fl) and fl.endswith(".gguf"):
                return os.path.join(search_dir, f)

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


def _download_and_symlink(repo_id: str, rfilename: str, target_dir: str) -> None:
    """Downloads a single file via hf_hub_download and symlinks it under target_dir."""
    dest_path = os.path.join(target_dir, rfilename)
    os.makedirs(os.path.dirname(dest_path), exist_ok=True)
    if os.path.exists(dest_path) or os.path.islink(dest_path):
        logger.info(f"File {rfilename} already exists at {dest_path}. Skipping download.")
        return

    logger.info(f"Downloading {rfilename} from {repo_id} to standard cache...")
    cached_path = hf_hub_download(repo_id=repo_id, filename=rfilename)
    if os.path.exists(dest_path) or os.path.islink(dest_path):
        os.remove(dest_path)
    os.symlink(cached_path, dest_path)


def download_model_from_hf(
    repo_id: str,
    model_dir: str,
    filename: str | None = None,
    quant_tag: str | None = None,
) -> tuple[bool, str, list[str]]:
    """
    Downloads all shards for a GGUF quant (or filename) plus all detected supporting
    companion files (mmproj, mtp, dflash, eagle3) from Hugging Face.
    Supports 'org/repo:QUANT' syntax in repo_id.
    Returns (success, summary_or_error, list_of_companion_filenames).
    """
    repo_id, quant_tag = parse_repo_and_quant(repo_id, quant_tag)
    if not repo_id:
        return False, "Repo ID is required.", []

    try:
        api = HfApi()
        repo_info = api.repo_info(repo_id, files_metadata=True)
        grouped = group_repo_quants(repo_id, repo_info.siblings or [])
        quants = grouped["quants"]
        companions = grouped["companions"]

        files_to_download: list[str] = []
        download_label = ""

        if filename:
            # Find the quant group containing this filename so all split shards are downloaded
            matched_group = next((q for q in quants if filename in q["files"]), None)
            if matched_group:
                files_to_download = list(matched_group["files"])
                download_label = (
                    f"{matched_group['quant']} ({len(files_to_download)} files)"
                    if len(files_to_download) > 1
                    else files_to_download[0]
                )
            else:
                files_to_download = [filename]
                download_label = filename
        else:
            if not quants:
                return False, f"No GGUF model files found in repo '{repo_id}'.", []

            selected_group = None
            if quant_tag:
                # 1. Exact case-insensitive quant label match
                selected_group = next((q for q in quants if q["quant"].lower() == quant_tag.lower()), None)
                # 2. Substring match on quant label or filenames
                if not selected_group:
                    selected_group = next(
                        (
                            q
                            for q in quants
                            if quant_tag.lower() in q["quant"].lower()
                            or any(quant_tag.lower() in f.lower() for f in q["files"])
                        ),
                        None,
                    )
                if not selected_group:
                    return False, f"No GGUF quant matching '{quant_tag}' found in repo '{repo_id}'.", []
            else:
                # Default to Q4_K_M if available, else first quant (matches llama download -hf)
                selected_group = next((q for q in quants if q["quant"].upper() == "Q4_K_M"), quants[0])

            files_to_download = list(selected_group["files"])
            download_label = (
                f"{selected_group['quant']} ({len(files_to_download)} files)"
                if len(files_to_download) > 1
                else f"{selected_group['quant']} ({files_to_download[0]})"
            )

        target_dir = os.path.join(model_dir, repo_id)
        os.makedirs(target_dir, exist_ok=True)

        for rfile in files_to_download:
            _download_and_symlink(repo_id, rfile, target_dir)

        downloaded_companions: list[str] = []
        for comp_type in ("mmproj", "mtp", "dflash", "eagle3"):
            comp_file = companions.get(comp_type)
            if comp_file:
                try:
                    _download_and_symlink(repo_id, comp_file, target_dir)
                    downloaded_companions.append(comp_file)
                except Exception as comp_err:
                    logger.warning(f"Could not download companion {comp_type} file ({comp_file}): {comp_err}")

        logger.info(f"Download complete for {repo_id}: {download_label} + companions={downloaded_companions}")
        return True, download_label, downloaded_companions

    except Exception as e:
        logger.error(f"Error downloading model: {e}")
        return False, str(e), []
