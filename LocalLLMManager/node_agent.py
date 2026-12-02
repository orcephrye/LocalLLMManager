"""
Side-effect-free remote CLI agent invoked over SSH by nodes.py.
Imports only model_store and ggufvramestimator (no Flask, no .env writes)
and emits clean JSON to stdout.
"""

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from ggufvramestimator import run_estimator
from model_store import (
    delete_local_file,
    delete_local_repo,
    download_model_from_hf,
    find_mmproj_file,
    find_mtp_file,
    get_disk_space_info,
    get_local_models,
    get_local_repos_and_files,
    is_path_in_model_dir,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="LocalLLMManager remote node agent CLI.")
    parser.add_argument("--model-dir", required=True, help="Absolute path to the model directory on this node.")
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-models", help="List available GGUF models.")
    subparsers.add_parser("list-repos", help="List repositories and files with sizes.")
    subparsers.add_parser("disk-space", help="Return disk space info for model-dir.")

    p_del_file = subparsers.add_parser("delete-file", help="Delete a file inside model-dir.")
    p_del_file.add_argument("--path", required=True, help="Absolute path of the file to delete.")

    p_del_repo = subparsers.add_parser("delete-repo", help="Delete a repository directory inside model-dir.")
    p_del_repo.add_argument("--path", required=True, help="Absolute path of the repository to delete.")

    p_mmproj = subparsers.add_parser("find-mmproj", help="Find companion mmproj GGUF for a model.")
    p_mmproj.add_argument("--model-path", required=True, help="Absolute path of the GGUF model file.")

    p_mtp = subparsers.add_parser("find-mtp", help="Find companion MTP GGUF for a model.")
    p_mtp.add_argument("--model-path", required=True, help="Absolute path of the GGUF model file.")

    p_vram = subparsers.add_parser("estimate-vram", help="Estimate VRAM usage for a GGUF model.")
    p_vram.add_argument("--path", required=True, help="Absolute path of the GGUF model file.")

    p_dl = subparsers.add_parser("download", help="Download a GGUF model from Hugging Face.")
    p_dl.add_argument("--repo-id", required=True, help="Hugging Face repo ID.")
    p_dl.add_argument("--filename", default=None, help="Specific GGUF filename.")
    p_dl.add_argument("--quant-tag", default=None, help="Quantization tag.")

    args = parser.parse_args(argv)
    model_dir = os.path.abspath(args.model_dir)

    if args.command == "list-models":
        print(json.dumps(get_local_models(model_dir)))
        return 0

    if args.command == "list-repos":
        print(json.dumps(get_local_repos_and_files(model_dir)))
        return 0

    if args.command == "disk-space":
        print(json.dumps(get_disk_space_info(model_dir)))
        return 0

    if args.command == "delete-file":
        if not is_path_in_model_dir(args.path, model_dir):
            print(json.dumps({"success": False, "message": "Invalid file path."}))
            return 0
        success, msg = delete_local_file(args.path)
        print(json.dumps({"success": success, "message": msg}))
        return 0

    if args.command == "delete-repo":
        if not is_path_in_model_dir(args.path, model_dir):
            print(json.dumps({"success": False, "message": "Invalid repository path."}))
            return 0
        success, msg = delete_local_repo(args.path, model_dir)
        print(json.dumps({"success": success, "message": msg}))
        return 0

    if args.command == "find-mmproj":
        if not is_path_in_model_dir(args.model_path, model_dir):
            print(json.dumps({"mmproj": None}))
            return 0
        mmproj = find_mmproj_file(os.path.dirname(args.model_path), stop_dir=model_dir)
        print(json.dumps({"mmproj": mmproj}))
        return 0

    if args.command == "find-mtp":
        if not is_path_in_model_dir(args.model_path, model_dir):
            print(json.dumps({"mtp": None}))
            return 0
        mtp = find_mtp_file(os.path.dirname(args.model_path), stop_dir=model_dir)
        print(json.dumps({"mtp": mtp}))
        return 0

    if args.command == "estimate-vram":
        if not is_path_in_model_dir(args.path, model_dir):
            print("Invalid model file path.", file=sys.stderr)
            return 2
        if not os.path.exists(args.path):
            print("Model file not found.", file=sys.stderr)
            return 3
        data = run_estimator(args.path, [16384], 2)
        print(json.dumps(data))
        return 0

    if args.command == "download":
        os.makedirs(model_dir, exist_ok=True)
        success, result, companions = download_model_from_hf(
            repo_id=args.repo_id,
            model_dir=model_dir,
            filename=args.filename,
            quant_tag=args.quant_tag,
        )
        if success:
            msg = f"Successfully downloaded {result}"
            if companions:
                comp_names = ", ".join(os.path.basename(c) for c in companions)
                msg += f" + {comp_names}"
            print(json.dumps({"success": True, "message": msg}))
            return 0
        print(json.dumps({"success": False, "message": result}))
        return 1

    return 1


if __name__ == "__main__":
    sys.exit(main())
