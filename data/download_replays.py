"""Download a deterministic sample of Slippi replays from Hugging Face."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "erickfm/slippi-public-dataset-v3.7"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--workers", type=int, default=16, help="Parallel downloads")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"

    api = HfApi()
    files = [
        name
        for name in api.list_repo_files(REPO_ID, repo_type="dataset")
        if name.lower().endswith(".slp")
    ]
    files.sort()

    # Fixed stride spreads the sample across character folders and IDs.
    stride = max(1, len(files) // args.limit)
    start = args.seed % stride
    manifest = files[start::stride][:args.limit]
    manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Downloading up to {len(manifest)} replays to {args.output} with {args.workers} workers", flush=True)

    def fetch(repo_path: str) -> bool:
        destination = args.output / repo_path
        marker = destination.with_suffix(destination.suffix + ".complete")
        if marker.exists():
            return True
        try:
            hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=repo_path,
                local_dir=args.output,  # written straight to its final path; no second cached copy
            )
            marker.touch()
            return True
        except Exception as exc:
            print(f"FAILED {repo_path}: {exc}", flush=True)
            return False

    downloaded = 0
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for index, ok in enumerate(pool.map(fetch, manifest), start=1):
            downloaded += ok
            if index % 500 == 0:
                print(f"[{index}/{len(manifest)}] downloaded={downloaded}", flush=True)

    print(f"Done. Complete replays: {downloaded}/{len(manifest)}")


if __name__ == "__main__":
    main()
