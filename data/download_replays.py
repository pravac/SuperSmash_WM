"""Download a deterministic sample of Slippi replays from Hugging Face."""

import argparse
import json
from pathlib import Path

from huggingface_hub import HfApi, hf_hub_download

REPO_ID = "erickfm/slippi-public-dataset-v3.7"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=1000)
    parser.add_argument("--output", type=Path, default=Path("data/raw"))
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)
    manifest_path = args.output / "manifest.json"

    api = HfApi()
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())
    else:
        files = [
            name
            for name in api.list_repo_files(REPO_ID, repo_type="dataset")
            if name.lower().endswith(".slp")
        ]
        files.sort()
        # Fixed stride spreads the sample across character folders and IDs.
        stride = max(1, len(files) // args.limit)
        manifest = files[::stride][:args.limit]
        manifest_path.write_text(json.dumps(manifest, indent=2))

    print(f"Downloading up to {args.limit} replays to {args.output}")
    downloaded = 0
    for index, repo_path in enumerate(manifest, start=1):
        destination = args.output / repo_path
        destination.parent.mkdir(parents=True, exist_ok=True)
        marker = destination.with_suffix(destination.suffix + ".complete")
        if marker.exists():
            downloaded += 1
            continue

        try:
            cached = hf_hub_download(
                repo_id=REPO_ID,
                repo_type="dataset",
                filename=repo_path,
                cache_dir=args.output / ".cache",
                resume_download=True,
            )
            destination.write_bytes(Path(cached).read_bytes())
            marker.touch()
        except Exception as exc:
            print(f"[{index}/{len(manifest)}] FAILED {repo_path}: {exc}")
            continue

        downloaded += 1
        if index % 10 == 0:
            print(f"[{index}/{len(manifest)}] downloaded={downloaded}")

    print(f"Done. Complete replays: {downloaded}/{len(manifest)}")


if __name__ == "__main__":
    main()
