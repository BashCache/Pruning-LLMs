"""
download_imagenet_test.py
=========================
Download the ImageNet-1k TEST split (28 parquet shards, ~13 GB, unlabeled) once into scratch so
eval_dit.py never has to stream it again (any --num_samples / --seed then reads local files).

    python download_imagenet_test.py                       # -> /scratch/shruthi/imagenet1k_test
    python download_imagenet_test.py --local_dir /some/dir

Gated dataset: uses your logged-in Hugging Face token.  Re-running skips finished shards.
"""

import argparse
import os

from huggingface_hub import snapshot_download


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--local_dir", default="/scratch/shruthi/imagenet1k_test")
    p.add_argument("--repo", default="ILSVRC/imagenet-1k")
    p.add_argument("--max_workers", type=int, default=4)
    args = p.parse_args()
    os.makedirs(args.local_dir, exist_ok=True)
    path = snapshot_download(repo_id=args.repo, repo_type="dataset", local_dir=args.local_dir,
                             allow_patterns=["data/test-*.parquet"], max_workers=args.max_workers)
    n = len([f for f in os.listdir(os.path.join(path, "data")) if f.startswith("test-")])
    print(f"done: {n}/28 test shards in {path}/data")


if __name__ == "__main__":
    main()
