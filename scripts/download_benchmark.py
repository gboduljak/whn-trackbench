import argparse
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "Gabrijel/what_happens_next_kubric_benchmark"
REVISION = "a59c03c13b598e5d54855de98fa0e3a0ce483d32"
FILES = [
    "*_00.png",
    "*_00_mask.png",
    "*_00_tracks.npz",
    "metadata.json",
]


def main():
    parser = argparse.ArgumentParser(description="Download the Kubric-A benchmark.")
    parser.add_argument("--out", type=Path, default=Path("data/kubric"), help="local directory to download to")
    parser.add_argument("--split", choices=["rval", "rood"], default="rval", help="rood: out-of-distribution")
    parser.add_argument("--max_workers", type=int, default=8)
    args = parser.parse_args()
    snapshot_download(REPO_ID, repo_type="dataset", revision=REVISION, local_dir=args.out,
                      allow_patterns=[f"256x256/train/movi_a_{args.split}_*/{f}" for f in FILES], max_workers=args.max_workers)
    print(f"--data_root {args.out / '256x256' / 'train'}")


if __name__ == "__main__":
    main()
