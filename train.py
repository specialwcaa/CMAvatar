"""Train CMAvatar with shared blendshapes, UV pruning and post-pruning fine-tuning."""

import argparse
from pathlib import Path

from cmavatar.data import Subject
from cmavatar.training import train


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True, help="Prepared subject directory")
    p.add_argument(
        "--output", type=Path, required=True, help="Directory for checkpoints and pruned exports"
    )
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, help="Default <data>/cache")
    p.add_argument("--test-frames", type=int, default=350)
    p.add_argument(
        "--resume", action="store_true", help="Restore checkpoint_latest.pt in the output directory"
    )
    p.add_argument(
        "--checkpoint-steps", type=int, default=2400, help="Also checkpoint at every epoch boundary"
    )
    p.add_argument(
        "--max-steps",
        type=int,
        help="Pause after this absolute step without changing the training schedule",
    )
    args = p.parse_args()
    subject = Subject(args.data, args.cache or args.data / "cache", args.test_frames)
    train(
        subject,
        args.assets,
        args.output,
        resume=args.resume,
        checkpoint_steps=args.checkpoint_steps,
        max_steps=args.max_steps,
    )


if __name__ == "__main__":
    main()
