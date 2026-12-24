"""Build the CMAvatar dataset and SMIRK crop cache from an aligned VHAP sequence."""

import argparse
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--data", type=Path, required=True, help="Subject folder containing images/00000.png, ..."
    )
    p.add_argument(
        "--vhap", type=Path, help="VHAP tracked_flame_params_30.npz. Omit to reuse converted tracking."
    )
    p.add_argument("--test-frames", type=int, default=350)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, help="Default <data>/cache")
    p.add_argument(
        "--overwrite",
        action="store_true",
        help="Rebuild the frame cache and replace tracking if --vhap is supplied",
    )
    args = p.parse_args()
    from cmavatar.data import cache_frames, convert_vhap, sequence

    sequence(args.data, args.test_frames)
    if args.vhap:
        convert_vhap(args.data, args.vhap, args.overwrite)
    cache_frames(
        args.data, args.cache or args.data / "cache", args.assets, args.test_frames, args.overwrite
    )


if __name__ == "__main__":
    main()
