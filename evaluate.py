"""Render a pruned CMAvatar and measure reconstruction quality on the held-out frames."""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
from cmavatar.avatar import CMAvatar
from cmavatar.data import Subject, write_json
from cmavatar.losses import l1_loss, psnr, ssim
from cmavatar.renderer import render
from cmavatar.resources import hravatar_module
from PIL import Image
from tqdm import tqdm


@torch.no_grad()
def evaluate(model, frames, output, render_only=False):
    folder = output / "renders"
    folder.mkdir(parents=True, exist_ok=True)
    if not render_only:
        lpips = hravatar_module("lpipsPyTorch", "submodules/lpipsPyTorch")
        criterion = lpips.get_lpips_criterion(net_type="vgg", version="0.1", device=model.device).eval()
    model.set_eval(True)
    rows = []
    for index in tqdm(range(len(frames)), desc="Rendering"):
        camera = frames[index]
        result = render(camera, model)
        image = result["render"]
        if not image.isfinite().all() or not (result["alpha"].max() > 0):
            raise RuntimeError(f"Invalid render at frame {camera.image_name}")
        # Score exactly the 8-bit RGB values written to disk.
        rgb = image.mul(255).add(0.5).clamp(0, 255).byte().contiguous()
        Image.fromarray(rgb.permute(1, 2, 0).cpu().numpy()).save(folder / (camera.image_name + ".png"))
        if not render_only:
            prediction = rgb.float()[None] / 255.0
            target = (
                camera.original_image[:3]
                .mul(255)
                .round()
                .byte()
                .contiguous()
                .to(model.device)
                .float()[None]
                / 255.0
            )
            scores = {
                "PSNR": psnr(prediction, target).mean().item(),
                "SSIM": ssim(prediction, target).item(),
                "LPIPS": criterion(prediction, target).mean().item(),
                "MAE": l1_loss(prediction, target).item(),
            }
            if not all(math.isfinite(x) for x in scores.values()):
                raise RuntimeError(f"Invalid metrics at frame {camera.image_name}")
            rows.append(dict(source_frame_id=camera.image_name, **scores))
    summary = {"gaussians": model.count, "frames": len(frames)}
    if rows:
        temp = output / "per_frame.tmp"
        with temp.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(output / "per_frame_metrics.csv")
        summary.update({k: float(np.mean([r[k] for r in rows])) for k in scores})
    write_json(output / "summary.json", summary)
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--assets", type=Path, default=Path("assets"))
    p.add_argument("--cache", type=Path, help="Default <data>/cache")
    p.add_argument("--test-frames", type=int, default=350)
    p.add_argument("--model", type=Path, required=True, help="Pruned model.pt or model_portable.pt")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument(
        "--render-only", action="store_true", help="Save PNG images without loading the LPIPS network"
    )
    args = p.parse_args()
    subject = Subject(args.data, args.cache or args.data / "cache", args.test_frames)
    frames = subject.frames("test")
    model = CMAvatar.load(args.model, args.assets)
    print(evaluate(model, frames, args.output, args.render_only))


if __name__ == "__main__":
    main()
