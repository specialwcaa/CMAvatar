"""Joint reconstruction, density control, UV pruning and fine-tuning."""

import math
import random
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from .avatar import CMAvatar
from .config import TrainingConfig, field_config
from .data import save_tensors, write_json
from .geometry import normal_from_depth_image
from .losses import l1_loss, psnr, roughness_tv, ssim
from .mask import squared_mask_loss
from .renderer import render
from .splatblend import CORNER_INPUT_DIM, GLOBAL_INPUT_DIM, SharedFlameField


@torch.no_grad()
def verify_initial_field(model):
    """Check the deployment field at initialization, before the first stochastic mask draw.

    Constructing the reader also preserves the CUDA random stream used for training.
    """
    xyz = model._xyz[:32]
    reader = SharedFlameField(xyz, model.field_config)
    reader.load_state_dict(model.field.state_dict())
    bary = model.bary[: len(xyz)]
    inputs = (
        xyz,
        torch.zeros_like(xyz),
        bary,
        xyz.new_zeros(GLOBAL_INPUT_DIM),
        xyz.new_zeros(len(xyz), CORNER_INPUT_DIM),
    )
    weights, shape, response = reader(*inputs)
    torch.testing.assert_close(weights, bary, atol=3e-6, rtol=1e-5)
    if shape.any() or response.any():
        raise RuntimeError("SplatBlend gains must start at zero")


def objective(model, camera, result, step):
    cfg = model.cfg
    image = result["render"]
    target = camera.original_image.to(model.device)
    foreground = camera.gt_alpha_mask.to(model.device)
    loss = (1 - cfg.lambda_dssim) * l1_loss(image, target) + cfg.lambda_dssim * (
        1 - ssim(image, target)
    )
    if model.gate is not None:
        loss = loss + cfg.lambda_gaussian_mask * squared_mask_loss(model.gate)
    loss = loss + cfg.lambda_jaw_pose * model.d_jaw_params.square().sum()
    normal = normal_from_depth_image(
        result["depth"][0],
        camera.intrinsic_matrix.to(model.device),
        camera.extrinsic_matrix.to(model.device),
    )
    reference = normal.permute(2, 0, 1) * result["alpha"].detach()
    normal_error = (1 - (reference * result["normal"]).sum(dim=0)) * (foreground > 0.99)
    loss = loss + normal_error.mean() * cfg.lambda_normal
    if step > cfg.warm_up_iter:
        loss = (
            loss
            + roughness_tv(result["roughness"][None], foreground[None] * result["alpha"][None])
            * cfg.lambda_tv_roughness
        )
    return loss


def train_step(model, camera, step):
    model.update_rates(step)
    model.envmap.update()
    result = render(camera, model, step)
    loss = objective(model, camera, result, step)
    loss.backward()
    value = loss.item()
    if not math.isfinite(value):
        raise FloatingPointError(f"Non-finite loss at step {step}")
    if step == 1:
        if not result["visibility_filter"].any():
            raise RuntimeError("No visible Gaussians. Check the input camera and tracking.")
        grad = model.gaussian_mask.mask_uv.grad
        if grad is None or not grad.isfinite().all() or not grad.abs().sum() > 0:
            raise RuntimeError("Invalid UV mask gradient")
        print(f"UV mask gradient L1 {grad.abs().sum().item():.8g}", flush=True)
    # Update Adam before changing the set of Gaussian parameters.
    model.optimizer.step()
    model.optimizer.zero_grad(set_to_none=True)
    if step < model.cfg.densify_until(model.train_frames):
        model.update_density(step, result)
    return value


@torch.no_grad()
def validate(model, frames):
    """Quick floating-point PSNR. Use evaluate.py for scores on the saved PNGs."""
    model.set_eval(True)
    values = []
    try:
        for camera in frames:
            pred = render(camera, model)["render"].clamp(0, 1)
            target = camera.original_image.to(model.device)
            values.append(psnr(pred[None], target[None]).mean())
        return torch.stack(values).double().mean().item()
    finally:
        model.set_eval(False)


def save_checkpoint(path, model, run, step, remaining):
    state = {
        "run": run,
        "step": step,
        "model": model.capture(),
        "remaining": remaining,
        "python_rng": random.getstate(),
        "torch_rng": torch.get_rng_state(),
        "cuda_rng": torch.cuda.get_rng_state(),
    }
    save_tensors(path, state)


def restore_checkpoint(path, model, run):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["run"] != run:
        raise ValueError("Training settings, tracking or frame split changed since the last checkpoint")
    model.restore(checkpoint["model"])
    random.setstate(checkpoint["python_rng"])
    torch.set_rng_state(checkpoint["torch_rng"])
    torch.cuda.set_rng_state(checkpoint["cuda_rng"])
    return checkpoint["step"], checkpoint["remaining"]


def train(
    subject,
    assets,
    output,
    *,
    resume=False,
    max_steps=None,
    checkpoint_steps=2400,
    cfg=None,
):
    if cfg is None:
        cfg = TrainingConfig()
    if checkpoint_steps < 1 or (max_steps is not None and max_steps < 1):
        raise ValueError("Step counts must be positive")
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / "checkpoint_latest.pt"
    if resume and not checkpoint.is_file():
        raise FileNotFoundError(f"Missing training checkpoint {checkpoint}")
    if not resume and (
        checkpoint.exists() or (output / "run.json").exists() or (output / "saved_model").exists()
    ):
        raise FileExistsError("Choose a fresh output directory or use --resume.")
    random.seed(0)
    np.random.seed(0)
    torch.manual_seed(0)
    torch.cuda.set_device(0)
    training = subject.frames("train")
    held_out = subject.frames("test")
    n = len(training)
    total = n * cfg.epochs
    phase_end = n * cfg.mask_until_epoch
    last = min(max_steps, total) if max_steps else total
    run = {"config": asdict(cfg), "field": field_config(), "subject": subject.signature}
    model = CMAvatar.initialize(assets, subject.identity, subject.offset, cfg, n)
    done, remaining = 0, []
    if resume:
        done, remaining = restore_checkpoint(checkpoint, model, run)
    else:
        verify_initial_field(model)
    if done >= last:
        print(f"Checkpoint already at step {done}. Requested step {last}.")
        return model
    print(
        f"Train {n} frames, test {len(held_out)} frames, step {done}/{total}, {model.count} Gaussians",
        flush=True,
    )
    timer = time.monotonic()
    previous = done
    for step in range(done + 1, last + 1):
        if not remaining:
            remaining = list(range(n))
        camera = training[remaining.pop(random.randint(0, len(remaining) - 1))]
        loss = train_step(model, camera, step)
        if step == phase_end:
            stats = model.finalize_mask()
            write_json(output / "mask_finalization.json", stats)
            print(
                f"UV pruning at step {step} reduced {stats['before']} Gaussians to {stats['after']}",
                flush=True,
            )
        if step == done + 1 or step % 100 == 0 or step % n == 0 or step == last:
            rate = (step - previous) / max(1e-8, time.monotonic() - timer)
            print(
                f"Step {step}/{total}  loss {loss:.7f}  Gaussians {model.count}  {rate:.2f} it/s",
                flush=True,
            )
            previous = step
            timer = time.monotonic()
        if step in {phase_end, total}:
            folder = output / "saved_model" / f"epoch_{step // n}"
            folder.mkdir(parents=True, exist_ok=True)
            save_tensors(folder / "model.pt", model.export())
            save_tensors(folder / "model_portable.pt", model.export(portable=True))
        if step % checkpoint_steps == 0 or step % n == 0 or step == last:
            save_checkpoint(checkpoint, model, run, step, remaining)
            if not (output / "run.json").exists():
                write_json(output / "run.json", run)
        if step in {3 * n, phase_end, total}:
            score = validate(model, held_out)
            print(f"Epoch {step // n}  validation PSNR {score:.4f} dB", flush=True)
            timer = time.monotonic()
    return model
