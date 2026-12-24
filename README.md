# CMAvatar

**High-Fidelity and Compact Gaussian Head Avatars via Locally Modulated Shared Blendshapes**

CMAvatar learns an animatable head from an aligned monocular sequence. SplatBlend shares personalized FLAME bases across Gaussians and predicts local response gains with a tri-plane field. A trainable UV texture gates the Gaussians during optimization. After pruning, rendering uses only the surviving Gaussians, deformation field, expression encoder and lighting model.

## Installation

The reference environment uses Linux, Python 3.12, PyTorch 2.7.0a0 with torchvision 0.22.0a0, CUDA 12.9 and one RTX 5090. Start in the repository root with a CUDA-enabled PyTorch and torchvision pair installed. Building the extensions requires a compatible CUDA toolkit with `nvcc`, a C++ compiler, and a visible GPU. Choose the device with `CUDA_VISIBLE_DEVICES` before running the commands.

CMAvatar uses the cubemap filters, BRDF lookup table, GLM headers and LPIPS implementation from HRAvatar. Keep the checkout available and set `HRAVATAR_ROOT` in each shell. The commands below pin the checkout used for verification.

```bash
git clone https://github.com/Pixel-Talk/HRAvatar.git ../HRAvatar
git -C ../HRAvatar checkout 2230ce11e0af30706049ee85928c24e4779210a3
export HRAVATAR_ROOT="$(realpath ../HRAvatar)"
export GLM_INCLUDE_DIR="$HRAVATAR_ROOT/submodules/diff-gaussian-rasterization_c10/third_party/glm"
export MAX_JOBS=2

python -m pip install 'setuptools==78.1.0' wheel numpy==1.26.4
python -m pip install --no-build-isolation -r requirements.txt
python -m pip install --no-build-isolation 'git+https://github.com/NVlabs/nvdiffrast.git@253ac4fcea7de5f396371124af597e6cc957bfae'
python -m pip install --no-build-isolation --no-deps \
  ./native/simple-knn \
  ./native/diff-gaussian-rasterization_c10 \
  ./native/diff-gaussian-rasterization_c10-mask
```

Both ten-channel rasterizers are required. Training uses the masked kernel to differentiate through visibility. Fine-tuning and deployment use the standard kernel after the UV texture has been removed. The first run also compiles HRAvatar's cubemap filters through PyTorch.

## Model assets

Obtain the FLAME 2023 Open model and the pretrained SMIRK expression checkpoint from their providers. Use trusted files and follow their respective access terms. Store `flame2023.pkl` under `assets/flame_model/` and `SMIRK_em1.pt` under `assets/smirk/pretrained_models/`. Link the remaining files from the HRAvatar checkout.

```bash
mkdir -p assets/flame_model assets/smirk/pretrained_models
for file in head_template.obj l_eyelid.npy r_eyelid.npy
do
  ln -s "$HRAVATAR_ROOT/assets/flame_model/$file" "assets/flame_model/$file"
done
ln -s "$HRAVATAR_ROOT/assets/smirk/face_landmarker.task" assets/smirk/face_landmarker.task
```

## Prepare one sequence

Start with 512 × 512 RGBA crops and a VHAP fit for the same frames. The alpha channel is the foreground mask. Number frames consecutively from `00000.png`. The converter expects FLAME 2023 with teeth, 300 identity coefficients, 100 tracked expression coefficients, a shared focal length, and static offsets for 5,143 vertices. It checks the frame indices and converts the pose and translation to the rendering convention. The trainable SMIRK encoder supplies 50 expression coefficients, jaw pose and eyelid controls during reconstruction.

```text
data/subject/
  images/00000.png
  images/00001.png
  ...
  tracked_flame_params_30.npz
```

```bash
python prepare.py --data data/subject --vhap data/subject/tracked_flame_params_30.npz
```

This writes `tracked_params.json`, `static_offset.npy` and a cache of composited images, alpha masks and aligned 224 × 224 face crops. Omit `--vhap` to reuse existing converted tracking. Use `--overwrite` to rebuild the cache after changing images. Supplying `--vhap` together with `--overwrite` also replaces converted tracking.

The last 350 frames form the test set. For another split, pass the same `--test-frames N` to preparation, training and evaluation. Use `--cache PATH` on all three commands to store the frame cache elsewhere.

## Train and evaluate

```bash
python train.py --data data/subject --output runs/subject
python evaluate.py --data data/subject \
  --model runs/subject/saved_model/epoch_15/model.pt \
  --output runs/subject/evaluation
```

To pause early, add `--max-steps 100` to training. Resume with `python train.py --data data/subject --output runs/subject --resume`. The rolling checkpoint preserves the optimizer, current point set, remaining frame order and random states. It is saved every 2,400 steps and at epoch boundaries.

The training log reports floating-point validation PSNR at epochs 3, 10 and 15. The evaluator writes RGB PNGs, `per_frame_metrics.csv` and `summary.json`. PSNR, SSIM, LPIPS-VGG and MAE are computed on the saved 8-bit predictions against the corresponding black-background target images. The first scored run may fetch VGG and LPIPS weights through the PyTorch cache. Use `--render-only` to skip metric computation.

`model.pt` uses the local FLAME assets. `model_portable.pt` also includes the reference mesh data for local inference. Both contain the fine-tuned expression encoder and omit the optimizer and UV texture. Keep exports private unless the underlying data and model terms permit distribution.

## Training settings

| Component | Setting |
| --- | --- |
| Initialization | 8 Gaussians per triangle, seed 0 |
| SplatBlend | Three 128 × 128 planes, 8 channels per plane, hidden width 128 |
| Response | 50 expression and 36 pose gains |
| UV texture | 512 × 512, two logits per texel, bilinear interpolation |
| Mask optimization | Hard Gumbel-Softmax, temperature 1, learning rate 0.01 |
| Sparsity | Squared mean binary gate, weight 0.0003 from step 1 |
| Density control | 10 gate samples per pruning event, densification ends by epoch 8 |
| Final pruning | End of epoch 10, keep probability at least 0.5 |
| Fine-tuning | Epochs 11–15, learning rates scaled by 0.1 |

The implementation is organized around `cmavatar/splatblend.py` for motion, `cmavatar/mask.py` for UV sampling, `cmavatar/density.py` for topology changes and `cmavatar/training.py` for the optimization loop. Learning rates and schedule constants are in `cmavatar/config.py`. The model samples gates independently for Gaussians sharing the same logits. The UV gate leaves points without texture coordinates active. Opacity and size pruning remain separate.

Run `python -m unittest discover -s tests -v` to check the core operations on CPU without training assets. See [third-party notices](THIRD_PARTY.md) for upstream code and asset requirements.
