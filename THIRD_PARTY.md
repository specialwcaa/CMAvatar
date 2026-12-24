# Third-party notices

## Included code

- **HRAvatar** by Dongbin Zhang and collaborators. The mesh augmentation, expression encoder interface, camera geometry, density control, losses, materials and rendering code have been adapted for CMAvatar. See [the upstream Apache 2.0 license](licenses/HRAvatar.txt). The dependency revision is recorded in the [installation instructions](README.md#installation).
- **3D Gaussian Splatting** by the GraphDeco research group at Inria. This distribution contains derived code for Gaussian geometry, training, image metrics and CUDA rasterization. The [Gaussian Splatting license](licenses/Gaussian-Splatting.md) and upstream copyright notices are retained. The license limits use of the covered code to non-commercial research and evaluation.
- **Native extensions**. The two ten-channel rasterizers implement deferred compositing. The masked rasterizer supports gradients through binary visibility gates following MaskGaussian. `simple-knn` initializes Gaussian scales. Changes include configurable GLM include paths and a C++ header needed for floating-point limits. Each extension directory contains its license notice.

## External dependencies and assets

- **HRAvatar** supplies the NVIDIA nvdiffrec render utilities, BRDF lookup table, GLM headers and `lpipsPyTorch` from a separate checkout.
- **NVIDIA nvdiffrast** provides differentiable texture and cubemap sampling.
- **FLAME 2023 Open**, **SMIRK**, **MediaPipe** and **VHAP** provide the head model, pretrained expression encoder, landmarks and input tracking. The repository contains no pretrained weights, FLAME model files, tracked sequences or personal videos.
- **LPIPS** uses VGG and perceptual calibration weights for evaluation.

Each external dependency and asset remains subject to its provider's terms. A portable avatar contains FLAME-derived mesh data and subject-specific weights. Review the applicable permissions before sharing exports.
