#
# Copyright (C) 2023, Inria
# GRAPHDECO research group, https://team.inria.fr/graphdeco
# All rights reserved.
#
# This software is free for non-commercial, research and evaluation use
# under the terms of the LICENSE.md file.
#
# For inquiries contact  george.drettakis@inria.fr
#

import os

from setuptools import setup
from torch.utils.cpp_extension import BuildExtension, CUDAExtension

setup(
    name="diff_gaussian_rasterization_c10_mask",
    packages=["diff_gaussian_rasterization_c10_mask"],
    ext_modules=[
        CUDAExtension(
            name="diff_gaussian_rasterization_c10_mask._C",
            sources=[
                "cuda_rasterizer/rasterizer_impl.cu",
                "cuda_rasterizer/forward.cu",
                "cuda_rasterizer/backward.cu",
                "rasterize_points.cu",
                "ext.cpp",
            ],
            extra_compile_args={"nvcc": ["-I" + os.environ.get("GLM_INCLUDE_DIR", "/usr/include")]},
        )
    ],
    cmdclass={"build_ext": BuildExtension},
)
