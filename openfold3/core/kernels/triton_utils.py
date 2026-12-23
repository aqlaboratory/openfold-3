# Copyright 2026 AlQuraishi Laboratory
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#      http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import importlib.util

TRITON_UNAVAILABLE_ERROR = (
    "Triton kernels requested (use_triton_triangle_kernels=True) but Triton is "
    "not installed. Triton ships with the GPU builds of PyTorch."
)


def is_triton_installed() -> bool:
    """Check if Triton is installed, which is the case for GPU builds of torch.

    The kernels themselves come from geometric-nn-ops, a required dependency
    that imports without Triton and falls back to plain torch there.
    """
    return importlib.util.find_spec("triton") is not None
